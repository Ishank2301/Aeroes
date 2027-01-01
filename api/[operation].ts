import { DELIVERABLE_CATALOG } from '../catalog.js';
import fs from 'node:fs/promises';
import path from 'node:path';
import { timingSafeEqual } from 'node:crypto';
import express from 'express';
import postgres from 'postgres';
import sharp from 'sharp';
import { GoogleGenAI, Type } from '@google/genai';
import type { AerialClass, ClassificationResult, DetectionItem, PythonDeliverableFile } from '../src/types/aerial';

const app = express();
export default app;
app.disable('x-powered-by');
app.locals.createVision = (apiKey: string) => new GoogleGenAI({ apiKey, httpOptions: { timeout: 30000 } });
const maxBytes = 3 * 1024 * 1024;

let pool: ReturnType<typeof postgres> | undefined;
async function database() {
  if (!process.env.DATABASE_URL) throw new Error('Database unavailable');
  if (!pool) {
    pool = postgres(process.env.DATABASE_URL, {
      max: 2, idle_timeout: 15, connect_timeout: 8, prepare: false, onnotice: () => {},
    });
  }
  const sql = pool;
  await sql.begin(async tx => {
    await tx`SELECT pg_advisory_xact_lock(870412)`;
    await tx`CREATE TABLE IF NOT EXISTS image_activity (
      day date PRIMARY KEY,
      measurements integer NOT NULL DEFAULT 0,
      classifications integer NOT NULL DEFAULT 0
    )`;
  });
  return sql;
}

function checkOwner(req: express.Request, res: express.Response, next: express.NextFunction) {
  const key = process.env.AEROES_OWNER_KEY?.trim();
  const value = Buffer.from(req.get('authorization') || '');
  const expected = Buffer.from('Bearer ' + key);
  if (!key || key.length < 32 || value.length !== expected.length || !timingSafeEqual(value, expected)) {
    res.status(401).json({ error: 'Enter a valid owner key to process this image.' });
    return;
  }
  next();
}

function validScore(n: unknown): n is number {
  return typeof n === 'number' && Number.isFinite(n) && n >= 0 && n <= 1;
}

function normalizeLabel(value: unknown): AerialClass {
  if (value !== 'bird' && value !== 'drone') throw new Error('Invalid label');
  return value;
}

app.use('/api', (_req, res, next) => {
  res.setHeader('Cache-Control', 'no-store');
  next();
});

app.get('/api/health', async (_req, res) => {
  const sql = await database();
  await sql`SELECT day FROM image_activity LIMIT 1`;
  if ((process.env.AEROES_OWNER_KEY?.trim().length || 0) < 32) {
    res.status(503).json({ status: 'owner_unconfigured' });
    return;
  }
  res.json({
    status: 'ok',
    database: 'connected',
    visionConfigured: Boolean(process.env.GEMINI_API_KEY?.trim() && process.env.GEMINI_MODEL?.trim()),
  });
});

app.get('/api/activity', checkOwner, async (_req, res) => {
  const sql = await database();
  const [today] = await sql`SELECT coalesce(sum(measurements), 0)::int AS measurements,
    coalesce(sum(classifications), 0)::int AS classifications
    FROM image_activity WHERE day = (now() at time zone 'UTC')::date`;
  res.json(today);
});

  app.get('/api/deliverables', async (_req, res) => {
    try {
      const files: PythonDeliverableFile[] = await Promise.all(
        DELIVERABLE_CATALOG.map(async (entry) => {
          const absPath = path.resolve(process.cwd(), entry.path);
          const content = await fs.readFile(absPath, 'utf-8');
          return { ...entry, content };
        }),
      );
      res.json({ files });
    } catch {
      res.status(500).json({ error: 'Unable to load Python pipeline files from disk.' });
    }
  });


app.post(['/api/measure', '/api/analyze'], checkOwner, express.json({ limit: '4200kb' }), async (req, res) => {
  const started = performance.now();
  const { imageBase64, mimeType } = req.body || {};
  if (typeof imageBase64 !== 'string' || !['image/jpeg', 'image/webp', 'image/png'].includes(mimeType)) {
    res.status(400).json({ error: 'Use a JPEG, PNG or WebP image.' });
    return;
  }
  if (imageBase64.startsWith('data:') && !imageBase64.startsWith('data:' + mimeType + ';base64,')) {
    res.status(422).json({ error: 'The image type does not match its data URL.' });
    return;
  }
  const data = imageBase64.replace(/^data:image\/(jpeg|webp|png);base64,/, '');
  if (!data || data.length > Math.ceil(maxBytes / 3) * 4 || !/^[A-Za-z0-9+/]+={0,2}$/.test(data)) {
    res.status(400).json({ error: 'Use a valid image up to 3 MB.' });
    return;
  }
  const buffer = Buffer.from(data, 'base64');
  if (buffer.length > maxBytes || buffer.toString('base64') !== data) {
    res.status(400).json({ error: 'Invalid image encoding or size.' });
    return;
  }
  let frame;
  let dimensions;
  try {
    const image = sharp(buffer, { limitInputPixels: 16_000_000, failOn: 'error' });
    const meta = await image.metadata();
    if (mimeType !== 'image/' + meta.format || (meta.pages || 1) > 1) throw new Error('Invalid format');
    const swap = (meta.orientation ?? 1) >= 5;
    dimensions = swap ? { width: meta.height, height: meta.width } : { width: meta.width, height: meta.height };
    frame = await image.rotate().resize(1024, 1024, { fit: 'inside', withoutEnlargement: true })
      .flatten({ background: '#fff' }).png().toBuffer();
  } catch {
    res.status(422).json({ error: 'Unable to decode this image. Use one still frame up to 16 megapixels.' });
    return;
  }
  const sql = await database();
  if (req.path === '/api/measure') {
    const { channels, entropy } = await sharp(frame).stats();
    const [activity] = await sql`INSERT INTO image_activity (day, measurements)
      VALUES ((now() at time zone 'UTC')::date, 1)
      ON CONFLICT (day) DO UPDATE SET measurements = image_activity.measurements + 1
      RETURNING measurements`;
    res.json({ ...dimensions, entropy, rgb: channels.slice(0, 3).map(c => Math.round(c.mean)), ...activity });
    return;
  }

  const apiKey = process.env.GEMINI_API_KEY?.trim();
  const model = process.env.GEMINI_MODEL?.trim();
  if (!apiKey || !model) {
    res.status(503).json({ error: 'Classification is disabled until the server has a Gemini key and model.' });
    return;
  }
  const allowed = await sql`INSERT INTO image_activity (day, classifications)
    VALUES ((now() at time zone 'UTC')::date, 1)
    ON CONFLICT (day) DO UPDATE SET classifications = image_activity.classifications + 1
    WHERE image_activity.classifications < 30 RETURNING classifications`;
  if (!allowed.length) {
    const retry = new Date();
    retry.setUTCHours(24, 0, 0, 0);
    res.set('Retry-After', retry.toUTCString()).status(429).json({
      error: 'Daily classification limit reached.', retryAt: retry.toISOString(),
    });
    return;
  }
  let received = false;
  try {
    const cleanBase64 = frame.toString('base64');
      const response = await app.locals.createVision(apiKey).models.generateContent({
        model,
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: 'image/png',
                data: cleanBase64,
              },
            },
            {
              text:
                'Analyze this aerial surveillance photograph for Bird vs. Drone classification and YOLOv8-style object detection. ' +
                'Classify the primary aerial subject as "bird" or "drone", provide estimated scores that sum to 1.0, ' +
                'and localize every visible bird or drone with tight normalized bounding boxes where xCenter, yCenter, width, and height are floats in [0, 1]. ' +
                'Write a concise technical scene summary (1-2 sentences).',
            },
          ],
        },
        config: {
          systemInstruction:
            'You are a precision aerial computer-vision detector for wildlife protection and counter-UAS surveillance. Return strictly valid JSON matching the requested schema.',
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            required: ['predictedClass','birdProbability','droneProbability','sceneSummary','detections'],
            properties: {
              predictedClass: {
                type: Type.STRING,
                description: 'Either "bird" or "drone".',
              },
              birdProbability: {
                type: Type.NUMBER,
                description: 'Probability in [0, 1] that the primary object is a bird.',
              },
              droneProbability: {
                type: Type.NUMBER,
                description: 'Probability in [0, 1] that the primary object is a drone.',
              },
              sceneSummary: {
                type: Type.STRING,
                description: 'Concise 1-2 sentence technical visual analysis of the aerial scene.',
              },
              detections: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  required: ['label','confidence','xCenter','yCenter','width','height'],
                  properties: {
                    label: { type: Type.STRING, description: 'Either "bird" or "drone".' },
                    confidence: { type: Type.NUMBER, description: 'Detection confidence in [0, 1].' },
                    xCenter: { type: Type.NUMBER, description: 'Normalized box horizontal center [0, 1].' },
                    yCenter: { type: Type.NUMBER, description: 'Normalized box vertical center [0, 1].' },
                    width: { type: Type.NUMBER, description: 'Normalized box width [0, 1].' },
                    height: { type: Type.NUMBER, description: 'Normalized box height [0, 1].' },
                    notes: { type: Type.STRING, description: 'Short morphological or structural cue.' },
                  },
                },
              },
            },
          },
        },
      });

      received = true;
      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        res.status(502).json({ error: 'Vision model returned an empty response.' });
        return;
      }

      const parsed = JSON.parse(rawText) as {
        predictedClass?: string;
        birdProbability?: number;
        droneProbability?: number;
        sceneSummary?: string;
        detections?: Array<{
          label?: string;
          confidence?: number;
          xCenter?: number;
          yCenter?: number;
          width?: number;
          height?: number;
          notes?: string;
        }>;
      };


    const { birdProbability: bird, droneProbability: drone, sceneSummary, detections: boxes } = parsed;
    if (!validScore(bird) || !validScore(drone) || bird + drone <= 0 || !Array.isArray(boxes)
      || typeof sceneSummary !== 'string' || !sceneSummary.trim()) throw new Error('Invalid model response');
    const predictedClass = normalizeLabel(parsed.predictedClass);
    const probabilities = { bird: bird / (bird + drone), drone: drone / (bird + drone) };
    const detections: DetectionItem[] = boxes.map((item, index) => {
      const { confidence, xCenter, yCenter, width, height } = item;
      const label = normalizeLabel(item.label);
      if (!validScore(confidence) || !validScore(xCenter) || !validScore(yCenter) ||
          !validScore(width) || !validScore(height) || !width || !height) throw new Error('Invalid detection');
      return { id: 'box-' + index, label, classId: label === 'drone' ? 1 : 0, confidence,
        bbox: { xCenter, yCenter, width, height }, notes: typeof item.notes === 'string' ? item.notes : undefined };
    });
    const result: ClassificationResult = {
      predictedClass, probabilities, confidence: probabilities[predictedClass], detections, sceneSummary,
      source: 'live-vision', inferenceMs: Math.round(performance.now() - started), modelName: model,
    };
    res.json(result);
  } catch (error) {
    const failure = error as { name?: string; status?: number; message?: string };
    if (received) {
      res.status(502).json({ error: 'Vision returned invalid output. Try a different frame.' });
    } else if (failure?.status === 429) {
      res.status(429).json({ error: 'The Gemini provider quota is exhausted. Try again later.' });
    } else if (failure?.status === 504 || failure?.status === 408 ||
      /abort|timeout|timed out/i.test(String(failure?.name) + ' ' + String(failure?.message))) {
      res.status(504).json({ error: 'Vision timed out. Your measurements are still available.' });
    } else {
      res.status(502).json({ error: 'Vision service unavailable. Check the model and credentials.' });
    }
  }
});

app.use((error: { status?: number }, _req: express.Request, res: express.Response, _next: express.NextFunction) => {
  void _next;
  if (error.status === 400 || error.status === 413) {
    res.status(error.status).json({ error: 'Invalid image payload. Limit uploads to 3 MB.' });
    return;
  }
  res.status(503).json({ error: 'Analysis service unavailable. Please try again.' });
});
