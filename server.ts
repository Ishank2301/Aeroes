import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { GoogleGenAI, Type } from '@google/genai';
import type {
  AerialClass,
  ClassificationResult,
  DetectionItem,
  PythonDeliverableFile,
} from './src/types/aerial';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_BASE64_LENGTH = Math.ceil(10 * 1024 * 1024 * 1.38);

const DELIVERABLE_CATALOG: Array<Omit<PythonDeliverableFile, 'content'>> = [
  {
    path: 'ml_pipeline/preprocessing.py',
    title: 'preprocessing.py',
    category: 'Preprocessing',
    language: 'python',
    description:
      'Dataset folder inspection, class-imbalance weight computation, 224x224 resize, [0, 1] normalization, and Keras augmentation pipeline.',
  },
  {
    path: 'ml_pipeline/train_custom_cnn.py',
    title: 'train_custom_cnn.py',
    category: 'Training',
    language: 'python',
    description:
      '4-block Custom CNN built from scratch with Conv2D, BatchNormalization, MaxPooling2D, Dropout, EarlyStopping, and ModelCheckpoint.',
  },
  {
    path: 'ml_pipeline/train_transfer.py',
    title: 'train_transfer.py',
    category: 'Training',
    language: 'python',
    description:
      'Two-stage Transfer Learning pipeline supporting EfficientNetB0, ResNet50, and MobileNetV2 with frozen warm-up and fine-tuning.',
  },
  {
    path: 'ml_pipeline/evaluate.py',
    title: 'evaluate.py',
    category: 'Evaluation',
    language: 'python',
    description:
      'Test-split evaluation computing confusion matrices, classification reports, accuracy/loss curves, and CSV/JSON model comparisons.',
  },
  {
    path: 'ml_pipeline/train_yolo.py',
    title: 'train_yolo.py',
    category: 'YOLOv8',
    language: 'python',
    description:
      'Ultralytics YOLOv8 training, test mAP validation, and bounding-box inference exporting normalized <class_id> <xc> <yc> <w> <h> labels.',
  },
  {
    path: 'ml_pipeline/data.yaml',
    title: 'data.yaml',
    category: 'YOLOv8',
    language: 'yaml',
    description:
      'YOLOv8 dataset configuration mapping train (2,662), valid (442), and test (215) splits for class 0 (bird) and class 1 (drone).',
  },
  {
    path: 'ml_pipeline/streamlit_app.py',
    title: 'streamlit_app.py',
    category: 'Deployment',
    language: 'python',
    description:
      'Interactive Streamlit web app supporting image upload, Bird vs. Drone classification with confidence scores, and YOLOv8 bounding boxes.',
  },
  {
    path: 'ml_pipeline/requirements.txt',
    title: 'requirements.txt',
    category: 'Deployment',
    language: 'text',
    description: 'Pinned Python runtime dependencies for TensorFlow, Ultralytics YOLOv8, scikit-learn, and Streamlit.',
  },
  {
    path: 'ml_pipeline/README.md',
    title: 'README.md',
    category: 'Documentation',
    language: 'markdown',
    description: 'End-to-end project documentation, dataset splits, directory structure, and local execution instructions.',
  },
];

function clamp01(value: unknown, fallback = 0.5): number {
  const num = typeof value === 'number' && Number.isFinite(value) ? value : fallback;
  return Math.max(0, Math.min(1, num));
}

function normalizeLabel(value: unknown): AerialClass {
  return String(value).toLowerCase() === 'drone' ? 'drone' : 'bird';
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '12mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      visionConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
    });
  });

  app.get('/api/deliverables', async (_req, res) => {
    try {
      const files: PythonDeliverableFile[] = await Promise.all(
        DELIVERABLE_CATALOG.map(async (entry) => {
          const absPath = path.resolve(__dirname, entry.path);
          const content = await fs.readFile(absPath, 'utf-8');
          return { ...entry, content };
        }),
      );
      res.json({ files });
    } catch (error) {
      console.error('Failed to load Python kit deliverables:', error);
      res.status(500).json({ error: 'Unable to load Python pipeline files from disk.' });
    }
  });

  app.post('/api/analyze', async (req, res) => {
    const started = performance.now();
    const { imageBase64, mimeType, modelLabel } = (req.body ?? {}) as {
      imageBase64?: unknown;
      mimeType?: unknown;
      modelLabel?: unknown;
    };

    if (typeof imageBase64 !== 'string' || imageBase64.trim().length < 32) {
      res.status(400).json({ error: 'A valid base64-encoded image payload is required.' });
      return;
    }

    if (imageBase64.length > MAX_BASE64_LENGTH) {
      res.status(413).json({ error: 'Uploaded image exceeds the 10 MB payload limit.' });
      return;
    }

    if (typeof mimeType !== 'string' || !ALLOWED_MIME_TYPES.has(mimeType)) {
      res.status(400).json({ error: 'Unsupported MIME type. Use image/jpeg, image/png, or image/webp.' });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'Live vision inference requires GEMINI_API_KEY in the server environment (Settings > Secrets). Baseline sample inspection remains available.',
      });
      return;
    }

    try {
      const cleanBase64 = imageBase64.includes(',') ? imageBase64.split(',')[1] : imageBase64;
      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: cleanBase64,
              },
            },
            {
              text:
                'Analyze this aerial surveillance photograph for Bird vs. Drone classification and YOLOv8-style object detection. ' +
                'Classify the primary aerial subject as "bird" or "drone", provide calibrated probabilities that sum to 1.0, ' +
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

      const rawBird = clamp01(parsed.birdProbability, 0.5);
      const rawDrone = clamp01(parsed.droneProbability, 1 - rawBird);
      const probSum = rawBird + rawDrone;
      const birdProb = probSum > 0 ? rawBird / probSum : 0.5;
      const droneProb = probSum > 0 ? rawDrone / probSum : 0.5;
      const predictedClass = normalizeLabel(
        parsed.predictedClass ?? (droneProb >= birdProb ? 'drone' : 'bird'),
      );
      const confidence = predictedClass === 'drone' ? droneProb : birdProb;

      const detections: DetectionItem[] = (Array.isArray(parsed.detections) ? parsed.detections : []).map(
        (item, index) => {
          const label = normalizeLabel(item.label ?? predictedClass);
          return {
            id: `live-det-${Date.now()}-${index}`,
            label,
            classId: label === 'drone' ? 1 : 0,
            confidence: clamp01(item.confidence, confidence),
            bbox: {
              xCenter: clamp01(item.xCenter, 0.5),
              yCenter: clamp01(item.yCenter, 0.5),
              width: Math.max(0.04, clamp01(item.width, 0.3)),
              height: Math.max(0.04, clamp01(item.height, 0.25)),
            },
            notes: typeof item.notes === 'string' ? item.notes : undefined,
          };
        },
      );

      const elapsedMs = Math.round((performance.now() - started) * 10) / 10;
      const result: ClassificationResult = {
        predictedClass,
        confidence,
        probabilities: {
          bird: birdProb,
          drone: droneProb,
        },
        detections,
        sceneSummary:
          typeof parsed.sceneSummary === 'string' && parsed.sceneSummary.trim().length > 0
            ? parsed.sceneSummary.trim()
            : `Classified aerial frame as ${predictedClass} with ${(confidence * 100).toFixed(1)}% confidence.`,
        source: 'live-vision',
        inferenceMs: elapsedMs,
        modelName:
          typeof modelLabel === 'string' && modelLabel.trim()
            ? `${modelLabel.trim()} (Live Vision)`
            : 'Live Aerial Vision Detector',
      };

      res.json(result);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Unknown vision inference failure';
      console.error('Vision analysis error:', error);
      if (message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED')) {
        res.status(403).json({
          error: 'Vision API rejected the configured key. Verify GEMINI_API_KEY in Settings > Secrets.',
        });
        return;
      }
      if (message.includes('RESOURCE_EXHAUSTED') || message.includes('429')) {
        res.status(429).json({
          error: 'Vision API rate limit reached. Wait briefly or check quota settings in Settings > Secrets.',
        });
        return;
      }
      res.status(502).json({ error: `Aerial vision analysis failed: ${message}` });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('/{*path}', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    // Serve a zero-WebSocket /@vite/client module so browsers behind HTTPS proxies
    // never attempt unreachable HMR WebSocket connections while CSS injection still works.
    const noopViteClient = `
const sheetsMap = new Map();
export function updateStyle(id, content) {
  let style = sheetsMap.get(id);
  if (!style) {
    style = document.createElement('style');
    style.setAttribute('type', 'text/css');
    style.setAttribute('data-vite-dev-id', id);
    style.textContent = content;
    document.head.appendChild(style);
    sheetsMap.set(id, style);
  } else {
    style.textContent = content;
  }
}
export function removeStyle(id) {
  const style = sheetsMap.get(id);
  if (style) {
    document.head.removeChild(style);
    sheetsMap.delete(id);
  }
}
export function createHotContext() {
  const noop = () => {};
  return {
    data: {},
    accept: noop,
    acceptExports: noop,
    dispose: noop,
    prune: noop,
    decline: noop,
    invalidate: noop,
    on: noop,
    off: noop,
    send: noop,
  };
}
export function injectQuery(url, queryToInject) {
  if (url[0] !== '.' && url[0] !== '/') return url;
  const pathname = url.replace(/[?#].*$/, '');
  const { search, hash } = new URL(url, 'http://vite.dev');
  return pathname + '?' + queryToInject + (search ? '&' + search.slice(1) : '') + (hash || '');
}
export class ErrorOverlay extends HTMLElement {}
`;

    app.get('/@vite/client', (_req, res) => {
      res.type('application/javascript; charset=utf-8').send(noopViteClient);
    });

    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Aerial Object Classification & Detection server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
