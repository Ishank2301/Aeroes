import test from 'node:test';
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import postgres from 'postgres';
import sharp from 'sharp';
import app from '../api/[operation].js';

const adminUrl = process.env.AEROES_TEST_ADMIN_URL;
test('image validation, rotation, measurements, provider failures and atomic quota', {
  skip: !adminUrl && 'Set AEROES_TEST_ADMIN_URL to a local disposable PostgreSQL instance',
}, async t => {
  const address = new URL(adminUrl!);
  assert.ok(['127.0.0.1', 'localhost'].includes(address.hostname));
  const database = 'aeroes_test_' + randomBytes(8).toString('hex');
  const admin = postgres(address.href, { max: 1 });
  await admin`CREATE DATABASE ${admin(database)}`;
  address.pathname = '/' + database;
  process.env.DATABASE_URL = address.href;
  process.env.AEROES_OWNER_KEY = randomBytes(32).toString('hex');
  delete process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_MODEL;
  const sql = postgres(address.href);
  const server = app.listen(0, '127.0.0.1');
  t.after(async () => {
    server.close();
    await sql.end();
    await admin`DROP DATABASE ${admin(database)} WITH (FORCE)`;
    await admin.end();
  });
  await once(server, 'listening');
  const bound = server.address();
  assert.ok(bound && typeof bound !== 'string');
  const base = 'http://127.0.0.1:' + bound.port + '/api/';
  const headers = {
    Authorization: 'Bearer ' + process.env.AEROES_OWNER_KEY, 'Content-Type': 'application/json',
  };
  const image = (width: number, height: number) => sharp({
    create: { width, height, channels: 3, background: { r: 19, g: 208, b: 52 } },
  });
  const png = (await image(113, 67).png().toBuffer()).toString('base64');
  const post = (path = 'analyze', imageBase64 = png, mimeType = 'image/png') =>
    fetch(base + path, { method: 'POST', headers, body: JSON.stringify({ imageBase64, mimeType }) });
  const counts = async () => (await fetch(base + 'activity', { headers })).json();
  const start = await counts();
  const oversized = (await image(4001, 4000).png().toBuffer()).toString('base64');
  for (const path of ['measure', 'analyze']) {
    assert.equal((await post(path, 'YWJj')).status, 422);
    assert.equal((await post(path, png, 'image/jpeg')).status, 422);
    assert.equal((await post(path, 'data:image/jpeg;base64,' + png)).status, 422);
    assert.equal((await post(path, oversized)).status, 422);
    assert.equal((await post(path, Buffer.alloc(3 * 1024 * 1024 + 1).toString('base64'))).status, 400);
  }
  assert.equal((await post()).status, 503);
  assert.deepEqual(await counts(), start);
  const stats = await (await post('measure')).json();
  assert.deepEqual([stats.width, stats.height, ...stats.rgb], [113, 67, 19, 208, 52]);
  const jpeg = await image(30, 20).withMetadata({ orientation: 6 }).jpeg().toBuffer();
  const rotated = await (await post('measure', jpeg.toString('base64'), 'image/jpeg')).json();
  assert.deepEqual([rotated.width, rotated.height], [20, 30]);

  process.env.GEMINI_API_KEY = 'test-only';
  process.env.GEMINI_MODEL = 'test-only';
  let calls = 0;
  let failure = 504;
  app.locals.createVision = () => ({ models: { generateContent: async () => {
    calls++;
    if (failure) throw { status: failure };
    return { text: 'invalid' };
  } } });
  assert.equal((await post()).status, 504);
  failure = 429;
  assert.match((await (await post()).json()).error, /provider quota/);
  failure = 0;
  assert.equal((await post()).status, 502);
  assert.equal((await counts()).classifications, 3);
  await sql`UPDATE image_activity SET classifications = 29`;
  calls = 0;
  const responses = await Promise.all([post(), post()]);
  assert.deepEqual(responses.map(r => r.status).sort(), [429, 502]);
  assert.equal(calls, 1);
  const capped = responses.find(r => r.status === 429)!;
  assert.equal(new Date((await capped.json()).retryAt).toUTCString(), capped.headers.get('Retry-After'));
  assert.deepEqual(await counts(), { measurements: 2, classifications: 30 });
});
