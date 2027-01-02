# Aeroes engineering roadmap

[Application and setup](README.md)

## Current scope

The hosted Express inspector measures an authenticated still image with Sharp. It writes UTC activity counters to Neon. Classification is optional and depends on an explicit user choice, a provider key and a model ID.

The phases below are planned. Each exit check must pass before the next phase. Performance thresholds are proposed release criteria.

## Phase 1 · Immediate hardening and technical debt

**Test upload failures and the daily cap**

- [x] In `api/[operation].ts`, enforce the 3 MB decoded limit, 16 megapixel limit and declared image type together. Add fixtures with corrupt data, a rotated JPEG and a MIME mismatch. Check that rejected requests leave `image_activity` unchanged.
- [x] Keep `/api/measure` available when Gemini is disabled. Distinguish provider timeout, invalid output and exhausted quota in the UI. Return a retry time for a daily quota rejection. Document that failed provider attempts can consume quota.

**Exit check** — With a disposable test database and the counter at 29, two concurrent classifications allow only one provider attempt. The other returns 429. Without provider configuration the same image still yields correct dimensions and mean RGB.

**Phase 1 verification** — Ten tests passed, including the local PostgreSQL tests for two concurrent requests, EXIF rotation and malformed images. The deployed inspector measured a generated PNG and updated the Neon counter. Provider failures were simulated locally. No external Gemini request was made.

## Phase 2 · Production infrastructure and CI/CD

**Package the inspector and its dependencies**

- [x] Add a multi-stage Node 24 Dockerfile. Build Vite assets, then run a non-root Express image with Sharp, `api/[operation].ts` and the allowlisted `ml_pipeline/` files. Bundle the entry point or retain `tsx` for `npm start`.
- [x] Use Docker Compose with an isolated PostgreSQL service and an ephemeral owner key. In GitHub Actions run `npm ci`, `npm run lint`, `npm test`, `npm run build` and a container integration suite. Keep live provider calls out of pull requests.

**Exit check** — In Vercel preview verify `/api/health`, an unauthorized request and an authenticated measurement. Promote only if the preview uses its own database and key. Revert the deployment alias if measurement or counter checks fail.

**Phase 2 delivery** — See [container release](README.md#container-release) for reproducible checks, deployment gates and rollback.

## Phase 3 · Observability and benchmarking

**Measure the cost of each optional analysis**

- [ ] Emit structured request events with status, route, elapsed time and outcome. Split image decoding, provider time and counter writes. Exclude images, filenames, owner credentials and response text.
- [ ] Record provider-reported input and output token counts, model ID, timeouts and daily attempts. Mark unavailable token counts as missing. Compare counts with authenticated `/api/activity` totals at the UTC boundary.

**Exit check** — Replay a fixed, consented test set. Publish p50 and p95 latency, per-class precision, recall and box overlap. Flag p95 regressions above 20% on the same runner and reject malformed or out-of-range boxes.

## Phase 4 · Advanced feature expansion

**Compare detections with reviewed annotations**

- [ ] After the metrics pipeline passes, let a reviewer compare a permitted labeled frame with an explicit provider run. Use `src/utils/metrics.ts` for overlap and show unmatched boxes separately.
- [ ] Offer aggregate disagreement counts by label and size. Keep annotation changes local until the reviewer exports them. Never use a provider response as ground truth.

**Exit check** — On a labeled fixture with one missed object and one extra box, show both errors and reproduce the same counts after export. Declining classification must produce zero outbound provider calls.
