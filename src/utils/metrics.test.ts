import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeBinaryMetrics,
  computeBoxIoU,
  computeClassWeights,
  evaluateAirspaceAdvisory,
  filterDetectionsByConfidence,
  formatYoloLine,
  generateAugmentationCode,
  validateImageFile,
  yoloToBoxCorners,
} from './metrics';
import type { DetectionItem } from '../types/aerial';

test('computeBinaryMetrics computes exact accuracy, precision, recall, and F1 on test set n=215', () => {
  const metrics = computeBinaryMetrics({
    trueBirdPredBird: 118,
    trueBirdPredDrone: 3,
    trueDronePredBird: 3,
    trueDronePredDrone: 91,
  });

  assert.equal(metrics.totalSamples, 215);
  assert.equal(metrics.birdSupport, 121);
  assert.equal(metrics.droneSupport, 94);
  assert.ok(Math.abs(metrics.accuracy - 209 / 215) < 1e-9);
  assert.ok(Math.abs(metrics.birdPrecision - 118 / 121) < 1e-9);
  assert.ok(Math.abs(metrics.birdRecall - 118 / 121) < 1e-9);
  assert.ok(Math.abs(metrics.dronePrecision - 91 / 94) < 1e-9);
  assert.ok(Math.abs(metrics.droneRecall - 91 / 94) < 1e-9);
  assert.ok(metrics.macroF1 > 0.97);
});

test('computeClassWeights calculates balanced sklearn weights for train split (1414 bird, 1248 drone)', () => {
  const weights = computeClassWeights(1414, 1248);

  assert.equal(weights.total, 2662);
  assert.equal(weights.severity, 'Mild Imbalance');
  assert.ok(Math.abs(weights.birdWeight - 2662 / (2 * 1414)) < 1e-9);
  assert.ok(Math.abs(weights.droneWeight - 2662 / (2 * 1248)) < 1e-9);
  assert.ok(weights.droneWeight > weights.birdWeight);
});

test('yoloToBoxCorners clamps boxes safely within [0, 100] percentages', () => {
  const corners = yoloToBoxCorners({
    xCenter: 0.5,
    yCenter: 0.4,
    width: 0.4,
    height: 0.2,
  });

  assert.ok(Math.abs(corners.leftPct - 30) < 1e-6);
  assert.ok(Math.abs(corners.topPct - 30) < 1e-6);
  assert.ok(Math.abs(corners.widthPct - 40) < 1e-6);
  assert.ok(Math.abs(corners.heightPct - 20) < 1e-6);

  const clamped = yoloToBoxCorners({
    xCenter: 0.95,
    yCenter: 0.95,
    width: 0.4,
    height: 0.4,
  });
  assert.ok(clamped.leftPct + clamped.widthPct <= 100.0001);
  assert.ok(clamped.topPct + clamped.heightPct <= 100.0001);
});

test('formatYoloLine outputs strict 6-decimal YOLOv8 annotation string', () => {
  const det: DetectionItem = {
    id: 'd-1',
    label: 'drone',
    classId: 1,
    confidence: 0.96,
    bbox: { xCenter: 0.505, yCenter: 0.465, width: 0.49, height: 0.31 },
  };
  assert.equal(formatYoloLine(det), '1 0.505000 0.465000 0.490000 0.310000');
});

test('computeBoxIoU returns 1 for identical boxes and 0 for disjoint boxes', () => {
  const boxA = { xCenter: 0.25, yCenter: 0.25, width: 0.2, height: 0.2 };
  const boxB = { xCenter: 0.75, yCenter: 0.75, width: 0.2, height: 0.2 };
  assert.ok(Math.abs(computeBoxIoU(boxA, boxA) - 1) < 1e-9);
  assert.equal(computeBoxIoU(boxA, boxB), 0);
});

test('filterDetectionsByConfidence filters and orders detections descending', () => {
  const items: DetectionItem[] = [
    {
      id: 'b-1',
      label: 'bird',
      classId: 0,
      confidence: 0.62,
      bbox: { xCenter: 0.3, yCenter: 0.3, width: 0.2, height: 0.2 },
    },
    {
      id: 'b-2',
      label: 'bird',
      classId: 0,
      confidence: 0.94,
      bbox: { xCenter: 0.6, yCenter: 0.5, width: 0.2, height: 0.2 },
    },
    {
      id: 'b-3',
      label: 'drone',
      classId: 1,
      confidence: 0.41,
      bbox: { xCenter: 0.8, yCenter: 0.2, width: 0.1, height: 0.1 },
    },
  ];

  const filtered = filterDetectionsByConfidence(items, 0.5);
  assert.equal(filtered.length, 2);
  assert.equal(filtered[0].id, 'b-2');
  assert.equal(filtered[1].id, 'b-1');
});

test('evaluateAirspaceAdvisory escalates drone in security mode and multi-bird flock in airport mode', () => {
  const droneDet: DetectionItem[] = [
    {
      id: '1',
      label: 'drone',
      classId: 1,
      confidence: 0.97,
      bbox: { xCenter: 0.5, yCenter: 0.5, width: 0.3, height: 0.2 },
    },
  ];
  const secAdv = evaluateAirspaceAdvisory('security', droneDet, 'drone', 0.97);
  assert.equal(secAdv.level, 'Alert');

  const flockDet: DetectionItem[] = [
    {
      id: '1',
      label: 'bird',
      classId: 0,
      confidence: 0.95,
      bbox: { xCenter: 0.4, yCenter: 0.3, width: 0.2, height: 0.2 },
    },
    {
      id: '2',
      label: 'bird',
      classId: 0,
      confidence: 0.91,
      bbox: { xCenter: 0.7, yCenter: 0.4, width: 0.2, height: 0.2 },
    },
  ];
  const airportAdv = evaluateAirspaceAdvisory('airport', flockDet, 'bird', 0.95);
  assert.equal(airportAdv.level, 'Alert');
  assert.match(airportAdv.headline, /2 detections/);
});

test('validateImageFile rejects unsupported MIME types and oversized files', () => {
  assert.equal(
    validateImageFile({ name: 'sample.jpg', type: 'image/jpeg', size: 250_000 }).valid,
    true,
  );
  assert.equal(
    validateImageFile({ name: 'doc.pdf', type: 'application/pdf', size: 120_000 }).valid,
    false,
  );
  assert.equal(
    validateImageFile({ name: 'huge.png', type: 'image/png', size: 15 * 1024 * 1024 }).valid,
    false,
  );
});

test('generateAugmentationCode reflects active transform parameters', () => {
  const code = generateAugmentationCode({
    resize224: true,
    normalize01: true,
    rotationDeg: 18,
    flipHorizontal: true,
    flipVertical: false,
    zoom: 1.2,
    brightnessPct: 15,
    cropPct: 10,
  });

  assert.match(code, /Resizing\(224, 224\)/);
  assert.match(code, /Rescaling\(1\.0 \/ 255\.0\)/);
  assert.match(code, /RandomFlip\("horizontal"\)/);
  assert.match(code, /RandomRotation/);
  assert.match(code, /RandomZoom/);
  assert.match(code, /RandomBrightness/);
  assert.match(code, /RandomCrop/);
});
