import type {
  AerialClass,
  AugmentationConfig,
  BoundingBoxYolo,
  ConfusionMatrixCounts,
  DetectionItem,
  UseCasePolicy,
} from '../types/aerial';

export interface DerivedClassificationMetrics {
  totalSamples: number;
  accuracy: number;
  birdSupport: number;
  droneSupport: number;
  birdPrecision: number;
  birdRecall: number;
  birdF1: number;
  dronePrecision: number;
  droneRecall: number;
  droneF1: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  weightedF1: number;
}

export interface ClassWeightResult {
  total: number;
  birdRatio: number;
  droneRatio: number;
  imbalanceRatio: number;
  birdWeight: number;
  droneWeight: number;
  severity: 'Balanced' | 'Mild Imbalance' | 'Moderate Imbalance';
}

export interface AirspaceAdvisory {
  level: 'Nominal' | 'Caution' | 'Alert';
  headline: string;
  action: string;
  policyLabel: string;
}

export interface BoxCornerPercentages {
  leftPct: number;
  topPct: number;
  widthPct: number;
  heightPct: number;
}

function safeDivide(numerator: number, denominator: number): number {
  if (denominator <= 0) return 0;
  return numerator / denominator;
}

function clamp01(value: number): number {
  if (Number.isNaN(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

export function computeBinaryMetrics(
  cm: ConfusionMatrixCounts,
): DerivedClassificationMetrics {
  const {
    trueBirdPredBird: bb,
    trueBirdPredDrone: bd,
    trueDronePredBird: db,
    trueDronePredDrone: dd,
  } = cm;

  const birdSupport = bb + bd;
  const droneSupport = db + dd;
  const totalSamples = birdSupport + droneSupport;

  const accuracy = safeDivide(bb + dd, totalSamples);

  const birdPrecision = safeDivide(bb, bb + db);
  const birdRecall = safeDivide(bb, birdSupport);
  const birdF1 = safeDivide(2 * birdPrecision * birdRecall, birdPrecision + birdRecall);

  const dronePrecision = safeDivide(dd, dd + bd);
  const droneRecall = safeDivide(dd, droneSupport);
  const droneF1 = safeDivide(2 * dronePrecision * droneRecall, dronePrecision + droneRecall);

  const macroPrecision = (birdPrecision + dronePrecision) / 2;
  const macroRecall = (birdRecall + droneRecall) / 2;
  const macroF1 = (birdF1 + droneF1) / 2;
  const weightedF1 = safeDivide(
    birdF1 * birdSupport + droneF1 * droneSupport,
    totalSamples,
  );

  return {
    totalSamples,
    accuracy,
    birdSupport,
    droneSupport,
    birdPrecision,
    birdRecall,
    birdF1,
    dronePrecision,
    droneRecall,
    droneF1,
    macroPrecision,
    macroRecall,
    macroF1,
    weightedF1,
  };
}

export function computeClassWeights(
  birdCount: number,
  droneCount: number,
): ClassWeightResult {
  const total = birdCount + droneCount;
  const birdRatio = safeDivide(birdCount, total);
  const droneRatio = safeDivide(droneCount, total);

  const majority = Math.max(birdCount, droneCount);
  const minority = Math.min(birdCount, droneCount);
  const imbalanceRatio = minority > 0 ? majority / minority : 0;

  // Scikit-learn balanced formula: n_samples / (n_classes * n_samples_class)
  const birdWeight = safeDivide(total, 2 * birdCount);
  const droneWeight = safeDivide(total, 2 * droneCount);

  let severity: ClassWeightResult['severity'] = 'Balanced';
  if (imbalanceRatio >= 1.5) {
    severity = 'Moderate Imbalance';
  } else if (imbalanceRatio >= 1.1) {
    severity = 'Mild Imbalance';
  }

  return {
    total,
    birdRatio,
    droneRatio,
    imbalanceRatio,
    birdWeight,
    droneWeight,
    severity,
  };
}

export function yoloToBoxCorners(box: BoundingBoxYolo): BoxCornerPercentages {
  const xMin = clamp01(box.xCenter - box.width / 2);
  const yMin = clamp01(box.yCenter - box.height / 2);
  const xMax = clamp01(box.xCenter + box.width / 2);
  const yMax = clamp01(box.yCenter + box.height / 2);

  return {
    leftPct: xMin * 100,
    topPct: yMin * 100,
    widthPct: Math.max(0, (xMax - xMin) * 100),
    heightPct: Math.max(0, (yMax - yMin) * 100),
  };
}

export function formatYoloLine(det: DetectionItem): string {
  const { xCenter, yCenter, width, height } = det.bbox;
  return [
    det.classId,
    clamp01(xCenter).toFixed(6),
    clamp01(yCenter).toFixed(6),
    clamp01(width).toFixed(6),
    clamp01(height).toFixed(6),
  ].join(' ');
}

export function computeBoxIoU(a: BoundingBoxYolo, b: BoundingBoxYolo): number {
  const ax1 = clamp01(a.xCenter - a.width / 2);
  const ay1 = clamp01(a.yCenter - a.height / 2);
  const ax2 = clamp01(a.xCenter + a.width / 2);
  const ay2 = clamp01(a.yCenter + a.height / 2);

  const bx1 = clamp01(b.xCenter - b.width / 2);
  const by1 = clamp01(b.yCenter - b.height / 2);
  const bx2 = clamp01(b.xCenter + b.width / 2);
  const by2 = clamp01(b.yCenter + b.height / 2);

  const interX1 = Math.max(ax1, bx1);
  const interY1 = Math.max(ay1, by1);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);

  const interArea = Math.max(0, interX2 - interX1) * Math.max(0, interY2 - interY1);
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const unionArea = areaA + areaB - interArea;

  return safeDivide(interArea, unionArea);
}

export function filterDetectionsByConfidence(
  detections: DetectionItem[],
  threshold: number,
): DetectionItem[] {
  return detections
    .filter((item) => item.confidence >= threshold)
    .sort((a, b) => b.confidence - a.confidence);
}

export function evaluateAirspaceAdvisory(
  policy: UseCasePolicy,
  filteredDetections: DetectionItem[],
  predictedClass: AerialClass,
  confidence: number,
): AirspaceAdvisory {
  const droneCount = filteredDetections.filter((d) => d.label === 'drone').length;
  const birdCount = filteredDetections.filter((d) => d.label === 'bird').length;
  const hasDrone = droneCount > 0 || (filteredDetections.length === 0 && predictedClass === 'drone');
  const hasBird = birdCount > 0 || (filteredDetections.length === 0 && predictedClass === 'bird');
  const pct = (confidence * 100).toFixed(1);

  switch (policy) {
    case 'security':
      if (hasDrone) {
        return {
          level: 'Alert',
          policyLabel: 'Security & Defense Surveillance',
          headline: `Unauthorized UAV signature detected (${droneCount || 1} target${(droneCount || 1) > 1 ? 's' : ''}, ${pct}% conf.)`,
          action: 'Escalate to perimeter security console and initiate optical gimbal tracking.',
        };
      }
      return {
        level: 'Nominal',
        policyLabel: 'Security & Defense Surveillance',
        headline: `Avian biological target confirmed (${pct}% conf.)`,
        action: 'Suppress false-positive UAS intrusion alarm and continue routine sector sweep.',
      };

    case 'airport':
      if (hasDrone) {
        return {
          level: 'Alert',
          policyLabel: 'Airport Runway Safety',
          headline: `Drone incursion inside approach corridor (${pct}% conf.)`,
          action: 'Notify Air Traffic Control immediately and hold active runway departures.',
        };
      }
      if (hasBird) {
        return {
          level: birdCount >= 2 ? 'Alert' : 'Caution',
          policyLabel: 'Airport Runway Safety',
          headline:
            birdCount >= 2
              ? `Multi-bird flock near runway zone (${birdCount} detections)`
              : `Single bird detected in approach airspace (${pct}% conf.)`,
          action: 'Dispatch wildlife hazard dispersal unit and broadcast bird-strike advisory.',
        };
      }
      return {
        level: 'Nominal',
        policyLabel: 'Airport Runway Safety',
        headline: 'Runway approach corridor clear above active threshold',
        action: 'Maintain passive optical monitoring.',
      };

    case 'windfarm':
      if (hasBird) {
        return {
          level: 'Caution',
          policyLabel: 'Wind Farm Wildlife Protection',
          headline: `Raptor / avian trajectory near turbine array (${birdCount || 1} tracked)`,
          action: 'Trigger automated turbine curtailment review to prevent rotor collision.',
        };
      }
      return {
        level: 'Nominal',
        policyLabel: 'Wind Farm Wildlife Protection',
        headline: `Inspection UAV classified (${pct}% conf.)`,
        action: 'Verify scheduled blade-inspection flight plan; no wildlife curtailment needed.',
      };

    case 'environmental':
      if (hasBird) {
        return {
          level: 'Nominal',
          policyLabel: 'Environmental Research',
          headline: `Avian observation logged (${birdCount || 1} specimen${(birdCount || 1) > 1 ? 's' : ''})`,
          action: 'Append timestamped bounding coordinates to seasonal migration census dataset.',
        };
      }
      return {
        level: 'Caution',
        policyLabel: 'Environmental Research',
        headline: `Non-biological aerial vehicle filtered (${pct}% conf.)`,
        action: 'Exclude frame from wildlife population count to prevent drone misclassification.',
      };
  }
}

const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB

export function validateImageFile(file: {
  name: string;
  type: string;
  size: number;
}): { valid: boolean; error?: string } {
  if (!file.name || file.size <= 0) {
    return { valid: false, error: 'Selected image file is empty.' };
  }
  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    return {
      valid: false,
      error: `Unsupported file format "${file.type || 'unknown'}". Upload a JPG, PNG, or WebP aerial image.`,
    };
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return {
      valid: false,
      error: `File exceeds the 10 MB limit (${(file.size / (1024 * 1024)).toFixed(1)} MB uploaded).`,
    };
  }
  return { valid: true };
}

export function generateAugmentationCode(config: AugmentationConfig): string {
  const rotFactor = (Math.abs(config.rotationDeg) / 360).toFixed(3);
  const zoomFactor = Math.max(0, config.zoom - 1).toFixed(2);
  const brightnessDelta = (Math.abs(config.brightnessPct) / 100).toFixed(2);
  const flipMode =
    config.flipHorizontal && config.flipVertical
      ? 'horizontal_and_vertical'
      : config.flipHorizontal
        ? 'horizontal'
        : config.flipVertical
          ? 'vertical'
          : null;

  const layers: string[] = [];
  if (config.resize224) {
    layers.push('    tf.keras.layers.Resizing(224, 224),');
  }
  if (config.normalize01) {
    layers.push('    tf.keras.layers.Rescaling(1.0 / 255.0),');
  }
  if (flipMode) {
    layers.push(`    tf.keras.layers.RandomFlip("${flipMode}"),`);
  }
  if (Math.abs(config.rotationDeg) > 0) {
    layers.push(`    tf.keras.layers.RandomRotation(factor=${rotFactor}),  # +/- ${Math.abs(config.rotationDeg)} deg`);
  }
  if (config.zoom > 1.0) {
    layers.push(`    tf.keras.layers.RandomZoom(height_factor=(-${zoomFactor}, 0.0)),`);
  }
  if (Math.abs(config.brightnessPct) > 0) {
    layers.push(`    tf.keras.layers.RandomBrightness(factor=${brightnessDelta}, value_range=(0.0, 1.0)),`);
  }
  if (config.cropPct > 0) {
    const keep = Math.max(128, Math.round(224 * (1 - config.cropPct / 100)));
    layers.push(`    tf.keras.layers.RandomCrop(height=${keep}, width=${keep}),`);
    layers.push('    tf.keras.layers.Resizing(224, 224),');
  }

  return [
    'import tensorflow as tf',
    '',
    'data_augmentation = tf.keras.Sequential([',
    ...layers,
    '], name="aerial_augmentation_pipeline")',
  ].join('\n');
}
