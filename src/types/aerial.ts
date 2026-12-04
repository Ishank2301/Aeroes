export type AerialClass = 'bird' | 'drone';

export type WorkspaceTab =
  | 'inspector'
  | 'dataset'
  | 'augmentation'
  | 'benchmarks'
  | 'python-kit';

export type InferenceMode = 'classification' | 'detection' | 'dual';

export type UseCasePolicy =
  | 'security'
  | 'airport'
  | 'windfarm'
  | 'environmental';

export type ModelArchitectureId =
  | 'efficientnet_b0'
  | 'resnet50'
  | 'mobilenet_v2'
  | 'custom_cnn'
  | 'yolov8n';

export interface BoundingBoxYolo {
  /** Normalized horizontal center [0, 1] */
  xCenter: number;
  /** Normalized vertical center [0, 1] */
  yCenter: number;
  /** Normalized width [0, 1] */
  width: number;
  /** Normalized height [0, 1] */
  height: number;
}

export interface DetectionItem {
  id: string;
  label: AerialClass;
  /** YOLO class_id: 0 = bird, 1 = drone */
  classId: 0 | 1;
  confidence: number;
  bbox: BoundingBoxYolo;
  notes?: string;
}

export interface ClassificationResult {
  predictedClass: AerialClass;
  confidence: number;
  probabilities: {
    bird: number;
    drone: number;
  };
  detections: DetectionItem[];
  sceneSummary: string;
  source: 'baseline' | 'live-vision';
  inferenceMs: number;
  modelName: string;
}

export interface AerialSample {
  id: string;
  filename: string;
  title: string;
  split: 'train' | 'valid' | 'test';
  groundTruth: AerialClass;
  domainContext: UseCasePolicy;
  resolution: string;
  imageUrl: string;
  description: string;
  baselineResult: ClassificationResult;
}

export interface InspectionLogEntry {
  id: string;
  timestamp: string;
  filename: string;
  predictedClass: AerialClass;
  confidence: number;
  detectionCount: number;
  source: 'baseline' | 'live-vision';
  imageUrl: string;
  result: ClassificationResult;
}

export interface DatasetSplitStat {
  split: 'train' | 'valid' | 'test';
  label: string;
  birdCount: number;
  droneCount: number;
  total: number;
  yoloAnnotatedCount: number;
}

export interface ConfusionMatrixCounts {
  /** Actual Bird, Predicted Bird */
  trueBirdPredBird: number;
  /** Actual Bird, Predicted Drone */
  trueBirdPredDrone: number;
  /** Actual Drone, Predicted Bird */
  trueDronePredBird: number;
  /** Actual Drone, Predicted Drone */
  trueDronePredDrone: number;
}

export interface EpochPoint {
  epoch: number;
  trainAcc: number;
  valAcc: number;
  trainLoss: number;
  valLoss: number;
}

export interface ModelBenchmark {
  id: ModelArchitectureId;
  name: string;
  family: 'Custom CNN' | 'Transfer Learning' | 'Object Detection';
  framework: string;
  inputSize: string;
  parametersMillions: number;
  trainingMinutes: number;
  inferenceMsCpu: number;
  earlyStoppingEpoch: number;
  totalEpochsConfigured: number;
  recommendedForDeployment: boolean;
  summary: string;
  confusionMatrix: ConfusionMatrixCounts;
  detectionMetrics?: {
    map50: number;
    map5095: number;
    boxLoss: number;
    clsLoss: number;
  };
  history: EpochPoint[];
}

export interface AugmentationConfig {
  resize224: boolean;
  normalize01: boolean;
  rotationDeg: number;
  flipHorizontal: boolean;
  flipVertical: boolean;
  zoom: number;
  brightnessPct: number;
  cropPct: number;
}

export interface PythonDeliverableFile {
  path: string;
  title: string;
  category: 'Preprocessing' | 'Training' | 'Evaluation' | 'YOLOv8' | 'Deployment' | 'Documentation';
  language: 'python' | 'yaml' | 'text' | 'markdown';
  description: string;
  content: string;
}
