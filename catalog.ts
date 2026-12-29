import type { PythonDeliverableFile } from './src/types/aerial';

export const DELIVERABLE_CATALOG: Array<Omit<PythonDeliverableFile, 'content'>> = [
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
