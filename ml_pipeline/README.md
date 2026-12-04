# Aerial Object Classification & Detection

Deep learning computer vision solution for distinguishing **Birds** vs. **Drones** in aerial surveillance imagery using a Custom CNN, Transfer Learning (EfficientNetB0, ResNet50, MobileNetV2), optional YOLOv8 object detection, and interactive deployment (Streamlit + full-stack web workbench).

## Dataset Summary

| Split | Bird Images | Drone Images | Total | YOLOv8 Labels |
| :--- | ---: | ---: | ---: | ---: |
| Train | 1,414 | 1,248 | 2,662 | 2,662 |
| Validation | 217 | 225 | 442 | 442 |
| Test | 121 | 94 | 215 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** | **3,319** |

## Project Structure

```text
ml_pipeline/
├── preprocessing.py        # Dataset audit, 224x224 resize, [0,1] normalization, augmentation
├── train_custom_cnn.py     # 4-block Custom CNN with BatchNorm, Dropout, EarlyStopping
├── train_transfer.py       # EfficientNetB0 / ResNet50 / MobileNetV2 two-stage fine-tuning
├── evaluate.py             # Test set confusion matrix, curves, precision/recall/F1 comparison
├── train_yolo.py           # Ultralytics YOLOv8 training, test validation, and inference
├── data.yaml               # YOLOv8 dataset configuration (0: bird, 1: drone)
├── streamlit_app.py        # Interactive Streamlit classification & detection app
└── requirements.txt        # Python ML dependencies
```

## Quick Start (Python ML & Streamlit Pipeline)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r ml_pipeline/requirements.txt

# 1. Inspect dataset splits and compute class weights
python ml_pipeline/preprocessing.py --data_dir ./classification_dataset

# 2. Train Custom CNN baseline
python ml_pipeline/train_custom_cnn.py --data_dir ./classification_dataset --epochs 30

# 3. Train Transfer Learning models (EfficientNetB0, ResNet50, MobileNetV2)
python ml_pipeline/train_transfer.py --backbone efficientnet_b0 --data_dir ./classification_dataset
python ml_pipeline/train_transfer.py --backbone resnet50 --data_dir ./classification_dataset
python ml_pipeline/train_transfer.py --backbone mobilenet_v2 --data_dir ./classification_dataset

# 4. Evaluate and generate comparison report + confusion matrices
python ml_pipeline/evaluate.py --data_dir ./classification_dataset --models_dir ./artifacts/models

# 5. (Optional) Train & validate YOLOv8 detector
python ml_pipeline/train_yolo.py --mode train --data ml_pipeline/data.yaml --epochs 50

# 6. Launch Streamlit app
streamlit run ml_pipeline/streamlit_app.py
```
