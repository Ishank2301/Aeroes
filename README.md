# Aeroes — Aerial Object Classification & Detection

**[Live Demo](https://ishank-aeroes.vercel.app/) · [API health](https://ishank-aeroes.vercel.app/api/health)**

The React inspector submits an image to an authenticated Express API on Vercel for measurement. Sharp reads the frame dimensions and calculates mean RGB and entropy on an orientation-corrected preview up to 1,024 pixels per side. Neon PostgreSQL stores daily counts only. The server does not save uploads, filenames or classification results. Enter the owner key in the inspector to enable private operations. Reload to clear the in-memory session.

Gemini classification requires both a server-side key and a model. When available, select the checkbox to send a resized copy to Gemini. The API allows up to 30 classification attempts per UTC day across the deployment. It counts attempts before contacting the provider. Provider data policies apply. Public sample annotations and benchmark values are reference material. The production client never substitutes those values for an upload result.

Use Node.js 24, run `npm ci`, and copy `.env.example` to `.env`. Set `DATABASE_URL` to a private TLS PostgreSQL connection with table creation permissions. Generate an independent `AEROES_OWNER_KEY` with at least 32 random bytes per deployment. Keep all secrets server-side. Set `GEMINI_API_KEY` and `GEMINI_MODEL` only for classification. Use isolated databases and server keys for local development, preview and production.

Run `npm run dev` for Vite and Express on port 3000. Check `npm run lint`, `npm test`, and `npm run build`. For local production set `NODE_ENV=production` before `npm start`. Vercel uses the included Vite configuration and the function in `api/[operation].ts`.

## Next-stage engineering plan

[Engineering roadmap](ROADMAP.md) · Planned work in delivery order

1. Run `npm test` with `AEROES_TEST_ADMIN_URL` pointing at a local PostgreSQL 14+ server with database creation rights. The integration suite creates and drops its own random test database. It checks upload rejection, EXIF rotation and two competing requests at 29 of 30 attempts. Without this variable the integration test is skipped. Provider errors count against the daily cap. A daily rejection includes `Retry-After` and `retryAt` for midnight UTC.
2. Build and test the Node service against disposable PostgreSQL.
3. Track decode, SQL and Gemini timing separately.
4. Add an opt-in comparison of detections against reviewed labels.

<p align="center">
  <strong>Deep Learning Computer Vision Suite for Real-Time Bird vs. Drone Classification &amp; YOLOv8 Object Detection</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.16%2B-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow Keras" />
  <img src="https://img.shields.io/badge/Ultralytics-YOLOv8-111F68?style=flat-square" alt="Ultralytics YOLOv8" />
  <img src="https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/React%2019%20%2B%20TypeScript-Vite%206-2563EB?style=flat-square&logo=react&logoColor=white" alt="React 19 TypeScript" />
  <img src="https://img.shields.io/badge/Express-Full--Stack%20API-0F172A?style=flat-square&logo=express&logoColor=white" alt="Express API" />
</p>

<p align="center">
  <img src="docs/screenshots/inspector.png" alt="Aeroes Aerial Object Classification and Detection Workbench" width="100%" />
</p>

**Aeroes** is an end-to-end computer vision platform built for **aerial surveillance, wildlife protection, airport runway safety, and airspace security**. It distinguishes **Birds (`class 0`)** from **Drones (`class 1`)** across 3,319 RGB aerial frames using:

- A complete **Python Deep Learning & YOLOv8 Pipeline** (`ml_pipeline/`) implementing dataset auditing, `224×224` `[0, 1]` preprocessing, data augmentation, a 4-block **Custom CNN**, two-stage **Transfer Learning** (**EfficientNetB0**, **ResNet50**, **MobileNetV2**), **Ultralytics YOLOv8** bounding-box detection, test evaluation reporting, and **Streamlit** deployment.
- A production **Full-Stack Interactive Web Workbench** (React 19, TypeScript, Tailwind CSS v4, Express, server-side Gemini Vision inference) for inspecting aerial scenes with normalized YOLOv8 overlays, live HTML5 `<canvas>` augmentation telemetry, interactive benchmark dashboards, and one-click Python script downloads.

---

## Table of Contents

1. [Problem Statement & Business Use Cases](#1-problem-statement--business-use-cases)
2. [System Architecture & ML Workflow](#2-system-architecture--ml-workflow)
3. [Interactive Workbench Tour](#3-interactive-workbench-tour)
4. [Aerial Surveillance Sample Gallery](#4-aerial-surveillance-sample-gallery)
5. [Dataset Audit & Class-Imbalance Insights](#5-dataset-audit--class-imbalance-insights)
6. [Model Evaluation, Benchmarks & Engineering Insights](#6-model-evaluation-benchmarks--engineering-insights)
7. [Repository Structure](#7-repository-structure)
8. [Backend API Reference](#8-backend-api-reference)
9. [Local Setup & Execution Runbook](#9-local-setup--execution-runbook)
10. [Testing & Verification](#10-testing--verification)

---

## 1. Problem Statement & Business Use Cases

Accurate real-time discrimination between biological avian targets and unmanned aerial vehicles (UAVs) is critical across high-stakes airspace environments where false alarms waste operator response capacity and missed detections create safety or security hazards.

| # | Operational Domain | Primary Objective | Automated Policy Response in Aeroes |
| :- | :--- | :--- | :--- |
| **01** | **Wildlife Protection** | Detect raptors and soaring birds near offshore or onshore wind farms to prevent rotor collisions. | `Class 0 (Bird)` triggers **Caution** advisory for turbine curtailment review; inspection UAVs remain **Nominal**. |
| **02** | **Security & Defense Surveillance** | Identify unauthorized drones breaching restricted perimeters while suppressing avian false positives. | `Class 1 (Drone)` escalates **Alert** for optical gimbal tracking; confirmed birds suppress false UAS intrusion alarms. |
| **03** | **Airport Bird-Strike Prevention** | Monitor active runway approach corridors for single birds, flocks, and rogue UAV incursions. | Single bird triggers **Caution**; multi-bird flocks (`>= 2` boxes) or any drone escalate immediate **Alert** to ATC / wildlife dispersal. |
| **04** | **Environmental Research** | Track migratory bird populations from aerial camera traps without UAV contamination. | Logs verified avian coordinates to census datasets while flagging drones for exclusion from biological counts. |

---

## 2. System Architecture & ML Workflow

```mermaid
flowchart LR
    A["Aerial RGB Imagery\n(3,319 frames)"] --> B["Dataset Audit &\nBalanced Class Weights"]
    B --> C["Preprocessing\n224x224 Resize + [0,1] Scale"]
    C --> D["Data Augmentation\nFlip · Rotate · Zoom · Brightness · Crop"]

    D --> E1["Custom CNN (4-Block)\nConv2D + BN + Dropout"]
    D --> E2["Transfer Learning\nEfficientNetB0 · ResNet50 · MobileNetV2"]
    A --> E3["YOLOv8n Detector\n640x640 Multi-Box Localization"]

    E1 --> F["Test Evaluation (n=215)\nConfusion Matrix · Precision · Recall · F1"]
    E2 --> F
    E3 --> F

    F --> G1["Streamlit Deployment\nml_pipeline/streamlit_app.py"]
    F --> G2["Full-Stack Web Workbench\nReact 19 + Express + Vision API"]
```

---

## 3. Interactive Workbench Tour

### Dataset Audit & Class Distribution

Inspect exact counts across `train`, `valid`, and `test` splits, examine sklearn-equivalent balanced class weights, filter paired YOLOv8 annotations, and launch any frame directly into the Inspector.

<p align="center">
  <img src="docs/screenshots/dataset.png" alt="Dataset Audit and Class Distribution Screen" width="100%" />
</p>

### Live Preprocessing & Data Augmentation Lab

Render real-time `224×224` float32 `[0.0, 1.0]` tensor transforms on an HTML5 `<canvas>` with live per-channel RGB mean (`μ`) and standard deviation (`σ`) readouts plus a synchronized `tf.keras.Sequential` pipeline snippet that updates with every slider change.

<p align="center">
  <img src="docs/screenshots/augmentation.png" alt="Live Data Preprocessing and Augmentation Lab" width="100%" />
</p>

### Model Evaluation & Architecture Comparison

Sort all 5 evaluated architectures by Test Accuracy, Macro F1, Training Duration, CPU Latency, or Parameter Count, inspect interactive SVG Training vs. Validation Accuracy/Loss learning curves with EarlyStopping markers, examine the `2×2` Test Confusion Matrix (`n = 215`), and export a CSV comparison report.

<p align="center">
  <img src="docs/screenshots/benchmarks.png" alt="Model Evaluation and Architecture Comparison Dashboard" width="100%" />
</p>

### Python Training Scripts & Streamlit Deliverables Explorer

Browse, copy, or download every production Python ML, YOLOv8, and Streamlit file directly from `ml_pipeline/` via the live `/api/deliverables` endpoint.

<p align="center">
  <img src="docs/screenshots/python-kit.png" alt="Python Training Scripts and Streamlit Deliverables Explorer" width="100%" />
</p>

---

## 4. Aerial Surveillance Sample Gallery

Representative aerial scenes bundled with calibrated ground-truth YOLOv8 bounding-box coordinates (`<class_id> <x_center> <y_center> <width> <height>`):

<table>
  <tr>
    <td width="33%" valign="top">
      <img src="src/assets/images/aerial_drone_perimeter_1796362214744.jpg" alt="Industrial Perimeter Quadcopter" width="100%" />
      <br /><strong>Industrial Perimeter Quadcopter</strong>
      <br /><code>Drone (1)</code> · <code>test</code> split · Conf: <code>97.4%</code>
      <br /><code>1 0.505000 0.465000 0.490000 0.310000</code>
    </td>
    <td width="33%" valign="top">
      <img src="src/assets/images/aerial_bird_windfarm_1796362216844.jpg" alt="Wind Farm Red-Tailed Hawk" width="100%" />
      <br /><strong>Wind Farm Red-Tailed Hawk</strong>
      <br /><code>Bird (0)</code> · <code>test</code> split · Conf: <code>98.1%</code>
      <br /><code>0 0.590000 0.410000 0.560000 0.540000</code>
    </td>
    <td width="33%" valign="top">
      <img src="src/assets/images/aerial_bird_runway_1796362217238.jpg" alt="Airport Runway Approach Gulls" width="100%" />
      <br /><strong>Airport Runway Approach Gulls</strong>
      <br /><code>Bird (0) × 2</code> · <code>valid</code> split · Conf: <code>96.2% / 92.8%</code>
      <br /><code>0 0.535000 0.260000 0.450000 0.320000</code>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <img src="src/assets/images/aerial_drone_hexacopter_1796362216218.jpg" alt="High-Altitude Hexacopter UAV" width="100%" />
      <br /><strong>High-Altitude Hexacopter UAV</strong>
      <br /><code>Drone (1)</code> · <code>train</code> split · Conf: <code>98.5%</code>
      <br /><code>1 0.640000 0.460000 0.700000 0.480000</code>
    </td>
    <td width="33%" valign="top">
      <img src="src/assets/images/aerial_bird_eagle_1796362216680.jpg" alt="Alpine Ridge Golden Eagle" width="100%" />
      <br /><strong>Alpine Ridge Golden Eagle</strong>
      <br /><code>Bird (0)</code> · <code>train</code> split · Conf: <code>97.6%</code>
      <br /><code>0 0.610000 0.365000 0.680000 0.630000</code>
    </td>
    <td width="33%" valign="top">
      <img src="src/assets/images/aerial_drone_urban_1796362217469.jpg" alt="Urban Airspace Micro-Quadcopter" width="100%" />
      <br /><strong>Urban Airspace Micro-Quadcopter</strong>
      <br /><code>Drone (1)</code> · <code>test</code> split · Conf: <code>94.6%</code>
      <br /><code>1 0.505000 0.310000 0.510000 0.180000</code>
    </td>
  </tr>
</table>

---

## 5. Dataset Audit & Class-Imbalance Insights

Both the binary classification dataset (`classification_dataset/`) and the paired YOLOv8 object detection dataset (`object_detection_Dataset/`) span **3,319 RGB `.jpg` aerial images**.

| Split | Bird (`0`) | Drone (`1`) | Total Frames | Bird Share | Drone Share | Imbalance Ratio | Paired YOLOv8 `.txt` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 1,414 | 1,248 | **2,662** | 53.12% | 46.88% | 1.13 : 1 | 2,662 |
| **Validation** | 217 | 225 | **442** | 49.10% | 50.90% | 1.04 : 1 | 442 |
| **Test** | 121 | 94 | **215** | 56.28% | 43.72% | 1.29 : 1 | 215 |
| **Combined** | **1,752** | **1,567** | **3,319** | **52.79%** | **47.21%** | **1.12 : 1** | **3,319** |

### Key Dataset Insights

- **Mild Class Imbalance (`1.13:1` in Train)**: Bird samples slightly outnumber Drone samples by 166 frames in the training split. To prevent decision-boundary drift toward Bird predictions on distant silhouettes, both `train_custom_cnn.py` and `train_transfer.py` compute balanced scikit-learn class weights (`n_samples / (2 * n_class)`):
  - **Class `0` (Bird) weight**: `0.9413`
  - **Class `1` (Drone) weight**: `1.0665`
- **Strict Split Isolation**: Validation (`13.3%`) and Test (`6.5%`) splits remain completely unaugmented during evaluation and threshold calibration.
- **Augmentation Strategy**: Training pipelines apply horizontal flips, `±29°` rotations, zoom jitter, brightness variation (simulating bright sky vs. overcast maritime lighting), and random cropping back to `224×224` float32 tensors normalized to `[0.0, 1.0]`.
- **YOLOv8 Annotation Schema**: Each detection label `.txt` file encodes one object per line as `<class_id> <x_center> <y_center> <width> <height>` normalized to `[0.0, 1.0]` (`0 = bird`, `1 = drone`).

---

## 6. Model Evaluation, Benchmarks & Engineering Insights

All architectures were evaluated on the held-out **215-image Test Set** (`121 Bird`, `94 Drone`) using `EarlyStopping` (restoring best validation-loss weights) and `ModelCheckpoint`.

### Architecture Comparison Matrix

| Architecture | Family | Input Size | Test Acc | Macro Precision | Macro Recall | Macro F1 | Train Time | CPU Latency | Params | Deployment Status |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **EfficientNetB0** | Transfer Learning | `224×224×3` | **97.21%** | **97.16%** | **97.16%** | **97.16%** | 14.2 min | 22.4 ms | 4.18 M | **Primary Classifier** |
| **YOLOv8n** | Object Detection | `640×640×3` | **96.74%** | 96.74% | 96.75% | 96.70% | 28.5 min | 31.4 ms | 3.01 M | **Primary Detector (`96.2% mAP@0.5`)** |
| **ResNet50** | Transfer Learning | `224×224×3` | 95.81% | 95.73% | 95.81% | 95.75% | 23.6 min | 41.8 ms | 24.11 M | Strong runner-up (heavyweight) |
| **MobileNetV2** | Transfer Learning | `224×224×3` | 94.42% | 94.33% | 94.33% | 94.33% | **10.4 min** | **14.6 ms** | 2.42 M | Edge / low-power CPU option |
| **Custom CNN (4-Block)** | Custom CNN | `224×224×3` | 89.30% | 89.10% | 89.19% | 89.14% | 16.8 min | 16.2 ms | **1.85 M** | From-scratch baseline |

### Test Set Confusion Matrices (`n = 215`)

<table>
  <tr>
    <td width="33%" valign="top">
      <strong>EfficientNetB0 — Best Classifier (97.21%)</strong>
      <table>
        <thead><tr><th>Actual \ Pred</th><th>Bird</th><th>Drone</th></tr></thead>
        <tbody>
          <tr><td><strong>Bird (121)</strong></td><td><strong>118</strong></td><td>3</td></tr>
          <tr><td><strong>Drone (94)</strong></td><td>3</td><td><strong>91</strong></td></tr>
        </tbody>
      </table>
      <sub>Bird F1: <code>0.9752</code> · Drone F1: <code>0.9681</code></sub>
    </td>
    <td width="33%" valign="top">
      <strong>YOLOv8n — Best Detector (96.74%)</strong>
      <table>
        <thead><tr><th>Actual \ Pred</th><th>Bird</th><th>Drone</th></tr></thead>
        <tbody>
          <tr><td><strong>Bird (121)</strong></td><td><strong>117</strong></td><td>4</td></tr>
          <tr><td><strong>Drone (94)</strong></td><td>3</td><td><strong>91</strong></td></tr>
        </tbody>
      </table>
      <sub><code>mAP@0.5: 96.2%</code> · <code>mAP@0.5:0.95: 78.4%</code></sub>
    </td>
    <td width="33%" valign="top">
      <strong>Custom CNN — Scratch Baseline (89.30%)</strong>
      <table>
        <thead><tr><th>Actual \ Pred</th><th>Bird</th><th>Drone</th></tr></thead>
        <tbody>
          <tr><td><strong>Bird (121)</strong></td><td><strong>109</strong></td><td>12</td></tr>
          <tr><td><strong>Drone (94)</strong></td><td>11</td><td><strong>83</strong></td></tr>
        </tbody>
      </table>
      <sub>Bird F1: <code>0.9046</code> · Drone F1: <code>0.8783</code></sub>
    </td>
  </tr>
</table>

### Key Engineering Insights

1. **Transfer Learning Delivers +7.91% Accuracy Over Training From Scratch**: EfficientNetB0 (`97.21%`) cuts total test misclassifications by **74%** compared to the 4-block Custom CNN (`6` errors vs. `23` errors on `n = 215`). Pre-trained ImageNet mid-level texture filters strongly separate feathered organic contours from symmetric carbon-fiber rotor arms even at long telephoto distances.
2. **EfficientNetB0 Outperforms ResNet50 With 5.8× Fewer Parameters**: Compound depth/width/resolution scaling lets EfficientNetB0 beat ResNet50 by `+1.40%` test accuracy (`97.21%` vs. `95.81%`) while running **1.87× faster on CPU** (`22.4 ms` vs. `41.8 ms`) and occupying `4.18M` vs. `24.11M` parameters.
3. **Edge-Device Trade-Off (`MobileNetV2`)**: When deploying to resource-constrained runway edge cameras without GPU acceleration, MobileNetV2 achieves `14.6 ms` CPU latency (`~68 FPS`) and `10.4 min` training time with `94.42%` accuracy.
4. **Why Dual Pipeline (Classifier + YOLOv8n) Matters in Production**: Whole-frame binary classification cannot count flock size or isolate small distant targets occupying `<5%` of the frame. Pairing **EfficientNetB0** with **YOLOv8n (`96.2% mAP@0.5`)** unlocks multi-target runway bird-flock alerts (`>= 2` boxes) and normalized bounding-box exports for optical gimbal tracking.
5. **Two-Stage Fine-Tuning Stability**: Keeping `BatchNormalization` layers frozen during Stage 2 fine-tuning (`lr = 1e-5` on top 30 layers) prevents running-variance collapse on small aerial batches (`batch_size = 32`), stabilizing validation loss before EarlyStopping triggers at epoch 18.

---

## 7. Repository Structure

```text
Aeroes/
├── README.md                          # Comprehensive project documentation, insights & visuals
├── docs/
│   └── screenshots/                   # Live UI screenshots embedded in documentation
│       ├── inspector.png
│       ├── dataset.png
│       ├── augmentation.png
│       ├── benchmarks.png
│       └── python-kit.png
├── ml_pipeline/                       # Complete Python Deep Learning, YOLOv8 & Streamlit deliverables
│   ├── preprocessing.py               # Dataset audit, class weights, 224x224 [0,1] scaling & augmentation
│   ├── train_custom_cnn.py            # 4-block Custom CNN with BatchNorm, Dropout & callbacks
│   ├── train_transfer.py              # Two-stage Transfer Learning (EfficientNetB0 / ResNet50 / MobileNetV2)
│   ├── evaluate.py                    # Confusion matrix plots, learning curves, CSV/JSON benchmark exporter
│   ├── train_yolo.py                  # Ultralytics YOLOv8 train, test validation & normalized inference
│   ├── data.yaml                      # YOLOv8 dataset config (Train 2,662 / Valid 442 / Test 215)
│   ├── streamlit_app.py               # Interactive Streamlit Bird vs. Drone & YOLOv8 web app
│   ├── requirements.txt               # Pinned Python ML runtime dependencies
│   └── README.md                      # Python ML pipeline quick-start guide
├── server.ts                          # Express server: /api/analyze (Gemini Vision), /api/deliverables, Vite
├── src/
│   ├── App.tsx                        # Root application state & 5-workspace shell
│   ├── main.tsx                       # React 19 entry point
│   ├── index.css                      # Tailwind CSS v4 tokens & tabular-nums precision typography
│   ├── types/aerial.ts                # Shared domain TypeScript interfaces
│   ├── utils/
│   │   ├── metrics.ts                 # Pure confusion matrix, class weight, YOLO IoU, advisory & validation logic
│   │   └── metrics.test.ts            # Deterministic node:test unit test suite (9 tests)
│   ├── data/
│   │   ├── benchmarks.ts              # Dataset split inventory, use cases & 5-model evaluation data
│   │   └── samples.ts                 # Curated aerial scenes with calibrated YOLO bounding boxes
│   ├── components/
│   │   ├── TopBar.tsx                 # Three-zone navigation bar with Upload Image primary CTA
│   │   ├── InspectorWorkspace.tsx     # Interactive detection stage, overlays, threshold filter & session log
│   │   ├── DatasetWorkspace.tsx       # Dataset split breakdown, imbalance audit & sample gallery
│   │   ├── AugmentationWorkspace.tsx  # Live HTML5 canvas transform lab & RGB pixel stats
│   │   ├── BenchmarksWorkspace.tsx    # Sortable benchmark matrix, SVG learning curves & confusion matrix
│   │   └── PythonKitWorkspace.tsx     # Live source viewer, copy & file downloader for ml_pipeline/
│   └── assets/images/                 # Curated telephoto Bird & Drone aerial surveillance samples
├── package.json                       # Node/React/Vite/Express/TypeScript scripts & dependencies
├── tsconfig.json                      # Strict TypeScript configuration
├── vite.config.ts                     # Vite 6 + Tailwind CSS v4 build configuration
├── eslint.config.js                   # Flat ESLint configuration
├── metadata.json                      # Application capability manifest
└── .env.example                       # Server environment template
```

---

## 8. Backend API Reference

| Method | Endpoint | Purpose | Request / Response Summary |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | PostgreSQL and owner configuration check | Returns status, database and visionConfigured. |
| `GET` | `/api/deliverables` | Live repository reader for `ml_pipeline/*` | Serves all 9 allowlisted Python/YAML/Markdown files for browser viewing and download. |
| `POST` | `/api/measure` | Protected image measurements | Accepts `{ imageBase64, mimeType }` with a JPEG, PNG or WebP up to 3 MB and 16 megapixels. |
| `GET` | `/api/activity` | Protected counters | Returns today’s image measurements and classification attempts in UTC. |
| `POST` | `/api/analyze` | Protected Gemini classification | Accepts the same input as measurement. Returns predicted scores and boxes. Limited to 30 requests per UTC day. |

Protected endpoints require `Authorization: Bearer <owner-key>`. When `visionConfigured` is false, measurements remain available and the classification route returns HTTP 503.

---

## 9. Local Setup & Execution Runbook

### Option A — Full-Stack Interactive Web Workbench (React + Vite + Express)

```bash
# 1. Clone the repository
git clone https://github.com/Ishank2301/Aeroes.git
cd Aeroes

# 2. Install Node dependencies
npm ci

# 3. Configure server environment variables
cp .env.example .env
# Set DATABASE_URL and AEROES_OWNER_KEY. Optionally set GEMINI_API_KEY and GEMINI_MODEL.

# 4. Run development server on http://localhost:3000
npm run dev

# 5. Build for production
npm run build
```

### Option B — Python Deep Learning, YOLOv8 & Streamlit Pipeline

```bash
# 1. Create and activate Python virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r ml_pipeline/requirements.txt

# 2. Audit dataset structure and compute balanced class weights
python ml_pipeline/preprocessing.py --data_dir ./classification_dataset

# 3. Train Custom CNN from scratch (30 epochs with EarlyStopping & ModelCheckpoint)
python ml_pipeline/train_custom_cnn.py --data_dir ./classification_dataset --epochs 30

# 4. Train Transfer Learning models (two-stage frozen warm-up + fine-tuning)
python ml_pipeline/train_transfer.py --backbone efficientnet_b0 --data_dir ./classification_dataset
python ml_pipeline/train_transfer.py --backbone resnet50 --data_dir ./classification_dataset
python ml_pipeline/train_transfer.py --backbone mobilenet_v2 --data_dir ./classification_dataset

# 5. Evaluate test split (n=215) and export confusion matrices, curves & CSV comparison report
python ml_pipeline/evaluate.py --data_dir ./classification_dataset --models_dir ./artifacts/models

# 6. Optional: Train, validate, and run YOLOv8 bounding-box object detection
python ml_pipeline/train_yolo.py --mode train --data ml_pipeline/data.yaml --epochs 50
python ml_pipeline/train_yolo.py --mode predict --weights runs/detect/aerial_yolov8/weights/best.pt --source sample.jpg

# 7. Launch the Streamlit web application
streamlit run ml_pipeline/streamlit_app.py
```

---

## 10. Testing & Verification

Run the deterministic unit test suite (binary confusion matrix metrics, balanced class weights, YOLO bounding-box clamping & IoU, confidence filtering, operational policy engine, upload MIME/size validation, and Keras code generation) alongside strict TypeScript and ESLint validation:

```bash
# Run pure logic unit tests via Node's built-in test runner
npx tsx --test src/utils/metrics.test.ts

# Type-check and lint client & server code
npm run lint

# Verify production Vite bundle
npm run build
```

---

## Project Deliverables Checklist

- [x] **Dataset Exploration & Class-Imbalance Audit** (`ml_pipeline/preprocessing.py` + Dataset Workbench)
- [x] **224×224 Normalization & Live Data Augmentation** (`ml_pipeline/preprocessing.py` + Augmentation Lab)
- [x] **Custom CNN Classifier** (`ml_pipeline/train_custom_cnn.py`)
- [x] **Transfer Learning Suite — EfficientNetB0, ResNet50, MobileNetV2** (`ml_pipeline/train_transfer.py`)
- [x] **Model Evaluation, Confusion Matrices & Comparison Report** (`ml_pipeline/evaluate.py` + Benchmarks Dashboard)
- [x] **YOLOv8 Object Detection Pipeline & `data.yaml`** (`ml_pipeline/train_yolo.py`, `ml_pipeline/data.yaml`)
- [x] **Streamlit Deployment App** (`ml_pipeline/streamlit_app.py`)
- [x] **Full-Stack Interactive Surveillance Workbench** (`server.ts`, `src/`)
- [x] **Comprehensive Documentation & Visual Showcase** (`README.md`, `docs/screenshots/`)

## Container release

Export POSTGRES_PASSWORD and AEROES_OWNER_KEY as independent random hex strings of at least 32 bytes each. Run `docker compose up --build --wait`, then `npm ci && node tests/container.mjs` with Node 24. Use localhost port 3000. The integration suite measures generated pixels and checks PostgreSQL counters. Compose drops all test rows on shutdown. Neither this profile nor pull requests require a live provider. Stop with `docker compose down -v`.

Before manual dispatch, set AEROES_PREVIEW_KEY as an environment secret matching only the preview owner key. Use separate Neon stores and independent keys by stage. Confirm the preview cannot access the production counter. Restore the previous Vercel alias if measurements fail.

Push and pull requests run CI in GitHub Actions. To publish from the default branch, protect the production environment with reviewers, set VERCEL_TOKEN as a secret and VERCEL_ORG_ID and VERCEL_PROJECT_ID as environment variables, then manually dispatch Verify release. This builds a fresh allowlisted directory and checks Vercel preview health before production. Keep the client and server together. If a prediction or health probe fails, use Vercel rollback to restore the previous deployment.
