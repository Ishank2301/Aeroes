"""Streamlit web application for Bird vs. Drone Aerial Classification & YOLOv8 Detection.

Run locally:
    streamlit run ml_pipeline/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

CLASS_NAMES = ("Bird", "Drone")
DEFAULT_CLASSIFIER_PATH = Path("artifacts/models/efficientnet_b0_best.keras")
DEFAULT_YOLO_PATH = Path("runs/detect/aerial_yolov8/weights/best.pt")

st.set_page_config(
    page_title="Aerial Object Classification & Detection",
    layout="wide",
)


@st.cache_resource
def load_classifier(model_path: str):
    if tf is None:
        return None
    path = Path(model_path)
    if not path.exists():
        return None
    return tf.keras.models.load_model(path)


@st.cache_resource
def load_yolo(weights_path: str):
    if YOLO is None:
        return None
    path = Path(weights_path)
    if not path.exists():
        return None
    return YOLO(str(path))


def classify_image(model, pil_image: Image.Image) -> tuple[str, float, float]:
    """Resize RGB image to 224x224, normalize to [0, 1], and compute Bird/Drone probabilities."""
    resized = pil_image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    batch = np.expand_dims(arr, axis=0)
    drone_prob = float(model.predict(batch, verbose=0)[0][0])
    bird_prob = 1.0 - drone_prob
    label = "Drone" if drone_prob >= 0.5 else "Bird"
    confidence = drone_prob if label == "Drone" else bird_prob
    return label, confidence, drone_prob


def run_yolo_detection(yolo_model, pil_image: Image.Image, conf_threshold: float):
    """Run YOLOv8 inference and draw labeled bounding boxes onto a copy of the uploaded image."""
    results = yolo_model.predict(source=pil_image.convert("RGB"), conf=conf_threshold, verbose=False)
    annotated = pil_image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    records = []

    for res in results:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            xc, yc, w, h = [float(v) for v in box.xywhn[0].tolist()]
            label = "Drone" if cls_id == 1 else "Bird"
            color = "#D97706" if cls_id == 1 else "#0F766E"

            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1 + 6, max(4, y1 - 18)), f"{label} {score * 100:.1f}%", fill=color)
            records.append(
                {
                    "Class": label,
                    "Confidence": f"{score * 100:.1f}%",
                    "YOLO Label": f"{cls_id} {xc:.4f} {yc:.4f} {w:.4f} {h:.4f}",
                }
            )
    return annotated, records


def main() -> None:
    st.title("Aerial Object Classification & Detection")
    st.caption(
        "Upload aerial surveillance imagery to classify Bird vs. Drone targets (224x224 CNN / Transfer Learning) "
        "and optionally localize objects with YOLOv8 bounding boxes."
    )

    with st.sidebar:
        st.header("Inference Controls")
        pipeline_mode = st.radio(
            "Pipeline Mode",
            options=["Classification Only", "YOLOv8 Object Detection", "Dual Pipeline"],
            index=2,
        )
        classifier_path = st.text_input("Classifier Checkpoint (.keras)", str(DEFAULT_CLASSIFIER_PATH))
        yolo_path = st.text_input("YOLOv8 Weights (.pt)", str(DEFAULT_YOLO_PATH))
        conf_threshold = st.slider("YOLOv8 Confidence Threshold", min_value=0.20, max_value=0.95, value=0.40, step=0.05)

    uploaded = st.file_uploader("Upload an aerial RGB image (.jpg, .jpeg, .png, .webp)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Select an aerial photograph above to run Bird vs. Drone classification and YOLOv8 detection.")
        return

    pil_image = Image.open(uploaded)
    col_img, col_out = st.columns([3, 2], gap="large")

    with col_out:
        st.subheader("Prediction Results")
        if pipeline_mode in ("Classification Only", "Dual Pipeline"):
            classifier = load_classifier(classifier_path)
            if classifier is None:
                st.warning(
                    f"Classifier checkpoint not found at `{classifier_path}`. "
                    "Run `python ml_pipeline/train_transfer.py --backbone efficientnet_b0` first."
                )
            else:
                label, confidence, drone_prob = classify_image(classifier, pil_image)
                st.metric("Predicted Class", label, delta=f"{confidence * 100:.2f}% confidence")
                st.progress(drone_prob, text=f"Drone Probability: {drone_prob * 100:.1f}% | Bird: {(1 - drone_prob) * 100:.1f}%")

        annotated_image: Optional[Image.Image] = None
        if pipeline_mode in ("YOLOv8 Object Detection", "Dual Pipeline"):
            yolo_model = load_yolo(yolo_path)
            if yolo_model is None:
                st.warning(
                    f"YOLOv8 weights not found at `{yolo_path}`. "
                    "Run `python ml_pipeline/train_yolo.py --mode train` first."
                )
            else:
                annotated_image, detections = run_yolo_detection(yolo_model, pil_image, conf_threshold)
                st.subheader(f"YOLOv8 Detections ({len(detections)})")
                if detections:
                    st.dataframe(detections, use_container_width=True, hide_index=True)
                else:
                    st.info("No bounding boxes exceeded the active confidence threshold.")

    with col_img:
        st.subheader("Aerial Frame")
        st.image(annotated_image or pil_image, use_container_width=True)


if __name__ == "__main__":
    main()
