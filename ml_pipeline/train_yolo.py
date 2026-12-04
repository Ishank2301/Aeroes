"""Train, validate, and run inference with Ultralytics YOLOv8 for Bird & Drone detection.

Dataset format:
    <class_id> <x_center> <y_center> <width> <height>
    where 0 = bird, 1 = drone (3,319 images: 2,662 train / 442 valid / 215 test).

Usage:
    python ml_pipeline/train_yolo.py --mode train --data ml_pipeline/data.yaml --epochs 50
    python ml_pipeline/train_yolo.py --mode predict --weights runs/detect/aerial_yolov8/weights/best.pt --source sample.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def train_yolov8(
    data_yaml: Path,
    base_weights: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    project_dir: str = "runs/detect",
    run_name: str = "aerial_yolov8",
) -> Path:
    """Fine-tune YOLOv8 on the aerial Bird & Drone object detection dataset."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLOv8 configuration file not found: {data_yaml}")

    model = YOLO(base_weights)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=10,
        project=project_dir,
        name=run_name,
        exist_ok=True,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.35,
        degrees=10.0,
        fliplr=0.5,
        mosaic=0.8,
    )

    best_weights = Path(project_dir) / run_name / "weights" / "best.pt"
    print(f"YOLOv8 training complete. Best weights saved at: {best_weights}")
    return best_weights


def validate_yolov8(weights: Path, data_yaml: Path, imgsz: int = 640) -> dict:
    """Validate trained YOLOv8 weights and return mAP@0.5, mAP@0.5:0.95, precision, and recall."""
    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, split="test")
    summary = {
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_inference(weights: Path, source: Path, conf: float = 0.35, save_dir: str = "runs/predict") -> list:
    """Run YOLOv8 inference on an image or directory and return normalized detections."""
    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        conf=conf,
        save=True,
        project=save_dir,
        name="aerial_inference",
        exist_ok=True,
    )

    detections = []
    for res in results:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            xc, yc, w, h = [round(float(v), 6) for v in box.xywhn[0].tolist()]
            detections.append(
                {
                    "class_id": cls_id,
                    "label": res.names[cls_id],
                    "confidence": round(score, 4),
                    "yolo_line": f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}",
                }
            )
    print(json.dumps(detections, indent=2))
    return detections


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8 aerial Bird & Drone detection pipeline.")
    parser.add_argument("--mode", choices=("train", "val", "predict"), default="train")
    parser.add_argument("--data", type=Path, default=Path("ml_pipeline/data.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("yolov8n.pt"))
    parser.add_argument("--source", type=Path, default=Path("object_detection_Dataset/test/images"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    if args.mode == "train":
        best_pt = train_yolov8(args.data, str(args.weights), epochs=args.epochs, imgsz=args.imgsz)
        validate_yolov8(best_pt, args.data, imgsz=args.imgsz)
    elif args.mode == "val":
        validate_yolov8(args.weights, args.data, imgsz=args.imgsz)
    else:
        run_inference(args.weights, args.source, conf=args.conf)


if __name__ == "__main__":
    main()
