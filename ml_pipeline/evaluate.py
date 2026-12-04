"""Evaluate trained classification models on the test split (n=215) and compare architectures.

Generates confusion matrix heatmaps, accuracy/loss curves, sklearn classification reports,
and a consolidated JSON + CSV model comparison summary.

Usage:
    python ml_pipeline/evaluate.py --data_dir ./classification_dataset --models_dir ./artifacts/models
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocessing import CLASS_NAMES, load_classification_datasets


def plot_training_curves(history: Dict[str, List[float]], model_name: str, out_path: Path) -> None:
    """Plot side-by-side training and validation accuracy & loss curves."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    axes[0].plot(epochs, history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(epochs, history["val_accuracy"], label="Val Accuracy", linestyle="--", linewidth=2)
    axes[0].set_title(f"{model_name} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(epochs, history["val_loss"], label="Val Loss", linestyle="--", linewidth=2)
    axes[1].set_title(f"{model_name} — Binary Cross-Entropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    """Render an annotated 2x2 Bird vs. Drone confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=["Bird", "Drone"],
        yticklabels=["Bird", "Drone"],
        ylabel="Actual Class",
        xlabel="Predicted Class",
        title=f"{model_name} — Test Confusion Matrix (n={int(cm.sum())})",
    )

    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color, fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def evaluate_model(model_path: Path, test_ds: tf.data.Dataset, report_dir: Path) -> Dict[str, object]:
    """Run inference on the test set and persist classification report and confusion matrix."""
    model_name = model_path.stem.replace("_best", "")
    model = tf.keras.models.load_model(model_path)

    y_true: List[int] = []
    y_probs: List[float] = []
    for batch_images, batch_labels in test_ds:
        preds = model.predict(batch_images, verbose=0).reshape(-1)
        y_probs.extend(preds.tolist())
        y_true.extend(batch_labels.numpy().astype(int).reshape(-1).tolist())

    y_pred = [1 if prob >= 0.5 else 0 for prob in y_probs]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    plot_confusion_matrix(cm, model_name, report_dir / f"{model_name}_confusion_matrix.png")

    history_file = model_path.parent / f"{model_name}_history.json"
    training_minutes = None
    if history_file.exists():
        hist_payload = json.loads(history_file.read_text(encoding="utf-8"))
        training_minutes = hist_payload.get("training_minutes")
        if "history" in hist_payload:
            plot_training_curves(
                hist_payload["history"],
                model_name,
                report_dir / f"{model_name}_learning_curves.png",
            )

    metrics = {
        "model": model_name,
        "test_samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "training_minutes": training_minutes,
        "parameters": int(model.count_params()),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Bird", "Drone"], output_dict=True, zero_division=0
        ),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare trained aerial classification models.")
    parser.add_argument("--data_dir", type=Path, default=Path("classification_dataset"))
    parser.add_argument("--models_dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--report_dir", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args()

    args.report_dir.mkdir(parents=True, exist_ok=True)
    _, _, test_ds = load_classification_datasets(args.data_dir, batch_size=32, augment_train=False)

    checkpoints = sorted(args.models_dir.glob("*_best.keras"))
    if not checkpoints:
        raise FileNotFoundError(f"No *_best.keras model checkpoints found in {args.models_dir}")

    results = [evaluate_model(ckpt, test_ds, args.report_dir) for ckpt in checkpoints]
    results.sort(key=lambda r: float(r["f1_macro"]), reverse=True)

    (args.report_dir / "model_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_path = args.report_dir / "model_comparison.csv"
    fieldnames = ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "training_minutes", "parameters"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in fieldnames})

    best = results[0]
    print(f"Best model: {best['model']} (Accuracy={best['accuracy']:.4f}, Macro F1={best['f1_macro']:.4f})")
    print(f"Comparison report exported to {csv_path}")


if __name__ == "__main__":
    main()
