"""Dataset inspection, preprocessing (224x224, [0, 1] normalization), and augmentation pipeline.

Usage:
    python ml_pipeline/preprocessing.py --data_dir ./classification_dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf

IMAGE_SIZE: Tuple[int, int] = (224, 224)
CLASS_NAMES = ("bird", "drone")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def inspect_dataset_structure(data_dir: Path) -> Dict[str, Dict[str, int]]:
    """Count RGB image files across train, valid, and test splits and check class balance."""
    summary: Dict[str, Dict[str, int]] = {}
    for split in ("train", "valid", "test"):
        split_dir = data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Expected split directory missing: {split_dir}")

        counts: Dict[str, int] = {}
        for cls_name in CLASS_NAMES:
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"Expected class directory missing: {cls_dir}")
            counts[cls_name] = sum(
                1
                for path in cls_dir.iterdir()
                if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
            )
        counts["total"] = sum(counts.values())
        summary[split] = counts
    return summary


def compute_balanced_class_weights(bird_count: int, drone_count: int) -> Dict[int, float]:
    """Compute sklearn-style balanced class weights for binary training."""
    total = bird_count + drone_count
    if bird_count <= 0 or drone_count <= 0:
        raise ValueError("Both classes must contain at least one training sample.")
    return {
        0: round(total / (2.0 * bird_count), 4),
        1: round(total / (2.0 * drone_count), 4),
    }


def build_augmentation_pipeline(
    rotation_factor: float = 0.08,
    zoom_factor: float = 0.15,
    brightness_factor: float = 0.15,
    crop_fraction: float = 0.90,
) -> tf.keras.Sequential:
    """Create a Keras augmentation block applying rotation, flip, zoom, brightness, and crop."""
    crop_dim = max(160, int(IMAGE_SIZE[0] * crop_fraction))
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(factor=rotation_factor),
            tf.keras.layers.RandomZoom(height_factor=(-zoom_factor, 0.05)),
            tf.keras.layers.RandomBrightness(factor=brightness_factor, value_range=(0.0, 1.0)),
            tf.keras.layers.RandomCrop(height=crop_dim, width=crop_dim),
            tf.keras.layers.Resizing(IMAGE_SIZE[0], IMAGE_SIZE[1]),
        ],
        name="aerial_data_augmentation",
    )


def load_classification_datasets(
    data_dir: Path,
    batch_size: int = 32,
    seed: int = 42,
    augment_train: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Load, resize to 224x224, normalize pixels to [0, 1], and prefetch train/valid/test splits."""
    autotune = tf.data.AUTOTUNE
    normalize = tf.keras.layers.Rescaling(1.0 / 255.0)
    augmenter = build_augmentation_pipeline()

    def _load(split: str, shuffle: bool) -> tf.data.Dataset:
        ds = tf.keras.utils.image_dataset_from_directory(
            data_dir / split,
            labels="inferred",
            label_mode="binary",
            class_names=list(CLASS_NAMES),
            color_mode="rgb",
            batch_size=batch_size,
            image_size=IMAGE_SIZE,
            shuffle=shuffle,
            seed=seed if shuffle else None,
        )
        ds = ds.map(lambda x, y: (normalize(x), y), num_parallel_calls=autotune)
        if split == "train" and augment_train:
            ds = ds.map(lambda x, y: (augmenter(x, training=True), y), num_parallel_calls=autotune)
        return ds.prefetch(autotune)

    return _load("train", True), _load("valid", False), _load("test", False)


def preprocess_single_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into a normalized (1, 224, 224, 3) float32 tensor in [0, 1]."""
    tensor = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    tensor = tf.image.resize(tensor, IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    tensor = tf.cast(tensor, tf.float32) / 255.0
    return np.expand_dims(tensor.numpy(), axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect aerial classification dataset splits.")
    parser.add_argument("--data_dir", type=Path, default=Path("classification_dataset"))
    args = parser.parse_args()

    stats = inspect_dataset_structure(args.data_dir)
    weights = compute_balanced_class_weights(
        bird_count=stats["train"]["bird"],
        drone_count=stats["train"]["drone"],
    )
    report = {
        "dataset_dir": str(args.data_dir),
        "splits": stats,
        "recommended_class_weights": weights,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
