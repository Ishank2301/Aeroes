"""Transfer Learning trainer supporting EfficientNetB0, ResNet50, and MobileNetV2.

Implements two-stage training:
1. Frozen ImageNet backbone warm-up for classification head convergence.
2. Fine-tuning top backbone blocks at a reduced learning rate with EarlyStopping & ModelCheckpoint.

Usage:
    python ml_pipeline/train_transfer.py --backbone efficientnet_b0 --data_dir ./classification_dataset
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import tensorflow as tf

from preprocessing import (
    IMAGE_SIZE,
    compute_balanced_class_weights,
    inspect_dataset_structure,
    load_classification_datasets,
)

SUPPORTED_BACKBONES = ("efficientnet_b0", "resnet50", "mobilenet_v2")


def _load_backbone(backbone_name: str, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)):
    """Instantiate an ImageNet-pretrained backbone and its matching preprocessing layer."""
    if backbone_name == "efficientnet_b0":
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    elif backbone_name == "resnet50":
        base = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        preprocess = tf.keras.applications.resnet50.preprocess_input
    elif backbone_name == "mobilenet_v2":
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    else:
        raise ValueError(f"Unsupported backbone '{backbone_name}'. Choose from {SUPPORTED_BACKBONES}.")
    return base, preprocess


def build_transfer_model(backbone_name: str, dropout_rate: float = 0.35):
    """Build transfer-learning classifier accepting [0, 1] normalized RGB inputs."""
    base_model, preprocess_fn = _load_backbone(backbone_name)
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="aerial_rgb_01")
    # Convert [0, 1] dataset tensors to backbone expected scale [0, 255] before preprocess_input
    x = tf.keras.layers.Lambda(lambda t: preprocess_fn(t * 255.0), name="backbone_preprocess")(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout_rate * 0.7)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="drone_probability")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"aerial_{backbone_name}")
    return model, base_model


def _compile(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def train_transfer(
    backbone: str,
    data_dir: Path,
    output_dir: Path,
    warmup_epochs: int = 8,
    finetune_epochs: int = 17,
    unfreeze_layers: int = 30,
    batch_size: int = 32,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = inspect_dataset_structure(data_dir)
    class_weights = compute_balanced_class_weights(
        bird_count=stats["train"]["bird"],
        drone_count=stats["train"]["drone"],
    )

    train_ds, val_ds, _ = load_classification_datasets(data_dir, batch_size=batch_size, augment_train=True)
    model, base_model = build_transfer_model(backbone)
    checkpoint_path = output_dir / f"{backbone}_best.keras"

    started = time.perf_counter()

    # Stage 1: Frozen feature extraction warm-up
    _compile(model, learning_rate=1e-3)
    stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ],
    )

    # Stage 2: Fine-tune top backbone layers while keeping BatchNorm layers frozen
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    _compile(model, learning_rate=1e-5)
    stage2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs + finetune_epochs,
        initial_epoch=len(stage1.history["loss"]),
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
            ),
        ],
    )

    elapsed_minutes = (time.perf_counter() - started) / 60.0
    merged_history = {
        key: [float(v) for v in stage1.history.get(key, [])]
        + [float(v) for v in stage2.history.get(key, [])]
        for key in stage2.history
    }

    report = {
        "model": backbone,
        "training_minutes": round(elapsed_minutes, 2),
        "epochs_completed": len(merged_history["loss"]),
        "checkpoint": str(checkpoint_path),
        "history": merged_history,
    }
    (output_dir / f"{backbone}_history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved best {backbone} model to {checkpoint_path} ({elapsed_minutes:.2f} min).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Transfer Learning model for Bird vs. Drone classification.")
    parser.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="efficientnet_b0")
    parser.add_argument("--data_dir", type=Path, default=Path("classification_dataset"))
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--warmup_epochs", type=int, default=8)
    parser.add_argument("--finetune_epochs", type=int, default=17)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    train_transfer(
        backbone=args.backbone,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
