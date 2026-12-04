"""Train a 4-block Custom CNN from scratch for Bird vs. Drone aerial classification.

Usage:
    python ml_pipeline/train_custom_cnn.py --data_dir ./classification_dataset --epochs 30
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


def build_custom_cnn(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dropout_rate: float = 0.4) -> tf.keras.Model:
    """Construct a modular 4-stage convolutional network with BatchNorm, MaxPooling, and Dropout."""
    inputs = tf.keras.Input(shape=input_shape, name="aerial_rgb_input")

    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.Conv2D(256, (3, 3), padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="drone_probability")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="aerial_custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def train(data_dir: Path, output_dir: Path, epochs: int, batch_size: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = inspect_dataset_structure(data_dir)
    class_weights = compute_balanced_class_weights(
        bird_count=stats["train"]["bird"],
        drone_count=stats["train"]["drone"],
    )

    train_ds, val_ds, _ = load_classification_datasets(data_dir, batch_size=batch_size, augment_train=True)
    model = build_custom_cnn()

    checkpoint_path = output_dir / "custom_cnn_best.keras"
    callbacks = [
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
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    started = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    elapsed_minutes = (time.perf_counter() - started) / 60.0

    metadata = {
        "model": "custom_cnn",
        "training_minutes": round(elapsed_minutes, 2),
        "epochs_completed": len(history.history["loss"]),
        "checkpoint": str(checkpoint_path),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    (output_dir / "custom_cnn_history.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved best Custom CNN checkpoint to {checkpoint_path} ({elapsed_minutes:.2f} min).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Custom CNN for aerial Bird vs. Drone classification.")
    parser.add_argument("--data_dir", type=Path, default=Path("classification_dataset"))
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    train(args.data_dir, args.output_dir, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
