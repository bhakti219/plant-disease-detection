"""
train.py — Plant Disease Detection
Trains a MobileNetV2-based classifier using transfer learning.

Usage:
    python train.py
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# CONFIGURATION  (edit these as needed)
# ─────────────────────────────────────────────
CONFIG = {
    "data_dir":        "dataset",          # root folder with train/ val/ subfolders
    "model_save_path": "models/plant_disease_model.h5",
    "class_names_path":"models/class_names.json",
    "img_size":        (224, 224),
    "batch_size":      32,
    "epochs":          20,
    "learning_rate":   1e-4,
    "fine_tune_at":    100,               # unfreeze layers from this index onward
    "seed":            42,
}

# ─────────────────────────────────────────────
# HELPER — plot training curves
# ─────────────────────────────────────────────
def plot_history(history, save_path="models/training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(history.history[metric],          label=f"Train {metric}")
        ax.plot(history.history[f"val_{metric}"], label=f"Val   {metric}")
        ax.set_title(metric.capitalize())
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[✓] Training curves saved → {save_path}")


# ─────────────────────────────────────────────
# STEP 1 — DATA GENERATORS
# ─────────────────────────────────────────────
def build_generators(cfg):
    """Return (train_gen, val_gen, class_names)."""

    # Augmentation only for training
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(cfg["data_dir"], "train"),
        target_size=cfg["img_size"],
        batch_size=cfg["batch_size"],
        class_mode="categorical",
        seed=cfg["seed"],
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(cfg["data_dir"], "val"),
        target_size=cfg["img_size"],
        batch_size=cfg["batch_size"],
        class_mode="categorical",
        seed=cfg["seed"],
    )

    class_names = list(train_gen.class_indices.keys())
    return train_gen, val_gen, class_names


# ─────────────────────────────────────────────
# STEP 2 — MODEL ARCHITECTURE
# ─────────────────────────────────────────────
def build_model(num_classes, cfg):
    """
    MobileNetV2 backbone  +  custom classification head.
    Phase 1: train only the head  (backbone frozen).
    Phase 2: fine-tune upper layers of backbone.
    """
    base = MobileNetV2(
        input_shape=(*cfg["img_size"], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False          # freeze backbone for Phase 1

    # Classification head
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    return model, base


# ─────────────────────────────────────────────
# STEP 3 — CALLBACKS
# ─────────────────────────────────────────────
def get_callbacks(cfg):
    os.makedirs("models", exist_ok=True)
    return [
        ModelCheckpoint(
            cfg["model_save_path"],
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        CSVLogger("models/training_log.csv"),
    ]


# ─────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────
def main():
    tf.random.set_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    # --- Data ---
    print("\n[1/4] Loading dataset …")
    train_gen, val_gen, class_names = build_generators(CONFIG)
    num_classes = len(class_names)
    print(f"      Classes ({num_classes}): {class_names}")

    # Save class names for inference
    os.makedirs("models", exist_ok=True)
    with open(CONFIG["class_names_path"], "w") as f:
        json.dump(class_names, f)
    print(f"[✓] Class names saved → {CONFIG['class_names_path']}")

    # --- Build ---
    print("\n[2/4] Building model …")
    model, base = build_model(num_classes, CONFIG)

    # ── Phase 1: train head only ──
    print("\n[3/4] Phase 1 — training classification head …")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history_phase1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CONFIG["epochs"] // 2,
        callbacks=get_callbacks(CONFIG),
    )

    # ── Phase 2: fine-tune upper backbone layers ──
    print("\n[4/4] Phase 2 — fine-tuning backbone …")
    base.trainable = True
    for layer in base.layers[: CONFIG["fine_tune_at"]]:
        layer.trainable = False          # keep lower layers frozen

    # Recompile with lower LR
    model.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG["learning_rate"] / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_phase2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CONFIG["epochs"],
        callbacks=get_callbacks(CONFIG),
    )

    # --- Save & plot ---
    model.save(CONFIG["model_save_path"])
    print(f"\n[✓] Model saved → {CONFIG['model_save_path']}")

    # Merge histories for a single plot
    combined = {}
    for key in history_phase1.history:
        combined[key] = history_phase1.history[key] + history_phase2.history[key]

    class FakeHistory:
        def __init__(self, d): self.history = d

    plot_history(FakeHistory(combined))
    print("\n✅  Training complete!")


if __name__ == "__main__":
    main()
