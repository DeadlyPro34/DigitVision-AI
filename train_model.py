"""CNN training script for DigitVision AI."""

import json
import logging
import os
import random
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    BATCH_SIZE,
    EPOCHS,
    INPUT_SHAPE,
    MODEL_PATH,
    NUM_CLASSES,
    RANDOM_SEED,
    TRAIN_CSV_PATH,
    TRAINING_HISTORY_PATH,
    VALIDATION_SPLIT,
    ensure_directories,
)
from prepare_dataset import prepare_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)


def load_training_data():
    """Load and preprocess training/validation data from CSV without leakage."""
    if not TRAIN_CSV_PATH.exists():
        logger.info("Training CSV not found. Running prepare_dataset...")
        prepare_dataset()

    df = pd.read_csv(TRAIN_CSV_PATH)
    y = df["label"].values.astype(np.int32)
    x = df.iloc[:, 1:].values.astype(np.float32) / 255.0
    x = x.reshape(-1, *INPUT_SHAPE)

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=VALIDATION_SPLIT,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    return x_train, x_val, y_train, y_val


def build_cnn_model():
    """Build the DigitVision AI Convolutional Neural Network."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(0.08, fill_mode="constant", fill_value=0.0),
        ],
        name="data_augmentation",
    )

    model = models.Sequential(
        [
            layers.Input(shape=INPUT_SHAPE),
            data_augmentation,
            layers.Conv2D(32, (3, 3), activation="relu", name="conv2d_1"),
            layers.BatchNormalization(name="batch_norm_1"),
            layers.MaxPooling2D((2, 2), name="max_pool_1"),
            layers.Conv2D(64, (3, 3), activation="relu", name="conv2d_2"),
            layers.BatchNormalization(name="batch_norm_2"),
            layers.MaxPooling2D((2, 2), name="max_pool_2"),
            layers.Conv2D(128, (3, 3), activation="relu", name="conv2d_3"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense_1"),
            layers.Dropout(0.3, name="dropout_1"),
            layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
        ],
        name="DigitVision_CNN",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train() -> None:
    """Train the CNN model and save weights and training history."""
    ensure_directories()
    set_seeds(RANDOM_SEED)

    import tensorflow as tf

    logger.info("Loading training and validation data...")
    x_train, x_val, y_train, y_val = load_training_data()
    logger.info(
        "Train shape: %s | Validation shape: %s",
        x_train.shape,
        x_val.shape,
    )

    model = build_cnn_model()
    model.summary(print_fn=logger.info)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    logger.info("Starting model training...")
    start_time = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )
    training_duration = time.perf_counter() - start_time

    # Ensure best model is saved
    if not MODEL_PATH.exists():
        model.save(MODEL_PATH)

    history_payload = {
        "epochs_completed": len(history.history["loss"]),
        "max_epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "training_duration_seconds": round(training_duration, 2),
        "total_parameters": int(model.count_params()),
        "accuracy": [float(v) for v in history.history["accuracy"]],
        "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
        "loss": [float(v) for v in history.history["loss"]],
        "val_loss": [float(v) for v in history.history["val_loss"]],
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
    }

    TRAINING_HISTORY_PATH.write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    logger.info(
        "Training completed in %.2fs (%d epochs). Best val_accuracy: %.4f",
        training_duration,
        history_payload["epochs_completed"],
        history_payload["best_val_accuracy"],
    )


if __name__ == "__main__":
    train()
