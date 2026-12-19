"""Train ANN baseline on MNIST and benchmark CNN vs ANN under identical conditions."""

import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from config import (
    BATCH_SIZE,
    EPOCHS,
    EVALUATION_METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    VALIDATION_SPLIT,
    ensure_directories,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

ANN_MODEL_PATH = MODELS_DIR / "ann_model.keras"
ANN_METRICS_PATH = REPORTS_DIR / "ann_evaluation_metrics.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.json"


def train_and_benchmark_ann() -> None:
    ensure_directories()
    np.random.seed(RANDOM_SEED)
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.random.set_seed(RANDOM_SEED)

    logger.info("Loading MNIST train/test CSVs...")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    y = train_df["label"].values.astype(np.int32)
    x_flat = train_df.iloc[:, 1:].values.astype(np.float32) / 255.0

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_flat, y, test_size=VALIDATION_SPLIT, random_state=RANDOM_SEED, stratify=y
    )

    test_df = pd.read_csv(TEST_CSV_PATH)
    y_test = test_df["label"].values.astype(np.int32)
    x_test_flat = test_df.iloc[:, 1:].values.astype(np.float32) / 255.0
    x_test_img = x_test_flat.reshape(-1, 28, 28, 1)

    ann = models.Sequential(
        [
            layers.Input(shape=(784,)),
            layers.Dense(256, activation="relu", name="dense_1"),
            layers.Dropout(0.3, name="dropout_1"),
            layers.Dense(128, activation="relu", name="dense_2"),
            layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
        ],
        name="DigitVision_ANN",
    )
    ann.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
    ]

    logger.info("Training ANN baseline...")
    start = time.perf_counter()
    history = ann.fit(
        x_tr,
        y_tr,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )
    train_duration = time.perf_counter() - start
    ann.save(ANN_MODEL_PATH)

    test_loss, test_acc = ann.evaluate(x_test_flat, y_test, verbose=0)
    y_probs = ann.predict(x_test_flat, batch_size=128, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    precision = float(precision_score(y_test, y_pred, average="weighted"))
    recall = float(recall_score(y_test, y_pred, average="weighted"))
    f1 = float(f1_score(y_test, y_pred, average="weighted"))
    cm = confusion_matrix(y_test, y_pred)

    # Benchmark single-sample inference latency (average over 50 samples)
    ann_latencies = []
    for i in range(50):
        t0 = time.perf_counter()
        ann.predict(x_test_flat[i : i + 1], verbose=0)
        ann_latencies.append((time.perf_counter() - t0) * 1000.0)

    cnn_model = tf.keras.models.load_model(MODEL_PATH)
    cnn_latencies = []
    for i in range(50):
        t0 = time.perf_counter()
        cnn_model.predict(x_test_img[i : i + 1], verbose=0)
        cnn_latencies.append((time.perf_counter() - t0) * 1000.0)

    ann_metrics = {
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_score_weighted": f1,
        "total_parameters": int(ann.count_params()),
        "model_size_kb": round(ANN_MODEL_PATH.stat().st_size / 1024.0, 2),
        "epochs_completed": len(history.history["loss"]),
        "training_duration_seconds": round(train_duration, 2),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "avg_inference_ms": round(float(np.mean(ann_latencies)), 2),
        "confusion_matrix": cm.tolist(),
        "accuracy_curve": [float(v) for v in history.history["accuracy"]],
        "val_accuracy_curve": [float(v) for v in history.history["val_accuracy"]],
        "loss_curve": [float(v) for v in history.history["loss"]],
        "val_loss_curve": [float(v) for v in history.history["val_loss"]],
    }
    ANN_METRICS_PATH.write_text(json.dumps(ann_metrics, indent=2), encoding="utf-8")

    cnn_eval = json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
    comparison = {
        "cnn": {
            "test_accuracy": cnn_eval["test_accuracy"],
            "test_loss": cnn_eval["test_loss"],
            "precision": cnn_eval["precision_weighted"],
            "recall": cnn_eval["recall_weighted"],
            "f1_score": cnn_eval["f1_score_weighted"],
            "total_parameters": cnn_eval["total_parameters"],
            "model_size_kb": round(MODEL_PATH.stat().st_size / 1024.0, 2),
            "training_duration_seconds": cnn_eval["training_duration_seconds"],
            "avg_inference_ms": round(float(np.mean(cnn_latencies)), 2),
        },
        "ann": {
            "test_accuracy": ann_metrics["test_accuracy"],
            "test_loss": ann_metrics["test_loss"],
            "precision": ann_metrics["precision_weighted"],
            "recall": ann_metrics["recall_weighted"],
            "f1_score": ann_metrics["f1_score_weighted"],
            "total_parameters": ann_metrics["total_parameters"],
            "model_size_kb": ann_metrics["model_size_kb"],
            "training_duration_seconds": ann_metrics["training_duration_seconds"],
            "avg_inference_ms": ann_metrics["avg_inference_ms"],
        },
    }
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    logger.info(
        "ANN Test Acc: %.4f | CNN Test Acc: %.4f | Saved comparison to %s",
        test_acc,
        cnn_eval["test_accuracy"],
        COMPARISON_PATH,
    )


if __name__ == "__main__":
    train_and_benchmark_ann()
