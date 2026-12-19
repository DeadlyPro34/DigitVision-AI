"""Train a dedicated CNN for mathematical operator recognition (+, -, ×, ÷)."""

import json
import logging
import random
import time

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from config import INPUT_SHAPE, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories
from utils.preprocessing import preprocess_digit

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

OPERATOR_MODEL_PATH = MODELS_DIR / "operator_model.keras"
OPERATOR_METRICS_PATH = REPORTS_DIR / "operator_metrics.json"
OPERATORS = ["+", "-", "×", "÷", "="]


def _render_operator(op_idx: int, rng: random.Random) -> np.ndarray:
    canvas = np.zeros((64, 64), dtype=np.uint8)
    thickness = rng.randint(2, 5)
    cx, cy = 32 + rng.randint(-3, 3), 32 + rng.randint(-3, 3)
    arm = rng.randint(12, 18)

    if op_idx == 0:  # +
        cv2.line(canvas, (cx - arm, cy), (cx + arm, cy), 255, thickness)
        cv2.line(canvas, (cx, cy - arm), (cx, cy + arm), 255, thickness)
    elif op_idx == 1:  # -
        cv2.line(canvas, (cx - arm, cy), (cx + arm, cy), 255, thickness)
    elif op_idx == 2:  # ×
        d = int(arm * 0.75)
        cv2.line(canvas, (cx - d, cy - d), (cx + d, cy + d), 255, thickness)
        cv2.line(canvas, (cx - d, cy + d), (cx + d, cy - d), 255, thickness)
    elif op_idx == 3:  # ÷
        cv2.line(canvas, (cx - arm, cy), (cx + arm, cy), 255, thickness)
        r = max(2, thickness)
        cv2.circle(canvas, (cx, cy - rng.randint(8, 12)), r, 255, -1)
        cv2.circle(canvas, (cx, cy + rng.randint(8, 12)), r, 255, -1)
    elif op_idx == 4:  # =
        gap = rng.randint(5, 9)
        cv2.line(canvas, (cx - arm, cy - gap), (cx + arm, cy - gap), 255, thickness)
        cv2.line(canvas, (cx - arm, cy + gap), (cx + arm, cy + gap), 255, thickness)

    angle = rng.uniform(-12, 12)
    M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
    canvas = cv2.warpAffine(canvas, M, (64, 64))
    prep = preprocess_digit(canvas)
    return prep.model_input[0] if (not prep.is_blank and prep.model_input is not None) else np.zeros(INPUT_SHAPE, dtype=np.float32)


def train_operator_model() -> None:
    ensure_directories()
    rng = random.Random(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.random.set_seed(RANDOM_SEED)

    x_list, y_list = [], []
    for op_idx in range(len(OPERATORS)):
        for _ in range(2000):
            x_list.append(_render_operator(op_idx, rng))
            y_list.append(op_idx)

    x = np.array(x_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    x_tr, x_test, y_tr, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    model = models.Sequential(
        [
            layers.Input(shape=INPUT_SHAPE),
            layers.Conv2D(16, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.25),
            layers.Dense(len(OPERATORS), activation="softmax"),
        ],
        name="DigitVision_Operator_CNN",
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    start = time.perf_counter()
    model.fit(x_tr, y_tr, batch_size=64, epochs=8, validation_split=0.1, verbose=1)
    duration = time.perf_counter() - start
    model.save(OPERATOR_MODEL_PATH)

    preds = np.argmax(model.predict(x_test, batch_size=128, verbose=0), axis=1)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="weighted"))
    cls_rep = classification_report(y_test, preds, target_names=OPERATORS, output_dict=True)

    metrics = {
        "operators": OPERATORS,
        "test_accuracy": acc,
        "f1_score_weighted": f1,
        "training_duration_seconds": round(duration, 2),
        "test_samples": int(len(y_test)),
        "classification_report": cls_rep,
    }
    OPERATOR_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Operator CNN trained in %.2fs | Test Acc: %.4f | F1: %.4f", duration, acc, f1)


if __name__ == "__main__":
    train_operator_model()
