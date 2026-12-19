"""Train a lightweight binary Digit vs. Non-Digit validator (models/digit_validator.keras)."""

import json
import logging
import random
import string
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from config import (
    INPUT_SHAPE,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    ensure_directories,
)
from utils.preprocessing import preprocess_digit

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

VALIDATOR_MODEL_PATH = MODELS_DIR / "digit_validator.keras"
VALIDATOR_METRICS_PATH = REPORTS_DIR / "validator_metrics.json"


def _generate_non_digit_samples(count: int, seed: int) -> np.ndarray:
    """Generate diverse 28x28x1 negative samples: letters, symbols, scribbles, shapes."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    chars = list(string.ascii_uppercase + string.ascii_lowercase + "@#$%&*+=?!<>")
    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    ]

    samples = []
    for i in range(count):
        canvas = np.zeros((64, 64), dtype=np.uint8)
        mode = i % 3
        if mode in (0, 1):
            # Rendered letter or symbol
            ch = rng.choice(chars)
            font = rng.choice(fonts)
            scale = rng.uniform(1.1, 1.8)
            thickness = rng.randint(2, 4)
            cv2.putText(canvas, ch, (14, 48), font, scale, 255, thickness, cv2.LINE_AA)
            angle = rng.uniform(-22, 22)
            M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
            canvas = cv2.warpAffine(canvas, M, (64, 64))
        else:
            # Random scribble / geometric lines
            pts = np_rng.integers(10, 54, size=(rng.randint(3, 6), 2))
            for j in range(len(pts) - 1):
                cv2.line(
                    canvas,
                    tuple(pts[j]),
                    tuple(pts[j + 1]),
                    255,
                    rng.randint(2, 4),
                )

        prep = preprocess_digit(canvas)
        if not prep.is_blank and prep.model_input is not None:
            samples.append(prep.model_input[0])
        else:
            # Fallback simple cross
            cv2.line(canvas, (15, 15), (49, 49), 255, 3)
            cv2.line(canvas, (49, 15), (15, 49), 255, 3)
            prep2 = preprocess_digit(canvas)
            samples.append(prep2.model_input[0])

    return np.array(samples, dtype=np.float32)


def train_validator() -> None:
    ensure_directories()
    np.random.seed(RANDOM_SEED)
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.random.set_seed(RANDOM_SEED)

    logger.info("Loading MNIST digits for positive class...")
    train_df = pd.read_csv(TRAIN_CSV_PATH, nrows=12000)
    x_pos = (train_df.iloc[:, 1:].values.astype(np.float32) / 255.0).reshape(-1, *INPUT_SHAPE)
    y_pos = np.ones(len(x_pos), dtype=np.float32)

    logger.info("Generating non-digit negative samples (letters, symbols, scribbles)...")
    x_neg = _generate_non_digit_samples(12000, seed=RANDOM_SEED)
    y_neg = np.zeros(len(x_neg), dtype=np.float32)

    x_all = np.concatenate([x_pos, x_neg], axis=0)
    y_all = np.concatenate([y_pos, y_neg], axis=0)

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_all, y_all, test_size=0.15, random_state=RANDOM_SEED, stratify=y_all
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
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="DigitVision_Validator",
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    start = time.perf_counter()
    model.fit(
        x_tr,
        y_tr,
        batch_size=64,
        epochs=6,
        validation_data=(x_val, y_val),
        verbose=1,
    )
    duration = time.perf_counter() - start
    model.save(VALIDATOR_MODEL_PATH)

    # Evaluate on held-out MNIST test digits + held-out non-digits (different seed)
    test_df = pd.read_csv(TEST_CSV_PATH, nrows=2000)
    x_test_pos = (test_df.iloc[:, 1:].values.astype(np.float32) / 255.0).reshape(-1, *INPUT_SHAPE)
    y_test_pos = np.ones(len(x_test_pos), dtype=np.int32)

    x_test_neg = _generate_non_digit_samples(2000, seed=RANDOM_SEED + 999)
    y_test_neg = np.zeros(len(x_test_neg), dtype=np.int32)

    x_test = np.concatenate([x_test_pos, x_test_neg], axis=0)
    y_test = np.concatenate([y_test_pos, y_test_neg], axis=0)

    probs = model.predict(x_test, batch_size=128, verbose=0).ravel()
    preds = (probs >= 0.5).astype(np.int32)

    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))
    cls_rep = classification_report(
        y_test, preds, target_names=["Non-Digit", "Digit"], output_dict=True
    )

    metrics = {
        "test_accuracy": acc,
        "f1_score": f1,
        "training_duration_seconds": round(duration, 2),
        "held_out_digit_samples": int(len(x_test_pos)),
        "held_out_non_digit_samples": int(len(x_test_neg)),
        "classification_report": cls_rep,
    }
    VALIDATOR_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Validator trained in %.2fs | Held-out Accuracy: %.4f | F1: %.4f", duration, acc, f1)


if __name__ == "__main__":
    train_validator()
