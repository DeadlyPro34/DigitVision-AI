"""Dataset preparation and validation script for DigitVision AI."""

import json
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from config import (
    DATASET_META_PATH,
    NUM_CLASSES,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    ensure_directories,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PIXEL_COLUMNS = [f"pixel_{i}" for i in range(784)]
ALL_COLUMNS = ["label"] + PIXEL_COLUMNS


def validate_dataframe(df: pd.DataFrame, expected_rows: int, name: str) -> None:
    """Validate MNIST dataframe dimensions, labels, and pixel values."""
    if df.shape != (expected_rows, 785):
        raise ValueError(
            f"{name} has invalid shape {df.shape}, expected ({expected_rows}, 785)."
        )
    if list(df.columns) != ALL_COLUMNS:
        raise ValueError(f"{name} has unexpected column names.")
    if df.isnull().any().any():
        raise ValueError(f"{name} contains missing (NaN) values.")

    labels = df["label"]
    if not labels.between(0, NUM_CLASSES - 1).all():
        raise ValueError(f"{name} contains labels outside range 0-{NUM_CLASSES - 1}.")

    pixels = df.iloc[:, 1:]
    if (pixels.values < 0).any() or (pixels.values > 255).any():
        raise ValueError(f"{name} contains pixel values outside range 0-255.")


def export_to_csv(images: np.ndarray, labels: np.ndarray, path: Path) -> pd.DataFrame:
    """Flatten 28x28 images and export to CSV with label + 784 pixel columns."""
    num_samples = images.shape[0]
    flattened = images.reshape(num_samples, 784).astype(np.uint8)
    df = pd.DataFrame(flattened, columns=PIXEL_COLUMNS)
    df.insert(0, "label", labels.astype(np.uint8))
    df.to_csv(path, index=False)
    logger.info("Saved %s (%d rows, %.2f MB)", path.name, len(df), path.stat().st_size / (1024 * 1024))
    return df


def save_metadata(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Save dataset metadata JSON for fast UI loading."""
    train_dist = train_df["label"].value_counts().sort_index().to_dict()
    test_dist = test_df["label"].value_counts().sort_index().to_dict()

    metadata = {
        "dataset_name": "MNIST Handwritten Digits",
        "source": "Modified National Institute of Standards and Technology (via TensorFlow/Keras)",
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "total_samples": int(len(train_df) + len(test_df)),
        "image_shape": [28, 28, 1],
        "num_classes": NUM_CLASSES,
        "train_class_distribution": {str(k): int(v) for k, v in train_dist.items()},
        "test_class_distribution": {str(k): int(v) for k, v in test_dist.items()},
    }
    DATASET_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved dataset metadata to %s", DATASET_META_PATH)


def prepare_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download, export, and validate the MNIST dataset."""
    ensure_directories()

    if TRAIN_CSV_PATH.exists() and TEST_CSV_PATH.exists():
        logger.info("Existing CSV dataset files found. Validating...")
        try:
            train_df = pd.read_csv(TRAIN_CSV_PATH)
            test_df = pd.read_csv(TEST_CSV_PATH)
            validate_dataframe(train_df, 60000, "mnist_train.csv")
            validate_dataframe(test_df, 10000, "mnist_test.csv")
            if not DATASET_META_PATH.exists():
                save_metadata(train_df, test_df)
            logger.info("Dataset validation passed. Skipping download.")
            return train_df, test_df
        except Exception as exc:
            logger.warning("Existing dataset validation failed (%s). Re-downloading...", exc)

    logger.info("Downloading MNIST dataset via TensorFlow/Keras...")
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    train_df = export_to_csv(x_train, y_train, TRAIN_CSV_PATH)
    test_df = export_to_csv(x_test, y_test, TEST_CSV_PATH)

    validate_dataframe(train_df, 60000, "mnist_train.csv")
    validate_dataframe(test_df, 10000, "mnist_test.csv")
    save_metadata(train_df, test_df)
    logger.info("Dataset preparation completed successfully.")
    return train_df, test_df


if __name__ == "__main__":
    prepare_dataset()
