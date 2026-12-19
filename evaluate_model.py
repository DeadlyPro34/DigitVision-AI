"""Model evaluation script for DigitVision AI."""

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import (
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    EVALUATION_METRICS_PATH,
    INPUT_SHAPE,
    MODEL_PATH,
    NUM_CLASSES,
    TEST_CSV_PATH,
    TRAINING_HISTORY_PATH,
    ensure_directories,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def save_confusion_matrix_plot(cm: np.ndarray) -> None:
    """Save a dark-themed confusion matrix heatmap to reports/confusion_matrix.png."""
    plt.figure(figsize=(8, 6.5), facecolor="#09090B")
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        cbar=True,
        linewidths=0.5,
        linecolor="#27272A",
    )
    ax.set_facecolor("#18181B")
    ax.set_title("MNIST Test Set Confusion Matrix", color="#FAFAFA", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label", color="#A1A1AA", fontsize=11)
    ax.set_ylabel("True Label", color="#A1A1AA", fontsize=11)
    ax.tick_params(colors="#FAFAFA")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150, facecolor="#09090B")
    plt.close()


def evaluate() -> None:
    """Evaluate the trained model on the MNIST test set and save artifacts."""
    ensure_directories()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'python train_model.py' first."
        )
    if not TEST_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found at {TEST_CSV_PATH}. Run 'python prepare_dataset.py' first."
        )

    import tensorflow as tf

    logger.info("Loading model from %s...", MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    logger.info("Loading test dataset from %s...", TEST_CSV_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)
    y_test = test_df["label"].values.astype(np.int32)
    x_test = test_df.iloc[:, 1:].values.astype(np.float32) / 255.0
    x_test = x_test.reshape(-1, *INPUT_SHAPE)

    logger.info("Evaluating model on %d test samples...", len(x_test))
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_probs = model.predict(x_test, batch_size=128, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    precision = float(precision_score(y_test, y_pred, average="weighted"))
    recall = float(recall_score(y_test, y_pred, average="weighted"))
    f1 = float(f1_score(y_test, y_pred, average="weighted"))

    cm = confusion_matrix(y_test, y_pred)
    save_confusion_matrix_plot(cm)

    cls_report = classification_report(
        y_test, y_pred, target_names=[str(i) for i in range(NUM_CLASSES)], output_dict=True
    )
    CLASSIFICATION_REPORT_PATH.write_text(
        json.dumps(cls_report, indent=2), encoding="utf-8"
    )

    # Collect sample indices for correctly classified and misclassified examples
    correct_indices = np.where(y_pred == y_test)[0][:20].tolist()
    misclassified_indices = np.where(y_pred != y_test)[0][:20].tolist()
    misclassified_samples = [
        {
            "index": int(idx),
            "true_label": int(y_test[idx]),
            "predicted_label": int(y_pred[idx]),
            "confidence": float(y_probs[idx][y_pred[idx]]),
        }
        for idx in misclassified_indices
    ]
    correct_samples = [
        {
            "index": int(idx),
            "true_label": int(y_test[idx]),
            "predicted_label": int(y_pred[idx]),
            "confidence": float(y_probs[idx][y_pred[idx]]),
        }
        for idx in correct_indices
    ]

    training_meta = {}
    if TRAINING_HISTORY_PATH.exists():
        training_meta = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))

    metrics_payload = {
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_score_weighted": f1,
        "total_test_samples": int(len(y_test)),
        "total_parameters": int(model.count_params()),
        "epochs_completed": training_meta.get("epochs_completed"),
        "training_duration_seconds": training_meta.get("training_duration_seconds"),
        "final_train_accuracy": training_meta.get("final_train_accuracy"),
        "final_val_accuracy": training_meta.get("final_val_accuracy"),
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": {
            str(i): float(cm[i, i] / cm[i].sum()) for i in range(NUM_CLASSES)
        },
        "correct_samples": correct_samples,
        "misclassified_samples": misclassified_samples,
    }

    EVALUATION_METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    logger.info(
        "Evaluation complete | Test Accuracy: %.4f | Test Loss: %.4f | F1: %.4f",
        test_accuracy,
        test_loss,
        f1,
    )


if __name__ == "__main__":
    evaluate()
