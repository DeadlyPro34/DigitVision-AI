"""Verify stored models against the local MNIST test CSV without training."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score

ROOT = Path(__file__).resolve().parent


def main():
    import tensorflow as tf

    data = pd.read_csv(ROOT / "dataset/mnist_test.csv", dtype=np.uint8)
    labels = data.iloc[:, 0].to_numpy()
    pixels = data.iloc[:, 1:].to_numpy().reshape(-1, 28, 28, 1).astype("float32") / 255.0
    results = {"dataset": "dataset/mnist_test.csv", "samples": len(labels), "models": {}}
    for name, filename in [("cnn", "digit_model.keras"), ("ann", "ann_model.keras")]:
        path = ROOT / "models" / filename
        model = tf.keras.models.load_model(path, compile=False)
        inputs = pixels if name == "cnn" else pixels.reshape(-1, 784)
        probabilities = model.predict(inputs, batch_size=256, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        results["models"][name] = {
            "file": filename,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "parameters": model.count_params(),
            "correct": int(np.sum(predictions == labels)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "loss": float(log_loss(labels, probabilities, labels=list(range(10)))),
            "precision_weighted": float(precision_score(labels, predictions, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(labels, predictions, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        }
    output = ROOT / "reports/submission_verification.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
