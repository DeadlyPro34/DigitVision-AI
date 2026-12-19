"""Export synthetic inputs reconstructed from the current training generators.

This does not train or modify any model. Historical in-memory arrays were not saved.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from config import RANDOM_SEED
from train_validator import _generate_non_digit_samples
from train_operator_model import OPERATORS, _render_operator

ROOT = Path(__file__).resolve().parent / "dataset" / "synthetic"


def write_parts(name, images, labels, partitions, part_size=5000):
    files = []
    header = ["partition", "label"] + [f"pixel_{i}" for i in range(784)]
    for start in range(0, len(images), part_size):
        path = ROOT / f"{name}_{start // part_size + 1:02d}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for image, label, partition in zip(images[start:start + part_size],
                                               labels[start:start + part_size],
                                               partitions[start:start + part_size]):
                pixels = np.rint(image.reshape(-1) * 255).astype(np.uint8)
                if not np.array_equal(pixels.astype(np.float32) / 255.0, image.reshape(-1)):
                    raise ValueError("Image cannot be represented losslessly as uint8")
                writer.writerow([partition, label, *pixels.tolist()])
        files.append(path.name)
    return files


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    negative = _generate_non_digit_samples(12000, RANDOM_SEED)
    held_out = _generate_non_digit_samples(2000, RANDOM_SEED + 999)
    indices = np.arange(24000)
    labels = np.r_[np.ones(12000, dtype=int), np.zeros(12000, dtype=int)]
    _, validation = train_test_split(indices, test_size=0.15, random_state=RANDOM_SEED, stratify=labels)
    validation = set(validation.tolist())
    partitions = ["validation" if i in validation else "train" for i in range(12000, 24000)]
    validator_files = write_parts("validator_negative", np.concatenate([negative, held_out]),
                                  ["non_digit"] * 14000, partitions + ["test"] * 2000)

    rng = random.Random(RANDOM_SEED)
    images = np.array([_render_operator(i, rng) for i in range(len(OPERATORS)) for _ in range(2000)])
    labels = np.repeat(np.arange(len(OPERATORS)), 2000)
    train, test = train_test_split(np.arange(len(labels)), test_size=0.2,
                                   random_state=RANDOM_SEED, stratify=labels)
    partitions = np.full(len(labels), "train", dtype=object)
    partitions[test] = "test"
    partitions[train[int(len(train) * 0.9):]] = "validation"
    operator_files = write_parts("operator", images, [OPERATORS[i] for i in labels], partitions)
    manifest = {
        "provenance": "Reconstructed with current source generators and seeds. Original in-memory arrays were not saved.",
        "format": "Each row has partition, label and 784 row-major uint8 pixels. Divide pixels by 255 for model inputs.",
        "seed": RANDOM_SEED,
        "validator_negative_files": validator_files,
        "validator_positive_source": "First 12000 rows of mnist_train.csv; test uses first 2000 rows of mnist_test.csv.",
        "operator_files": operator_files,
        "operator_labels": OPERATORS,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Exported synthetic datasets to", ROOT)


if __name__ == "__main__":
    main()
