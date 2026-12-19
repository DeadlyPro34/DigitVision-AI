"""Split or reassemble the MNIST training CSV for GitHub's per-file limit."""
import argparse
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "dataset"
SOURCE = DATA / "mnist_train.csv"
MANIFEST = DATA / "mnist_train_parts.json"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def split():
    parts = []
    with SOURCE.open("rb") as source:
        header = source.readline()
        for index in range(3):
            path = DATA / f"mnist_train_part_{index + 1:02d}.csv"
            with path.open("wb") as target:
                target.write(header)
                for _ in range(20000):
                    line = source.readline()
                    if not line:
                        raise ValueError("Unexpected end of training CSV")
                    target.write(line)
            parts.append({"file": path.name, "rows": 20000, "sha256": digest(path)})
        if source.read(1):
            raise ValueError("Unexpected extra training rows")
    MANIFEST.write_text(json.dumps({"sha256": digest(SOURCE), "parts": parts}, indent=2) + "\n", encoding="utf-8")


def join():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if SOURCE.exists():
        if digest(SOURCE) == manifest["sha256"]:
            print("Existing training CSV matches the manifest.")
            return
        raise ValueError("Existing training CSV differs from the manifest; move it before joining.")
    temporary = SOURCE.with_suffix(".assembling")
    try:
        with temporary.open("wb") as target:
            for index, item in enumerate(manifest["parts"]):
                part = DATA / item["file"]
                if digest(part) != item["sha256"]:
                    raise ValueError("Checksum mismatch: " + part.name)
                with part.open("rb") as source:
                    header = source.readline()
                    if index == 0:
                        target.write(header)
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(block)
        if digest(temporary) != manifest["sha256"]:
            raise ValueError("Reconstructed CSV checksum mismatch")
        temporary.replace(SOURCE)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("split", "join"))
    args = parser.parse_args()
    split() if args.action == "split" else join()
