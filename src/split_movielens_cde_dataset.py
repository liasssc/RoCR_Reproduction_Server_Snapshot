"""Reproducibly split MovieLens CDE label-source records into train/test."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    ROOT / "data/profile_candidate/movielens_cde_label_source.json"
)
TRAIN_PATH = (
    ROOT / "data/profile_candidate/movielens_cde_label_source_train.json"
)
TEST_PATH = (
    ROOT / "data/profile_candidate/movielens_cde_label_source_test.json"
)
SEED = 42
TRAIN_RATIO = 0.8


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError("Input JSON must be an array.")
    if any(not isinstance(record, dict) for record in records):
        raise TypeError("Every input record must be a JSON object.")
    return records


def save_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(records, stream, ensure_ascii=False, indent=2)


def main() -> None:
    records = load_records(INPUT_PATH)
    indices = list(range(len(records)))
    random.Random(SEED).shuffle(indices)

    train_count = int(len(records) * TRAIN_RATIO)
    train_indices = indices[:train_count]
    test_indices = indices[train_count:]
    train_records = [records[index] for index in train_indices]
    test_records = [records[index] for index in test_indices]

    if set(train_indices).intersection(test_indices):
        raise RuntimeError("Train/test split contains overlapping records.")
    if sorted(train_indices + test_indices) != list(range(len(records))):
        raise RuntimeError("Train/test split does not cover all records.")

    save_records(TRAIN_PATH, train_records)
    save_records(TEST_PATH, test_records)

    total = len(records)
    actual_train_ratio = len(train_records) / total if total else 0.0
    actual_test_ratio = len(test_records) / total if total else 0.0
    print(f"original count: {total}")
    print(f"train count: {len(train_records)}")
    print(f"test count: {len(test_records)}")
    print(
        "train/test ratio: "
        f"{actual_train_ratio:.6f}/{actual_test_ratio:.6f}"
    )
    print(f"seed: {SEED}")
    print(f"train output: {TRAIN_PATH}")
    print(f"test output: {TEST_PATH}")


if __name__ == "__main__":
    main()
