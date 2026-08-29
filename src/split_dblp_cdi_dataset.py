"""Reproducibly split sampled DBLP CDI records into train and test sets."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data/profile_candidate/dblp_cdi_sampled.json"
TRAIN_PATH = ROOT / "data/profile_candidate/dblp_cdi_sampled_train.json"
TEST_PATH = ROOT / "data/profile_candidate/dblp_cdi_sampled_test.json"
REPORT_PATH = ROOT / "logs/dblp_cdi_split_report.json"

TRAIN_RATIO = 0.8
TEST_RATIO = 0.2
SEED = 42


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"CDI sampled input not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError("CDI sampled JSON root must be an array.")
    if any(not isinstance(record, dict) for record in records):
        raise TypeError("Every CDI sampled record must be a JSON object.")
    return records


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> None:
    records = load_records(INPUT_PATH)
    total_records = len(records)
    train_count = int(total_records * TRAIN_RATIO)

    shuffled_indices = list(range(total_records))
    random.Random(SEED).shuffle(shuffled_indices)
    train_index_set = set(shuffled_indices[:train_count])

    # Membership is randomized, while iterating original indices preserves
    # the source-relative order within each output split.
    train_records = [
        record
        for index, record in enumerate(records)
        if index in train_index_set
    ]
    test_records = [
        record
        for index, record in enumerate(records)
        if index not in train_index_set
    ]

    if len(train_records) + len(test_records) != total_records:
        raise RuntimeError("Train/test split does not cover all input records.")
    if len(train_records) != train_count:
        raise RuntimeError("Generated train count does not match target count.")

    write_json(TRAIN_PATH, train_records)
    write_json(TEST_PATH, test_records)
    report = {
        "input_file": str(INPUT_PATH.relative_to(ROOT)),
        "total_records": total_records,
        "train_records": len(train_records),
        "test_records": len(test_records),
        "train_ratio": TRAIN_RATIO,
        "test_ratio": TEST_RATIO,
        "seed": SEED,
    }
    write_json(REPORT_PATH, report)

    print(f"Total records: {total_records}")
    print(f"Train records: {len(train_records)}")
    print(f"Test records: {len(test_records)}")
    print(f"Random seed: {SEED}")


if __name__ == "__main__":
    main()
