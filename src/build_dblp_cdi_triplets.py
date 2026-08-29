"""Build text-level DBLP CDI triplets from the CDI training split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data/profile_candidate/dblp_cdi_sampled_train.json"
OUTPUT_PATH = ROOT / "data/triplets/cdi_triplets_train.json"
REPORT_PATH = ROOT / "logs/cdi_triplets_build_report.json"


def load_json_array(path: Path) -> list[Any]:
    if not path.is_file():
        raise FileNotFoundError(f"CDI sampled input not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError("CDI sampled JSON root must be an array.")
    return records


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> None:
    records = load_json_array(INPUT_PATH)
    triplets: list[dict[str, str]] = []
    invalid_records = 0
    valid_records = 0

    for record in records:
        if not isinstance(record, dict):
            invalid_records += 1
            continue
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            invalid_records += 1
            continue

        triplets.append(
            {
                "anchor": content,
                "positive": content,
                "negative": content,
            }
        )
        valid_records += 1

    inconsistent_triplets = sum(
        not (
            triplet["anchor"]
            == triplet["positive"]
            == triplet["negative"]
        )
        for triplet in triplets
    )
    if len(triplets) != valid_records:
        raise RuntimeError("Valid-record and output-triplet counts differ.")

    write_json(OUTPUT_PATH, triplets)
    report = {
        "input_file": str(INPUT_PATH.relative_to(ROOT)),
        "output_file": str(OUTPUT_PATH.relative_to(ROOT)),
        "input_records": len(records),
        "output_triplets": len(triplets),
        "invalid_records": invalid_records,
        "inconsistent_triplets": inconsistent_triplets,
    }
    write_json(REPORT_PATH, report)

    print(f"Total input records: {len(records)}")
    print(f"Valid records: {valid_records}")
    print(f"Invalid records: {invalid_records}")
    print(f"Total output triplets: {len(triplets)}")
    print(f"Inconsistent triplets: {inconsistent_triplets}")


if __name__ == "__main__":
    main()
