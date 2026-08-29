#!/usr/bin/env python3
"""Merge LLM decisions into an unchanged MovieLens refinement batch.

Example:
    python src/merge_llm_decision_to_refined.py --batch 0010
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = PROJECT_ROOT / "data/labels/llm_refinement_batches"
RESULT_DIR = PROJECT_ROOT / "data/labels/llm_refinement_results"
LOG_DIR = PROJECT_ROOT / "logs"
VALID_DECISIONS = {"keep", "remove"}


def normalize_batch_number(value: str) -> str:
    """Return a four-digit batch number from values such as 10 or batch_0010."""
    match = re.fullmatch(r"(?:batch_)?(\d{1,4})", value.strip())
    if not match:
        raise argparse.ArgumentTypeError(
            "--batch must be a number such as 0010 or a name such as batch_0010"
        )
    return f"{int(match.group(1)):04d}"


def read_json_array(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"Input file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    if not all(isinstance(item, dict) for item in data):
        raise ValueError(f"Every array item must be a JSON object in {path}")
    return data


def duplicate_ids(records: list[dict[str, Any]]) -> list[str]:
    ids = [item.get("label_id") for item in records if "label_id" in item]
    return sorted(str(label_id) for label_id, count in Counter(ids).items() if count > 1)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge label decisions into a MovieLens LLM refinement batch."
    )
    parser.add_argument(
        "--batch",
        required=True,
        type=normalize_batch_number,
        help="Batch number, for example 0010.",
    )
    args = parser.parse_args()
    batch_number = args.batch

    batch_path = BATCH_DIR / f"batch_{batch_number}.json"
    decision_path = RESULT_DIR / f"batch_{batch_number}_decision.json"
    output_path = RESULT_DIR / f"batch_{batch_number}_refined.json"
    report_path = LOG_DIR / f"llm_decision_merge_report_batch_{batch_number}.json"

    try:
        batch_records = read_json_array(batch_path)
        decision_records = read_json_array(decision_path)

        missing_batch_id = [
            index for index, item in enumerate(batch_records) if "label_id" not in item
        ]
        missing_decision_fields = [
            index
            for index, item in enumerate(decision_records)
            if any(field not in item for field in ("label_id", "decision", "reason"))
        ]
        if missing_batch_id:
            raise ValueError(
                f"Original batch records missing label_id at indexes: {missing_batch_id}"
            )
        if missing_decision_fields:
            raise ValueError(
                "Decision records missing label_id/decision/reason at indexes: "
                f"{missing_decision_fields}"
            )

        batch_duplicates = duplicate_ids(batch_records)
        decision_duplicates = duplicate_ids(decision_records)
        duplicate_count = len(batch_duplicates) + len(decision_duplicates)
        if duplicate_count:
            raise ValueError(
                "Duplicate label_id detected; "
                f"batch={batch_duplicates}, decision={decision_duplicates}"
            )

        invalid_decisions = [
            {
                "label_id": item["label_id"],
                "decision": item["decision"],
            }
            for item in decision_records
            if item["decision"] not in VALID_DECISIONS
        ]
        if invalid_decisions:
            raise ValueError(
                f"decision must be keep/remove; invalid records: {invalid_decisions}"
            )

        decision_by_id = {item["label_id"]: item for item in decision_records}
        batch_ids = [item["label_id"] for item in batch_records]
        batch_id_set = set(batch_ids)
        missing_ids = [label_id for label_id in batch_ids if label_id not in decision_by_id]
        extra_ids = [
            item["label_id"]
            for item in decision_records
            if item["label_id"] not in batch_id_set
        ]
        if missing_ids:
            raise ValueError(f"Missing decisions for label_id values: {missing_ids}")
        if extra_ids:
            raise ValueError(f"Decision file contains unknown label_id values: {extra_ids}")

        collisions = [
            item["label_id"]
            for item in batch_records
            if "decision" in item or "reason" in item
        ]
        if collisions:
            raise ValueError(
                "Original records already contain decision/reason fields: "
                f"{collisions}"
            )

        refined_records: list[dict[str, Any]] = []
        for original in batch_records:
            decision = decision_by_id[original["label_id"]]
            # Dict unpacking preserves every original key and its order, then appends
            # decision and reason as the final two fields.
            refined_records.append(
                {
                    **original,
                    "decision": decision["decision"],
                    "reason": decision["reason"],
                }
            )

        keep_count = sum(item["decision"] == "keep" for item in refined_records)
        remove_count = sum(item["decision"] == "remove" for item in refined_records)
        report = {
            "total": len(refined_records),
            "keep": keep_count,
            "remove": remove_count,
            "missing": 0,
            "duplicate": 0,
            "batch": batch_number,
            "input_batch": str(batch_path.relative_to(PROJECT_ROOT)),
            "input_decision": str(decision_path.relative_to(PROJECT_ROOT)),
            "output": str(output_path.relative_to(PROJECT_ROOT)),
            "extra_decision_ids": [],
            "validation": {
                "original_record_order_preserved": [
                    item["label_id"] for item in refined_records
                ]
                == batch_ids,
                "original_fields_preserved": all(
                    list(refined)[:-2] == list(original)
                    and all(refined[key] == value for key, value in original.items())
                    for original, refined in zip(batch_records, refined_records)
                ),
                "decision_values_valid": all(
                    item["decision"] in VALID_DECISIONS for item in refined_records
                ),
            },
        }

        write_json(output_path, refined_records)
        write_json(report_path, report)
        print(json.dumps(
            {
                "total": report["total"],
                "keep": report["keep"],
                "remove": report["remove"],
                "missing": report["missing"],
                "duplicate": report["duplicate"],
            },
            ensure_ascii=False,
            indent=2,
        ))
        print(f"Output: {output_path}")
        print(f"Report: {report_path}")
        return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
