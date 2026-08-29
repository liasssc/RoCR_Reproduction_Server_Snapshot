#!/usr/bin/env python3
"""Uniformly sample DBLP profile candidates with a fixed random seed."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Mapping

from build_dblp_profile_candidate import JsonArrayStream


DEFAULT_INPUT = Path(
    "data/profile_candidate/dblp_profile_candidate.json"
)
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/dblp_profile_sampled.json"
)
DEFAULT_REPORT = Path("logs/dblp_profile_sampling_report.json")
SAMPLE_SIZE = 40_000
RANDOM_SEED = 20260804
PROGRESS_INTERVAL = 1_000_000


def validate_record(
    record: Any,
    record_index: int,
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {record_index} must be an object")
    if set(record) != {
        "profile_id",
        "content",
        "source",
        "metadata",
    }:
        raise ValueError(f"record {record_index} has invalid schema")
    if (
        not isinstance(record["profile_id"], str)
        or not record["profile_id"]
    ):
        raise TypeError(
            f"record {record_index}.profile_id must be non-empty"
        )
    if not isinstance(record["content"], str):
        raise TypeError(
            f"record {record_index}.content must be a string"
        )
    if record["source"] != "dblp":
        raise ValueError(f"record {record_index} has invalid source")
    if not isinstance(record["metadata"], Mapping):
        raise TypeError(
            f"record {record_index}.metadata must be an object"
        )
    # Copy only the container objects; all values remain unchanged.
    return {
        "profile_id": record["profile_id"],
        "content": record["content"],
        "source": record["source"],
        "metadata": dict(record["metadata"]),
    }


def reservoir_sample(
    input_path: Path,
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    rng = random.Random(seed)
    reservoir: list[tuple[int, dict[str, Any]]] = []
    input_count = 0

    with input_path.open("r", encoding="utf-8") as source:
        for input_count, raw_record in enumerate(
            JsonArrayStream(source), start=1
        ):
            record = validate_record(raw_record, input_count)
            if input_count <= sample_size:
                reservoir.append((input_count, record))
            else:
                replacement = rng.randrange(input_count)
                if replacement < sample_size:
                    reservoir[replacement] = (input_count, record)
            if input_count % PROGRESS_INTERVAL == 0:
                print(
                    f"scanned DBLP profiles: {input_count}",
                    flush=True,
                )

    if input_count < sample_size:
        raise ValueError(
            f"input contains {input_count} records, fewer than "
            f"requested {sample_size}"
        )
    # Preserve original source order among selected records.
    reservoir.sort(key=lambda item: item[0])
    return [record for _, record in reservoir], input_count


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as destination:
            json.dump(value, destination, ensure_ascii=False, indent=2)
            destination.write("\n")
        temporary.replace(path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def validate_output(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list):
        raise TypeError("sample output root must be an array")
    if len(records) != SAMPLE_SIZE:
        raise ValueError(
            f"expected {SAMPLE_SIZE} records, got {len(records)}"
        )

    profile_ids: set[str] = set()
    duplicate_profile_id = 0
    for index, record in enumerate(records, start=1):
        validate_record(record, index)
        profile_id = record["profile_id"]
        if profile_id in profile_ids:
            duplicate_profile_id += 1
        profile_ids.add(profile_id)
    return {
        "json_valid": True,
        "output_count": len(records),
        "profile_id_duplicate_count": duplicate_profile_id,
        "schema_valid": True,
    }


def run(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    seed: int,
) -> dict[str, Any]:
    input_stat_before = input_path.stat()
    records, input_count = reservoir_sample(
        input_path, SAMPLE_SIZE, seed
    )
    write_json(output_path, records)
    validation = validate_output(output_path)
    input_stat_after = input_path.stat()
    input_unchanged = (
        input_stat_before.st_size == input_stat_after.st_size
        and input_stat_before.st_mtime_ns == input_stat_after.st_mtime_ns
    )
    if not input_unchanged:
        raise RuntimeError("DBLP profile candidate changed during sampling")

    report: dict[str, Any] = {
        "input_count": input_count,
        "output_count": validation["output_count"],
        "random_seed": seed,
        "json_validity_check": validation["json_valid"],
        "profile_id_duplicate_check": {
            "duplicate_count": validation[
                "profile_id_duplicate_count"
            ],
            "passed": validation[
                "profile_id_duplicate_count"
            ] == 0,
        },
        "validation": validation,
        "input_modified": False,
        "raw_data_modified": False,
        "profile_id_renumbered": False,
        "cdi_label_generated": False,
        "triplet_generated": False,
        "sampling_method": "uniform reservoir sampling without replacement",
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.is_file():
        raise SystemExit(f"DBLP profile candidate not found: {args.input}")
    report = run(args.input, args.output, args.report, args.seed)
    print(f"input count: {report['input_count']}")
    print(f"output count: {report['output_count']}")
    print(f"random seed: {report['random_seed']}")
    print("DBLP profile candidate sampling completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
