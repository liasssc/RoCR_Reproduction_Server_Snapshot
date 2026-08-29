#!/usr/bin/env python3
"""Validate and summarize the unified raw profile dataset."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_INPUT = Path("data/profile/raw_profile.json")
SUPPORTED_DOMAINS = {"movie", "citation", "product", "news", "dblp"}
REQUIRED_FIELDS = {"id", "domain", "content", "label"}


def percentile(sorted_values: Sequence[int], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def describe_lengths(values: Sequence[int]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"min": 0, "p50": 0, "mean": 0, "p95": 0, "max": 0}
    return {
        "min": ordered[0],
        "p50": percentile(ordered, 0.50),
        "mean": round(statistics.fmean(ordered), 2),
        "p95": percentile(ordered, 0.95),
        "max": ordered[-1],
    }


def load_records(path: Path) -> list[Any]:
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise TypeError("profile file root must be a JSON array")
    return records


def validate_records(records: Sequence[Any]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[tuple[str, str]] = set()

    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            errors.append(f"record {index}: expected object")
            continue
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            errors.append(f"record {index}: missing fields {sorted(missing)}")
        for field in ("id", "content", "label"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"record {index}: {field} is missing or empty")
        domain = record.get("domain")
        if domain not in SUPPORTED_DOMAINS:
            errors.append(f"record {index}: unsupported domain {domain!r}")
        if isinstance(record.get("id"), str) and isinstance(domain, str):
            identity = (domain, record["id"])
            if identity in seen_ids:
                errors.append(f"record {index}: duplicate (domain, id) {identity!r}")
            seen_ids.add(identity)
    return errors


def print_report(records: Sequence[Any], sample_count: int) -> None:
    valid_objects = [record for record in records if isinstance(record, Mapping)]
    contents = [
        record["content"]
        for record in valid_objects
        if isinstance(record.get("content"), str) and record["content"].strip()
    ]
    labels = [
        record["label"]
        for record in valid_objects
        if isinstance(record.get("label"), str) and record["label"].strip()
    ]
    label_counts = Counter(labels)

    print(f"total samples: {len(records)}")
    print(f"records with content: {len(contents)}")
    print(f"records with label: {len(labels)}")
    print(
        "content length distribution (characters): "
        f"{describe_lengths([len(content) for content in contents])}"
    )
    print(f"label number: {len(label_counts)}")
    print("label distribution:")
    for label, count in label_counts.most_common():
        print(f"  {label!r}: {count}")

    shown = min(sample_count, len(valid_objects))
    print(f"manual inspection samples: {shown}")
    for record in valid_objects[:shown]:
        print(json.dumps(dict(record), ensure_ascii=False))
    if len(valid_objects) < sample_count:
        print(
            f"warning: requested {sample_count} samples but only "
            f"{len(valid_objects)} object records are available"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--sample-count", type=int, default=10)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.sample_count < 10:
        parser.error("--sample-count must be at least 10")
    if not args.input.is_file():
        parser.error(f"profile file not found: {args.input}")

    try:
        records = load_records(args.input)
    except (OSError, TypeError, json.JSONDecodeError) as error:
        parser.exit(2, f"error: {error}\n")

    errors = validate_records(records)
    print_report(records, args.sample_count)
    if errors:
        print(f"validation errors: {len(errors)}")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("validation errors: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
