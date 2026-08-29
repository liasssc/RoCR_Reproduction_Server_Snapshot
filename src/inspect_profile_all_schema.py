#!/usr/bin/env python3
"""Inspect RoCR v2 profile_all schemas without modifying the dataset."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from build_dblp_profile_candidate import JsonArrayStream


DEFAULT_INPUT = Path("data/profile/profile_all.json")
DEFAULT_REPORT = Path(
    "logs/profile_all_schema_inspection_report.json"
)
RANDOM_SEED = 20260806
SAMPLE_SIZE = 5
MOVIELENS_TAG_PATHS = (
    "metadata.raw_tags",
    "metadata.attributes.raw_tags",
    "metadata.tags",
    "metadata.attributes.tags",
)


def nested_get(record: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    current: Any = record
    for component in path.split("."):
        if not isinstance(current, Mapping) or component not in current:
            return False, None
        current = current[component]
    return True, current


def schema_view(record: Mapping[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata")
    metadata_keys = (
        list(metadata.keys()) if isinstance(metadata, Mapping) else []
    )
    attributes = (
        metadata.get("attributes")
        if isinstance(metadata, Mapping)
        else None
    )
    attributes_keys = (
        list(attributes.keys()) if isinstance(attributes, Mapping) else []
    )
    return {
        "top_level_fields": list(record.keys()),
        "metadata_type": type(metadata).__name__,
        "metadata_keys": metadata_keys,
        "attributes_type": (
            type(attributes).__name__
            if attributes is not None
            else None
        ),
        "attributes_keys": attributes_keys,
        "record": dict(record),
    }


def reservoir_add(
    reservoir: list[dict[str, Any]],
    record: Mapping[str, Any],
    seen_count: int,
    rng: random.Random,
) -> None:
    copied = schema_view(record)
    if len(reservoir) < SAMPLE_SIZE:
        reservoir.append(copied)
        return
    position = rng.randrange(seen_count)
    if position < SAMPLE_SIZE:
        reservoir[position] = copied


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


def inspect(input_path: Path, report_path: Path) -> dict[str, Any]:
    rng_by_source = {
        "movielens": random.Random(RANDOM_SEED),
        "dblp": random.Random(RANDOM_SEED + 1),
    }
    source_counts: Counter[str] = Counter()
    samples: dict[str, list[dict[str, Any]]] = {
        "movielens": [],
        "dblp": [],
    }
    tag_path_counts: Counter[str] = Counter()
    tag_path_types: dict[str, Counter[str]] = {
        path: Counter() for path in MOVIELENS_TAG_PATHS
    }
    dblp_metadata_key_counts: Counter[str] = Counter()
    dblp_attribute_key_counts: Counter[str] = Counter()
    total_records = 0

    with input_path.open("r", encoding="utf-8") as source:
        for total_records, record in enumerate(
            JsonArrayStream(source), start=1
        ):
            if not isinstance(record, Mapping):
                raise TypeError(f"record {total_records} must be an object")
            source_name = record.get("source")
            if source_name not in samples:
                continue
            source_counts[source_name] += 1
            reservoir_add(
                samples[source_name],
                record,
                source_counts[source_name],
                rng_by_source[source_name],
            )

            metadata = record.get("metadata")
            if source_name == "movielens":
                for path in MOVIELENS_TAG_PATHS:
                    exists, value = nested_get(record, path)
                    if exists:
                        tag_path_counts[path] += 1
                        tag_path_types[path][type(value).__name__] += 1
            elif isinstance(metadata, Mapping):
                for key in metadata:
                    dblp_metadata_key_counts[key] += 1
                attributes = metadata.get("attributes")
                if isinstance(attributes, Mapping):
                    for key in attributes:
                        dblp_attribute_key_counts[key] += 1

    detected_paths = [
        path for path in MOVIELENS_TAG_PATHS
        if tag_path_counts[path] > 0
    ]
    detected_tag_path: str | None
    if len(detected_paths) == 1:
        detected_tag_path = detected_paths[0]
    else:
        detected_tag_path = None

    report = {
        "input_file": str(input_path),
        "random_seed": RANDOM_SEED,
        "total_record_count": total_records,
        "movielens_count": source_counts["movielens"],
        "dblp_count": source_counts["dblp"],
        "sample_records": samples,
        "movielens_tag_path_check": {
            path: {
                "record_count": tag_path_counts[path],
                "value_types": dict(sorted(tag_path_types[path].items())),
                "exists_in_all_movielens_records": (
                    tag_path_counts[path] == source_counts["movielens"]
                ),
            }
            for path in MOVIELENS_TAG_PATHS
        },
        "detected_movielens_tag_path": detected_tag_path,
        "detected_dblp_metadata_path": {
            "metadata_root": "metadata",
            "attributes_path": "metadata.attributes",
            "metadata_key_presence": dict(
                sorted(dblp_metadata_key_counts.items())
            ),
            "attribute_key_presence": dict(
                sorted(dblp_attribute_key_counts.items())
            ),
        },
        "json_valid": True,
        "label_generated": False,
        "label_pool_generated": False,
        "triplet_generated": False,
        "input_modified": False,
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.is_file():
        raise SystemExit(f"profile_all not found: {args.input}")
    report = inspect(args.input, args.report)
    print("profile_all schema inspection completed")
    print(f"MovieLens count: {report['movielens_count']}")
    print(f"DBLP count: {report['dblp_count']}")
    print(
        "Detected MovieLens tag path: "
        f"{report['detected_movielens_tag_path']}"
    )
    for source_name in ("movielens", "dblp"):
        print(f"\n===== {source_name.upper()} SAMPLES =====")
        for index, sample in enumerate(
            report["sample_records"][source_name], start=1
        ):
            print(f"\n--- {source_name} sample {index} ---")
            print(json.dumps(sample, ensure_ascii=False, indent=2))
    print(f"\nReport: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
