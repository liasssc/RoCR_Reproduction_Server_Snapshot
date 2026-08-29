#!/usr/bin/env python3
"""Merge Amazon, MovieLens, and DBLP candidates into profile_all.json."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, TextIO

from build_dblp_profile_candidate import JsonArrayStream


DEFAULT_AMAZON = Path(
    "data/profile_candidate/amazon_profile_candidate.json"
)
DEFAULT_MOVIELENS = Path(
    "data/profile_candidate/movielens_profile_candidate.json"
)
DEFAULT_DBLP = Path(
    "data/profile_candidate/dblp_profile_sampled.json"
)
DEFAULT_OUTPUT = Path("data/profile/profile_all.json")
DEFAULT_REPORT = Path("logs/profile_all_merge_report.json")
SOURCE_ORDER = ("amazon", "movielens", "dblp")
EXPECTED_INPUT_SCHEMA = {
    "profile_id",
    "source",
    "content",
    "metadata",
}
EXPECTED_OUTPUT_SCHEMA = {
    "profile_id",
    "source",
    "content",
    "metadata",
}


def validate_input_record(
    record: Any,
    expected_source: str,
    record_index: int,
) -> tuple[str, Mapping[str, Any]]:
    if not isinstance(record, Mapping):
        raise TypeError(
            f"{expected_source} record {record_index} must be an object"
        )
    if set(record) != EXPECTED_INPUT_SCHEMA:
        raise ValueError(
            f"{expected_source} record {record_index} has invalid schema"
        )
    if record["source"] != expected_source:
        raise ValueError(
            f"{expected_source} record {record_index} has source "
            f"{record['source']!r}"
        )
    content = record["content"]
    metadata = record["metadata"]
    if not isinstance(content, str):
        raise TypeError(
            f"{expected_source} record {record_index}.content "
            "must be a string"
        )
    if not isinstance(metadata, Mapping):
        raise TypeError(
            f"{expected_source} record {record_index}.metadata "
            "must be an object"
        )
    return content, metadata


def write_profile(
    destination: TextIO,
    profile_number: int,
    source: str,
    content: str,
    metadata: Mapping[str, Any],
    first_record: bool,
) -> bool:
    if not first_record:
        destination.write(",\n")
    profile = {
        "profile_id": f"profile_{profile_number:08d}",
        "source": source,
        "content": content,
        "metadata": dict(metadata),
    }
    destination.write("  ")
    json.dump(profile, destination, ensure_ascii=False)
    return False


def merge(
    candidate_paths: Mapping[str, Path],
    output_path: Path,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.name}.tmp")
    source_counts: Counter[str] = Counter()
    empty_content_count = 0
    total_count = 0

    try:
        with temporary_output.open("w", encoding="utf-8") as destination:
            destination.write("[\n")
            first_record = True
            for source_name in SOURCE_ORDER:
                input_path = candidate_paths[source_name]
                with input_path.open("r", encoding="utf-8") as source:
                    for source_index, record in enumerate(
                        JsonArrayStream(source), start=1
                    ):
                        content, metadata = validate_input_record(
                            record,
                            source_name,
                            source_index,
                        )
                        total_count += 1
                        source_counts[source_name] += 1
                        empty_content_count += int(content == "")
                        first_record = write_profile(
                            destination,
                            total_count,
                            source_name,
                            content,
                            metadata,
                            first_record,
                        )
            destination.write("\n]\n")
        temporary_output.replace(output_path)
    except BaseException:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    return {
        "source_counts": {
            source: source_counts[source]
            for source in SOURCE_ORDER
        },
        "total_count": total_count,
        "empty_content_count": empty_content_count,
    }


def validate_output(
    output_path: Path,
    expected_counts: Mapping[str, int],
    expected_total: int,
) -> dict[str, Any]:
    source_distribution: Counter[str] = Counter()
    profile_ids: set[str] = set()
    duplicate_profile_id = 0
    empty_content_count = 0
    count = 0
    source_positions = {
        "amazon": 0,
        "movielens": 1,
        "dblp": 2,
    }
    last_source_position = 0

    with output_path.open("r", encoding="utf-8") as source:
        for count, profile in enumerate(JsonArrayStream(source), start=1):
            if not isinstance(profile, Mapping):
                raise TypeError(f"output profile {count} must be an object")
            if set(profile) != EXPECTED_OUTPUT_SCHEMA:
                raise ValueError(
                    f"output profile {count} has invalid schema"
                )
            expected_id = f"profile_{count:08d}"
            if profile["profile_id"] != expected_id:
                raise ValueError(
                    f"output profile {count} expected {expected_id}, "
                    f"got {profile['profile_id']!r}"
                )
            if profile["profile_id"] in profile_ids:
                duplicate_profile_id += 1
            profile_ids.add(profile["profile_id"])

            source_name = profile["source"]
            if source_name not in source_positions:
                raise ValueError(
                    f"output profile {count} has invalid source "
                    f"{source_name!r}"
                )
            position = source_positions[source_name]
            if position < last_source_position:
                raise ValueError("output source order is invalid")
            last_source_position = position
            source_distribution[source_name] += 1

            if not isinstance(profile["content"], str):
                raise TypeError(
                    f"output profile {count}.content must be a string"
                )
            empty_content_count += int(profile["content"] == "")
            if not isinstance(profile["metadata"], Mapping):
                raise TypeError(
                    f"output profile {count}.metadata must be an object"
                )

    if count != expected_total:
        raise ValueError(
            f"expected {expected_total} output profiles, got {count}"
        )
    actual_distribution = {
        source: source_distribution[source]
        for source in SOURCE_ORDER
    }
    if actual_distribution != dict(expected_counts):
        raise ValueError(
            f"source distribution mismatch: {actual_distribution}"
        )
    return {
        "json_valid": True,
        "profile_id_continuous": True,
        "duplicate_profile_id": duplicate_profile_id,
        "empty_content_count": empty_content_count,
        "source_order_valid": True,
        "source_distribution": actual_distribution,
        "schema_valid": True,
    }


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as destination:
            json.dump(report, destination, ensure_ascii=False, indent=2)
            destination.write("\n")
        temporary.replace(path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def run(
    candidate_paths: Mapping[str, Path],
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    input_stats_before = {
        source: (
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for source, path in candidate_paths.items()
    }
    merge_statistics = merge(candidate_paths, output_path)
    validation = validate_output(
        output_path,
        merge_statistics["source_counts"],
        merge_statistics["total_count"],
    )
    input_stats_after = {
        source: (
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for source, path in candidate_paths.items()
    }
    if input_stats_before != input_stats_after:
        raise RuntimeError("one or more candidate inputs changed")
    if (
        validation["empty_content_count"]
        != merge_statistics["empty_content_count"]
    ):
        raise ValueError("empty content validation count mismatch")

    report: dict[str, Any] = {
        "source_counts": merge_statistics["source_counts"],
        "total_count": merge_statistics["total_count"],
        "source_distribution": validation["source_distribution"],
        "empty_content_count": validation["empty_content_count"],
        "duplicate_profile_id": validation["duplicate_profile_id"],
        "json_validity_check": validation["json_valid"],
        "profile_id_continuity_check": validation[
            "profile_id_continuous"
        ],
        "validation": validation,
        "input_files_modified": False,
        "cde_cdi_split_performed": False,
        "label_extraction_performed": False,
        "triplet_generated": False,
    }
    write_report(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amazon", type=Path, default=DEFAULT_AMAZON)
    parser.add_argument(
        "--movielens", type=Path, default=DEFAULT_MOVIELENS
    )
    parser.add_argument("--dblp", type=Path, default=DEFAULT_DBLP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    candidate_paths = {
        "amazon": args.amazon,
        "movielens": args.movielens,
        "dblp": args.dblp,
    }
    missing = [
        str(path)
        for path in candidate_paths.values()
        if not path.is_file()
    ]
    if missing:
        raise SystemExit(f"candidate input files missing: {missing}")
    report = run(
        candidate_paths,
        args.output,
        args.report,
    )
    print(f"source counts: {report['source_counts']}")
    print(f"total profiles: {report['total_count']}")
    print("Profile all merge completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
