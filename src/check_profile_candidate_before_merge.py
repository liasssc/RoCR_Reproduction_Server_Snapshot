#!/usr/bin/env python3
"""Read-only merge-readiness check for three profile candidate files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping


DEFAULT_AMAZON = Path(
    "data/profile_candidate/amazon_profile_candidate.json"
)
DEFAULT_MOVIELENS = Path(
    "data/profile_candidate/movielens_profile_candidate.json"
)
DEFAULT_DBLP = Path(
    "data/profile_candidate/dblp_profile_sampled.json"
)
DEFAULT_REPORT = Path(
    "logs/profile_candidate_merge_check_report.json"
)
EXPECTED_SCHEMA = {
    "profile_id",
    "content",
    "source",
    "metadata",
}
EXPECTED_SOURCES = {
    "amazon": "amazon",
    "movielens": "movielens",
    "dblp": "dblp",
}
EXPECTED_ID_PREFIXES = {
    "amazon": "amazon_",
    "movielens": "movielens_",
    "dblp": "dblp_",
}


def json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def schema_key(value: Mapping[str, Any]) -> str:
    return "|".join(sorted(str(key) for key in value))


def analyze_file(
    dataset_name: str,
    path: Path,
) -> tuple[dict[str, Any], set[str]]:
    with path.open("r", encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list):
        raise TypeError(f"{path}: JSON root must be an array")

    schema_distribution: Counter[str] = Counter()
    source_distribution: Counter[str] = Counter()
    metadata_type_distribution: Counter[str] = Counter()
    metadata_schema_distribution: Counter[str] = Counter()
    metadata_field_types: dict[str, Counter[str]] = {}
    profile_ids: set[str] = set()
    duplicate_profile_id_count = 0
    empty_content_count = 0
    invalid_schema_count = 0
    invalid_profile_id_count = 0
    invalid_content_type_count = 0
    invalid_metadata_type_count = 0
    expected_prefix_count = 0

    for index, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise TypeError(f"{path}: record {index} must be an object")
        schema_distribution[schema_key(record)] += 1
        if set(record) != EXPECTED_SCHEMA:
            invalid_schema_count += 1

        profile_id = record.get("profile_id")
        if not isinstance(profile_id, str) or not profile_id:
            invalid_profile_id_count += 1
        else:
            if profile_id in profile_ids:
                duplicate_profile_id_count += 1
            profile_ids.add(profile_id)
            if profile_id.startswith(EXPECTED_ID_PREFIXES[dataset_name]):
                expected_prefix_count += 1

        content = record.get("content")
        if not isinstance(content, str):
            invalid_content_type_count += 1
        elif content == "":
            empty_content_count += 1

        source_value = record.get("source")
        source_distribution[json.dumps(
            source_value, ensure_ascii=False
        )] += 1

        metadata = record.get("metadata")
        metadata_type_distribution[json_type(metadata)] += 1
        if not isinstance(metadata, Mapping):
            invalid_metadata_type_count += 1
            continue
        metadata_schema_distribution[schema_key(metadata)] += 1
        for raw_field, value in metadata.items():
            field = str(raw_field)
            metadata_field_types.setdefault(field, Counter())[
                json_type(value)
            ] += 1

    count = len(records)
    expected_source_json = json.dumps(
        EXPECTED_SOURCES[dataset_name], ensure_ascii=False
    )
    expected_source_count = source_distribution[expected_source_json]
    report = {
        "path": str(path),
        "record_count": count,
        "json_valid": True,
        "schema_fields_expected": sorted(EXPECTED_SCHEMA),
        "schema_distribution": dict(
            sorted(schema_distribution.items())
        ),
        "invalid_schema_count": invalid_schema_count,
        "empty_content_count": empty_content_count,
        "invalid_content_type_count": invalid_content_type_count,
        "source_distribution": dict(
            sorted(source_distribution.items())
        ),
        "expected_source": EXPECTED_SOURCES[dataset_name],
        "expected_source_count": expected_source_count,
        "unexpected_source_count": count - expected_source_count,
        "metadata_type_distribution": dict(
            sorted(metadata_type_distribution.items())
        ),
        "metadata_schema_distribution": dict(
            sorted(metadata_schema_distribution.items())
        ),
        "metadata_field_types": {
            field: dict(sorted(types.items()))
            for field, types in sorted(metadata_field_types.items())
        },
        "invalid_metadata_type_count": invalid_metadata_type_count,
        "profile_id_check": {
            "total_profile_ids": len(profile_ids),
            "duplicate_count": duplicate_profile_id_count,
            "invalid_count": invalid_profile_id_count,
            "expected_prefix": EXPECTED_ID_PREFIXES[dataset_name],
            "expected_prefix_count": expected_prefix_count,
            "unexpected_prefix_count": count - expected_prefix_count,
        },
    }
    return report, profile_ids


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
    report_path: Path,
) -> dict[str, Any]:
    file_reports: dict[str, dict[str, Any]] = {}
    id_sets: dict[str, set[str]] = {}
    for dataset_name, path in candidate_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"candidate file not found: {path}")
        file_report, profile_ids = analyze_file(dataset_name, path)
        file_reports[dataset_name] = file_report
        id_sets[dataset_name] = profile_ids

    pairwise_conflicts: dict[str, dict[str, Any]] = {}
    total_conflict_ids: set[str] = set()
    names = list(candidate_paths)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            conflicts = id_sets[left_name] & id_sets[right_name]
            total_conflict_ids.update(conflicts)
            pairwise_conflicts[f"{left_name}_vs_{right_name}"] = {
                "conflict_count": len(conflicts),
                "examples": sorted(conflicts)[:20],
            }

    failed_conditions: list[str] = []
    for dataset_name, file_report in file_reports.items():
        checks = {
            "invalid schema": file_report["invalid_schema_count"],
            "empty content": file_report["empty_content_count"],
            "invalid content type": file_report[
                "invalid_content_type_count"
            ],
            "unexpected source": file_report[
                "unexpected_source_count"
            ],
            "invalid metadata type": file_report[
                "invalid_metadata_type_count"
            ],
            "duplicate profile_id": file_report[
                "profile_id_check"
            ]["duplicate_count"],
            "invalid profile_id": file_report[
                "profile_id_check"
            ]["invalid_count"],
            "unexpected profile_id prefix": file_report[
                "profile_id_check"
            ]["unexpected_prefix_count"],
        }
        for check_name, count in checks.items():
            if count:
                failed_conditions.append(
                    f"{dataset_name}: {check_name} count={count}"
                )
    if total_conflict_ids:
        failed_conditions.append(
            f"cross-file profile_id conflicts={len(total_conflict_ids)}"
        )

    merge_safe = not failed_conditions
    report: dict[str, Any] = {
        "candidate_files": file_reports,
        "profile_id_cross_file_check": {
            "pairwise": pairwise_conflicts,
            "total_unique_conflicting_ids": len(total_conflict_ids),
            "passed": len(total_conflict_ids) == 0,
        },
        "merge_recommendation": {
            "safe_to_merge": merge_safe,
            "reason": (
                "All candidate files passed schema, content, source, "
                "metadata, and profile_id checks."
                if merge_safe
                else "Merge is not recommended until failed conditions "
                "are resolved."
            ),
            "failed_conditions": failed_conditions,
        },
        "input_files_modified": False,
        "profile_all_generated": False,
        "profile_ids_renumbered": False,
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
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run(
        {
            "amazon": args.amazon,
            "movielens": args.movielens,
            "dblp": args.dblp,
        },
        args.report,
    )
    for dataset_name, file_report in report["candidate_files"].items():
        print(
            f"{dataset_name}: records={file_report['record_count']}, "
            f"empty_content={file_report['empty_content_count']}, "
            f"duplicate_ids="
            f"{file_report['profile_id_check']['duplicate_count']}"
        )
    print(
        "safe to merge: "
        f"{report['merge_recommendation']['safe_to_merge']}"
    )
    print("Profile candidate merge check completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
