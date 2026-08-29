#!/usr/bin/env python3
"""Extract raw explicit label candidates from profile_all.json.

This stage does not perform CDE/CDI splitting, label cleaning, or triplet
generation. MovieLens tags are copied without filtering or deduplication.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, TextIO

from build_dblp_profile_candidate import JsonArrayStream


DEFAULT_INPUT = Path("data/profile/profile_all.json")
DEFAULT_OUTPUT = Path("data/profile/label_candidates.json")
DEFAULT_LABEL_POOL = Path("data/profile/label_pool_raw.json")
DEFAULT_REPORT = Path("logs/profile_label_extraction_report.json")
SOURCES = ("amazon", "movielens", "dblp")
EXPECTED_PROFILE_SCHEMA = {
    "profile_id",
    "source",
    "content",
    "metadata",
}


def amazon_candidates(
    metadata: Mapping[str, Any],
    profile_index: int,
) -> tuple[list[dict[str, Any]], bool]:
    if "rating" not in metadata:
        raise ValueError(
            f"Amazon profile {profile_index} metadata.rating is missing"
        )
    rating = metadata["rating"]
    if (
        isinstance(rating, bool)
        or not isinstance(rating, (int, float))
    ):
        return [], True
    numeric = float(rating)
    if numeric in {4.0, 5.0}:
        label = "positive"
    elif numeric in {1.0, 2.0}:
        label = "negative"
    elif numeric == 3.0:
        return [], False
    else:
        return [], True
    return [
        {
            "label": label,
            "source_field": "rating",
            "raw_value": rating,
        }
    ], False


def movielens_candidates(
    metadata: Mapping[str, Any],
    profile_index: int,
) -> list[dict[str, str]]:
    tags = metadata.get("tags")
    if not isinstance(tags, list):
        raise TypeError(
            f"MovieLens profile {profile_index} metadata.tags "
            "must be an array"
        )
    candidates: list[dict[str, str]] = []
    for tag_index, tag in enumerate(tags):
        if not isinstance(tag, str):
            raise TypeError(
                f"MovieLens profile {profile_index} tag "
                f"{tag_index} must be a string"
            )
        candidates.append(
            {"label": tag, "source_field": "tag"}
        )
    return candidates


def label_candidates_for_profile(
    source: str,
    metadata: Mapping[str, Any],
    profile_index: int,
) -> tuple[list[dict[str, Any]], bool]:
    if source == "amazon":
        return amazon_candidates(metadata, profile_index)
    if source == "movielens":
        return movielens_candidates(metadata, profile_index), False
    if source == "dblp":
        return [], False
    raise ValueError(
        f"profile {profile_index} has unsupported source {source!r}"
    )


def write_candidate(
    destination: TextIO,
    profile: Mapping[str, Any],
    candidates: list[dict[str, Any]],
    first_record: bool,
) -> bool:
    if not first_record:
        destination.write(",\n")
    output_record = {
        "profile_id": profile["profile_id"],
        "source": profile["source"],
        "content": profile["content"],
        "label_candidates": candidates,
    }
    destination.write("  ")
    json.dump(output_record, destination, ensure_ascii=False)
    return False


def extract(
    input_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.name}.tmp")
    source_counts: Counter[str] = Counter()
    source_profiles_with_label: Counter[str] = Counter()
    source_profiles_without_label: Counter[str] = Counter()
    label_candidate_counts: Counter[str] = Counter()
    amazon_pool: Counter[str] = Counter()
    movielens_pool: Counter[str] = Counter()
    invalid_amazon_rating_count = 0
    total_profiles = 0

    try:
        with (
            input_path.open("r", encoding="utf-8") as source_handle,
            temporary_output.open("w", encoding="utf-8") as destination,
        ):
            destination.write("[\n")
            first_record = True
            for total_profiles, profile in enumerate(
                JsonArrayStream(source_handle), start=1
            ):
                if not isinstance(profile, Mapping):
                    raise TypeError(
                        f"profile {total_profiles} must be an object"
                    )
                if set(profile) != EXPECTED_PROFILE_SCHEMA:
                    raise ValueError(
                        f"profile {total_profiles} has invalid schema"
                    )
                profile_id = profile["profile_id"]
                source = profile["source"]
                content = profile["content"]
                metadata = profile["metadata"]
                if not isinstance(profile_id, str) or not profile_id:
                    raise TypeError(
                        f"profile {total_profiles}.profile_id invalid"
                    )
                if not isinstance(source, str) or source not in SOURCES:
                    raise ValueError(
                        f"profile {total_profiles}.source invalid"
                    )
                if not isinstance(content, str):
                    raise TypeError(
                        f"profile {total_profiles}.content invalid"
                    )
                if not isinstance(metadata, Mapping):
                    raise TypeError(
                        f"profile {total_profiles}.metadata invalid"
                    )

                candidates, invalid_amazon_rating = (
                    label_candidates_for_profile(
                        source,
                        metadata,
                        total_profiles,
                    )
                )
                invalid_amazon_rating_count += int(
                    invalid_amazon_rating
                )
                source_counts[source] += 1
                label_candidate_counts[source] += len(candidates)
                if candidates:
                    source_profiles_with_label[source] += 1
                else:
                    source_profiles_without_label[source] += 1
                if source == "amazon":
                    for candidate in candidates:
                        amazon_pool[candidate["label"]] += 1
                elif source == "movielens":
                    for candidate in candidates:
                        movielens_pool[candidate["label"]] += 1

                first_record = write_candidate(
                    destination,
                    profile,
                    candidates,
                    first_record,
                )
            destination.write("\n]\n")
        temporary_output.replace(output_path)
    except BaseException:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    return {
        "total_profiles": total_profiles,
        "source_counts": {
            source: source_counts[source] for source in SOURCES
        },
        "profiles_with_label_by_source": {
            source: source_profiles_with_label[source]
            for source in SOURCES
        },
        "profiles_without_label_by_source": {
            source: source_profiles_without_label[source]
            for source in SOURCES
        },
        "label_candidate_counts": {
            source: label_candidate_counts[source]
            for source in SOURCES
        },
        "invalid_amazon_rating_count": invalid_amazon_rating_count,
        "amazon_pool": amazon_pool,
        "movielens_pool": movielens_pool,
    }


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


def validate_output(
    output_path: Path,
    expected_total: int,
) -> dict[str, Any]:
    count = 0
    source_counts: Counter[str] = Counter()
    profiles_with_label = 0
    profiles_without_label = 0
    label_candidate_count = 0
    duplicate_profile_id = 0
    profile_ids: set[str] = set()

    with output_path.open("r", encoding="utf-8") as source:
        for count, record in enumerate(JsonArrayStream(source), start=1):
            if not isinstance(record, Mapping):
                raise TypeError(f"output record {count} invalid")
            if set(record) != {
                "profile_id",
                "source",
                "content",
                "label_candidates",
            }:
                raise ValueError(
                    f"output record {count} has invalid schema"
                )
            if record["profile_id"] in profile_ids:
                duplicate_profile_id += 1
            profile_ids.add(record["profile_id"])
            source_counts[record["source"]] += 1
            if not isinstance(record["content"], str):
                raise TypeError(
                    f"output record {count}.content invalid"
                )
            candidates = record["label_candidates"]
            if not isinstance(candidates, list):
                raise TypeError(
                    f"output record {count}.label_candidates invalid"
                )
            label_candidate_count += len(candidates)
            if candidates:
                profiles_with_label += 1
            else:
                profiles_without_label += 1
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    raise TypeError(
                        f"output record {count} candidate invalid"
                    )
                if record["source"] == "amazon":
                    expected_fields = {
                        "label",
                        "source_field",
                        "raw_value",
                    }
                elif record["source"] == "movielens":
                    expected_fields = {"label", "source_field"}
                else:
                    raise ValueError(
                        f"DBLP output record {count} has a label"
                    )
                if set(candidate) != expected_fields:
                    raise ValueError(
                        f"output record {count} candidate schema invalid"
                    )

    if count != expected_total:
        raise ValueError(
            f"expected {expected_total} records, got {count}"
        )
    return {
        "json_valid": True,
        "record_count": count,
        "source_counts": {
            source: source_counts[source] for source in SOURCES
        },
        "profiles_with_label": profiles_with_label,
        "profiles_without_label": profiles_without_label,
        "label_candidate_count": label_candidate_count,
        "duplicate_profile_id": duplicate_profile_id,
        "schema_valid": True,
    }


def run(
    input_path: Path,
    output_path: Path,
    label_pool_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    input_stat_before = input_path.stat()
    statistics = extract(input_path, output_path)
    label_pool = {
        "amazon": {
            "positive": statistics["amazon_pool"]["positive"],
            "negative": statistics["amazon_pool"]["negative"],
        },
        "movielens": dict(
            sorted(statistics["movielens_pool"].items())
        ),
    }
    write_json(label_pool_path, label_pool)
    validation = validate_output(
        output_path, statistics["total_profiles"]
    )
    input_stat_after = input_path.stat()
    input_unchanged = (
        input_stat_before.st_size == input_stat_after.st_size
        and input_stat_before.st_mtime_ns == input_stat_after.st_mtime_ns
    )
    if not input_unchanged:
        raise RuntimeError("profile_all.json changed during extraction")
    if validation["source_counts"] != statistics["source_counts"]:
        raise ValueError("source count validation mismatch")

    profiles_with_label = sum(
        statistics["profiles_with_label_by_source"].values()
    )
    profiles_without_label = sum(
        statistics["profiles_without_label_by_source"].values()
    )
    report: dict[str, Any] = {
        "source_counts": statistics["source_counts"],
        "profiles_with_label": profiles_with_label,
        "profiles_without_label": profiles_without_label,
        "profiles_with_label_by_source": statistics[
            "profiles_with_label_by_source"
        ],
        "profiles_without_label_by_source": statistics[
            "profiles_without_label_by_source"
        ],
        "label_count_statistics": {
            "total_label_candidates": sum(
                statistics["label_candidate_counts"].values()
            ),
            "by_source": statistics["label_candidate_counts"],
            "amazon_unique_labels": len(label_pool["amazon"]),
            "movielens_unique_labels": len(label_pool["movielens"]),
        },
        "invalid_amazon_rating_count": statistics[
            "invalid_amazon_rating_count"
        ],
        "json_validity_check": validation["json_valid"],
        "validation": validation,
        "input_modified": False,
        "cde_cdi_split_performed": False,
        "triplet_generated": False,
        "tags_cleaned": False,
        "labels_deleted": False,
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--label-pool", type=Path, default=DEFAULT_LABEL_POOL
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.is_file():
        raise SystemExit(f"profile_all.json not found: {args.input}")
    report = run(
        args.input,
        args.output,
        args.label_pool,
        args.report,
    )
    print(f"source counts: {report['source_counts']}")
    print(
        "profiles with labels: "
        f"{report['profiles_with_label']}"
    )
    print(
        "profiles without labels: "
        f"{report['profiles_without_label']}"
    )
    print(
        "label statistics: "
        f"{report['label_count_statistics']}"
    )
    print("Profile label extraction completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
