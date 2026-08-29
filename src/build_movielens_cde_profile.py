#!/usr/bin/env python3
"""Build MovieLens CDE profiles using only approved original MovieLens tags."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from refine_movielens_cde_labels import normalized_label


DEFAULT_PROFILE_INPUT = Path(
    "data/profile_candidate/movielens_profile_candidate.json"
)
DEFAULT_LABEL_POOL = Path(
    "data/profile_candidate/movielens_cde_label_pool.json"
)
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/movielens_cde_profile.json"
)
DEFAULT_REPORT = Path("logs/movielens_cde_profile_report.json")
SAMPLE_SEED = 20260805


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def load_pool(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list):
        raise TypeError("label pool root must be a JSON array")
    pool: set[str] = set()
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise TypeError(f"label pool record {index} must be an object")
        normalized = record.get("normalized_label")
        if not isinstance(normalized, str) or not normalized:
            raise ValueError(
                f"label pool record {index} has invalid normalized_label"
            )
        if normalized in pool:
            raise ValueError(
                f"duplicate normalized_label in pool: {normalized!r}"
            )
        pool.add(normalized)
    return pool


def build(
    profile_input: Path,
    label_pool_path: Path,
    output_path: Path,
    report_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    hashes_before = {
        str(profile_input): sha256(profile_input),
        str(label_pool_path): sha256(label_pool_path),
    }
    pool = load_pool(label_pool_path)
    with profile_input.open("r", encoding="utf-8") as source:
        profiles = json.load(source)
    if not isinstance(profiles, list):
        raise TypeError("profile input root must be a JSON array")

    output: list[dict[str, Any]] = []
    profile_ids: set[str] = set()
    label_counts: Counter[str] = Counter()
    total_original_tags = 0
    matched_raw_tag_occurrences = 0
    total_label_associations = 0

    for index, profile in enumerate(profiles, start=1):
        if not isinstance(profile, dict):
            raise TypeError(f"profile {index} must be an object")
        profile_id = profile.get("profile_id")
        source_name = profile.get("source")
        content = profile.get("content")
        metadata = profile.get("metadata")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError(f"profile {index} has invalid profile_id")
        if source_name != "movielens":
            raise ValueError(f"profile {index} source is not movielens")
        if not isinstance(content, str) or not content:
            raise ValueError(f"profile {index} has invalid content")
        if not isinstance(metadata, dict):
            raise TypeError(f"profile {index} metadata must be an object")
        tags = metadata.get("tags")
        if not isinstance(tags, list):
            raise TypeError(f"profile {index} metadata.tags must be an array")

        total_original_tags += len(tags)
        matched_by_normalized: dict[str, str] = {}
        for tag_index, tag in enumerate(tags):
            if not isinstance(tag, str):
                raise TypeError(
                    f"profile {index} tag {tag_index} must be a string"
                )
            normalized = normalized_label(tag)
            if normalized not in pool:
                continue
            matched_raw_tag_occurrences += 1
            # Retain the first original spelling for each approved normalized
            # label in a movie profile.
            matched_by_normalized.setdefault(normalized, tag)

        if not matched_by_normalized:
            continue
        labels = [
            {"label": tag, "normalized_label": normalized}
            for normalized, tag in matched_by_normalized.items()
        ]
        for label in labels:
            label_counts[label["normalized_label"]] += 1
        total_label_associations += len(labels)
        if profile_id in profile_ids:
            raise ValueError(f"duplicate output profile_id: {profile_id}")
        profile_ids.add(profile_id)
        output.append(
            {
                "profile_id": profile_id,
                "source": "movielens",
                "content": content,
                "labels": labels,
                "metadata": {
                    "original_tag_count": len(tags),
                    "matched_label_count": len(labels),
                },
            }
        )

    write_json(output_path, output)
    hashes_after = {
        str(profile_input): sha256(profile_input),
        str(label_pool_path): sha256(label_pool_path),
    }
    invalid_normalized = sorted(
        {
            label["normalized_label"]
            for profile in output
            for label in profile["labels"]
            if label["normalized_label"] not in pool
        }
    )
    report = {
        "input_profile_count": len(profiles),
        "output_profile_count": len(output),
        "removed_no_label_profile_count": len(profiles) - len(output),
        "total_label_association_count": total_label_associations,
        "average_labels_per_profile": (
            total_label_associations / len(output) if output else 0.0
        ),
        "label_coverage_rate": (
            matched_raw_tag_occurrences / total_original_tags
            if total_original_tags
            else 0.0
        ),
        "profile_coverage_rate": (
            len(output) / len(profiles) if profiles else 0.0
        ),
        "total_original_tag_occurrences": total_original_tags,
        "matched_raw_tag_occurrences": matched_raw_tag_occurrences,
        "top_50_labels": [
            {
                "normalized_label": label,
                "profile_association_count": count,
            }
            for label, count in label_counts.most_common(50)
        ],
        "validation": {
            "json_valid": True,
            "duplicate_profile_id_count": len(output) - len(profile_ids),
            "all_normalized_labels_in_pool": not invalid_normalized,
            "invalid_normalized_labels": invalid_normalized,
            "input_hashes_before": hashes_before,
            "input_hashes_after": hashes_after,
            "input_hashes_unchanged": hashes_before == hashes_after,
        },
        "matching_policy": {
            "label_source": "MovieLens metadata.tags only",
            "title_or_genre_inference": False,
            "llm_generated_labels": False,
            "per_profile_duplicate_policy": (
                "deduplicate by normalized_label and keep the first "
                "matching original tag spelling"
            ),
        },
        "triplet_generated": False,
    }
    write_json(report_path, report)

    rng = random.Random(SAMPLE_SEED)
    samples = rng.sample(output, min(5, len(output)))
    return report, samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile-input", type=Path, default=DEFAULT_PROFILE_INPUT
    )
    parser.add_argument(
        "--label-pool", type=Path, default=DEFAULT_LABEL_POOL
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for path in (args.profile_input, args.label_pool):
        if not path.is_file():
            raise SystemExit(f"input file not found: {path}")
    report, samples = build(
        args.profile_input,
        args.label_pool,
        args.output,
        args.report,
    )
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Random 5 complete CDE profile samples:")
    print(json.dumps(samples, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
