#!/usr/bin/env python3
"""Finalize the normalized MovieLens CDE preference-label pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path(
    "data/profile_candidate/movielens_cde_label_candidates.json"
)
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/movielens_cde_label_pool.json"
)
DEFAULT_REPORT = Path(
    "logs/movielens_cde_label_pool_report.json"
)

ASPECT_TERMS = {
    "acting",
    "actor",
    "actors",
    "adaptation",
    "cast",
    "casting",
    "cgi",
    "character",
    "characters",
    "cinematography",
    "concept",
    "costume",
    "costumes",
    "dialog",
    "dialogs",
    "dialogue",
    "dialogues",
    "direction",
    "editing",
    "effect",
    "effects",
    "ending",
    "endings",
    "execution",
    "humor",
    "joke",
    "jokes",
    "music",
    "pace",
    "pacing",
    "performance",
    "performances",
    "photography",
    "plot",
    "premise",
    "screenplay",
    "script",
    "science",
    "sequel",
    "sound",
    "soundtrack",
    "story",
    "storyline",
    "storytelling",
    "visual",
    "visuals",
    "writing",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_evaluation_aspect(normalized_label: str) -> bool:
    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+", normalized_label.casefold())
        if token
    }
    return bool(tokens & ASPECT_TERMS)


def label_usage(record: dict[str, Any]) -> str | None:
    category = record["category"]
    decision = record["decision"]
    if decision == "remove":
        return None
    if category == "weak_preference_response":
        if decision != "keep_weak":
            raise ValueError("weak preference record has invalid decision")
        return "weak_evaluation"
    if category == "preference_response":
        if decision != "keep_strong":
            raise ValueError("preference response has invalid decision")
        if is_evaluation_aspect(record["normalized_label"]):
            return "evaluation_aspect"
        return "strong_preference"
    raise ValueError(
        f"kept record has unsupported category {category!r}"
    )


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


def finalize(
    input_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    input_hash_before = sha256(input_path)
    with input_path.open("r", encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list):
        raise TypeError("input root must be a JSON array")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    input_kept_count = 0
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise TypeError(f"record {index} must be an object")
        required = {
            "label",
            "normalized_label",
            "occurrence_count",
            "movie_profile_count",
            "category",
            "decision",
            "reason",
        }
        if set(record) != required:
            raise ValueError(f"record {index} has invalid schema")
        usage = label_usage(record)
        if usage is None:
            continue
        if not isinstance(record["normalized_label"], str) or not record[
            "normalized_label"
        ]:
            raise ValueError(f"record {index} has invalid normalized_label")
        if not isinstance(record["occurrence_count"], int):
            raise TypeError(f"record {index} occurrence_count invalid")
        if not isinstance(record["movie_profile_count"], int):
            raise TypeError(f"record {index} movie_profile_count invalid")
        enriched = dict(record)
        enriched["_label_usage"] = usage
        groups[record["normalized_label"]].append(enriched)
        input_kept_count += 1

    pool: list[dict[str, Any]] = []
    usage_counts: Counter[str] = Counter()
    mixed_usage_groups: list[dict[str, Any]] = []
    for normalized, variants in groups.items():
        variants.sort(
            key=lambda item: (
                -item["occurrence_count"],
                item["label"].casefold(),
                item["label"],
            )
        )
        usages = {item["_label_usage"] for item in variants}
        # Strong/evaluation classifications take precedence over weak ones
        # when explicit synonym normalization joins variants.
        if "evaluation_aspect" in usages:
            usage = "evaluation_aspect"
        elif "strong_preference" in usages:
            usage = "strong_preference"
        else:
            usage = "weak_evaluation"
        if len(usages) > 1:
            mixed_usage_groups.append(
                {
                    "normalized_label": normalized,
                    "usages": sorted(usages),
                    "resolved_usage": usage,
                }
            )
        pool.append(
            {
                "label": variants[0]["label"],
                "normalized_label": normalized,
                "label_usage": usage,
                "occurrence_count": sum(
                    item["occurrence_count"] for item in variants
                ),
                "movie_profile_count": sum(
                    item["movie_profile_count"] for item in variants
                ),
            }
        )
        usage_counts[usage] += 1

    pool.sort(
        key=lambda item: (
            -item["occurrence_count"],
            item["normalized_label"],
        )
    )
    write_json(output_path, pool)
    input_hash_after = sha256(input_path)
    report = {
        "input_candidate_count": len(records),
        "input_kept_candidate_count": input_kept_count,
        "total_label_count": len(pool),
        "strong_preference_count": usage_counts["strong_preference"],
        "evaluation_aspect_count": usage_counts["evaluation_aspect"],
        "weak_evaluation_count": usage_counts["weak_evaluation"],
        "removed_input_candidate_count": len(records) - input_kept_count,
        "normalized_variants_merged": input_kept_count - len(pool),
        "top_50_labels": pool[:50],
        "normalization": {
            "group_key": "normalized_label",
            "representative_label_rule": (
                "highest occurrence_count, then case-insensitive lexical order"
            ),
            "count_aggregation": (
                "occurrence_count and movie_profile_count are summed across "
                "normalized variants"
            ),
            "mixed_usage_group_count": len(mixed_usage_groups),
            "mixed_usage_groups": mixed_usage_groups,
        },
        "input_sha256_before": input_hash_before,
        "input_sha256_after": input_hash_after,
        "input_hash_unchanged": input_hash_before == input_hash_after,
        "json_valid": True,
        "profile_generated": False,
        "cde_cdi_generated": False,
        "triplet_generated": False,
        "training_data_generated": False,
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.is_file():
        raise SystemExit(f"input file not found: {args.input}")
    report = finalize(args.input, args.output, args.report)
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(f"Total labels: {report['total_label_count']}")
    print(
        "Usage counts: "
        f"strong={report['strong_preference_count']}, "
        f"aspect={report['evaluation_aspect_count']}, "
        f"weak={report['weak_evaluation_count']}"
    )
    print(f"JSON valid: {report['json_valid']}")
    print(f"Input hash unchanged: {report['input_hash_unchanged']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
