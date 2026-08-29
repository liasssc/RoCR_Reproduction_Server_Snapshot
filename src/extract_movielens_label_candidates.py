#!/usr/bin/env python3
"""Extract raw MovieLens label candidates from RoCR v2 profile_all."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, TextIO

from build_dblp_profile_candidate import JsonArrayStream


DEFAULT_INPUT = Path("data/profile/profile_all.json")
DEFAULT_OUTPUT = Path(
    "data/labels/movielens_label_candidates.json"
)
DEFAULT_REPORT = Path(
    "logs/movielens_label_candidate_extraction_report.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_record(
    destination: TextIO,
    record: Mapping[str, Any],
    first: bool,
) -> bool:
    if not first:
        destination.write(",\n")
    destination.write("  ")
    json.dump(record, destination, ensure_ascii=False)
    return False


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


def extract(
    input_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    input_hash_before = sha256(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")

    movielens_count = 0
    with_tag_count = 0
    without_tag_count = 0
    raw_tag_count = 0
    empty_tag_count = 0
    unique_tags: set[str] = set()

    try:
        with (
            input_path.open("r", encoding="utf-8") as source,
            temporary.open("w", encoding="utf-8") as destination,
        ):
            destination.write("[\n")
            first = True
            for input_index, profile in enumerate(
                JsonArrayStream(source), start=1
            ):
                if not isinstance(profile, Mapping):
                    raise TypeError(
                        f"profile {input_index} must be an object"
                    )
                if profile.get("source") != "movielens":
                    continue
                profile_id = profile.get("profile_id")
                content = profile.get("content")
                metadata = profile.get("metadata")
                if not isinstance(profile_id, str) or not profile_id:
                    raise ValueError(
                        f"profile {input_index} profile_id invalid"
                    )
                if not isinstance(content, str):
                    raise TypeError(
                        f"profile {input_index} content invalid"
                    )
                if not isinstance(metadata, Mapping):
                    raise TypeError(
                        f"profile {input_index} metadata invalid"
                    )
                raw_tags = metadata.get("raw_tags")
                if not isinstance(raw_tags, list):
                    raise TypeError(
                        f"profile {input_index} metadata.raw_tags "
                        "must be an array"
                    )

                candidates: list[dict[str, str]] = []
                for tag_index, tag in enumerate(raw_tags):
                    if not isinstance(tag, str):
                        raise TypeError(
                            f"profile {input_index} raw tag "
                            f"{tag_index} must be a string"
                        )
                    candidates.append({"raw_label": tag})
                    raw_tag_count += 1
                    unique_tags.add(tag)
                    empty_tag_count += int(tag.strip() == "")

                movielens_count += 1
                if raw_tags:
                    with_tag_count += 1
                else:
                    without_tag_count += 1
                first = write_record(
                    destination,
                    {
                        "profile_id": profile_id,
                        "source": "movielens",
                        "content": content,
                        "candidate_labels": candidates,
                    },
                    first,
                )
            destination.write("\n]\n")
        temporary.replace(output_path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise

    # Parse the completed output for a real JSON validity and count check.
    with output_path.open("r", encoding="utf-8") as source:
        parsed_output = json.load(source)
    json_valid = (
        isinstance(parsed_output, list)
        and len(parsed_output) == movielens_count
    )
    input_hash_after = sha256(input_path)
    report = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "movielens_profile_count": movielens_count,
        "profiles_with_tags": with_tag_count,
        "profiles_without_tags": without_tag_count,
        "raw_tag_count": raw_tag_count,
        "unique_tag_count": len(unique_tags),
        "empty_tag_count": empty_tag_count,
        "json_valid": json_valid,
        "profile_all_sha256_before": input_hash_before,
        "profile_all_sha256_after": input_hash_after,
        "profile_all_hash_unchanged": (
            input_hash_before == input_hash_after
        ),
        "label_source_path": "metadata.raw_tags",
        "label_classification_performed": False,
        "label_cleaning_performed": False,
        "positive_negative_generated": False,
        "triplet_generated": False,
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
        raise SystemExit(f"profile_all not found: {args.input}")
    report = extract(args.input, args.output, args.report)
    print("MovieLens CDE label candidate extraction completed")
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(
        f"MovieLens profiles: {report['movielens_profile_count']}"
    )
    print(f"Raw tags: {report['raw_tag_count']}")
    print(f"Unique tags: {report['unique_tag_count']}")
    print(f"JSON valid: {report['json_valid']}")
    print(
        "profile_all hash unchanged: "
        f"{report['profile_all_hash_unchanged']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
