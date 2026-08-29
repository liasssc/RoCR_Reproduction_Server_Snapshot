#!/usr/bin/env python3
"""Build DBLP RoCR v2 profile candidates from the fixed sampled JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


DEFAULT_INPUT = Path("data/profile_candidate/dblp_sampled.json")
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/dblp_profile_candidate.json"
)
DEFAULT_REPORT = Path(
    "logs/dblp_profile_candidate_v2_report.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, Mapping)):
        return len(value) == 0
    return False


def text_value(value: Any, field: str, index: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"record {index}.{field} must be a string or null")
    return value


def keywords_text(value: Any, index: int) -> str:
    if is_missing(value):
        return "None"
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        if not all(
            item is None or isinstance(item, (str, int, float, bool))
            for item in value
        ):
            raise TypeError(
                f"record {index}.keywords contains nested values"
            )
        return ", ".join(
            "" if item is None else str(item)
            for item in value
        )
    raise TypeError(
        f"record {index}.keywords must be a string, array, or null"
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


def build(
    input_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    input_hash_before = sha256(input_path)
    with input_path.open("r", encoding="utf-8") as source:
        sampled = json.load(source)
    if not isinstance(sampled, list):
        raise TypeError("sampled DBLP input root must be a JSON array")

    profiles: list[dict[str, Any]] = []
    title_missing_count = 0
    abstract_missing_count = 0
    keywords_missing_count = 0
    empty_content_count = 0
    metadata_incomplete_count = 0

    for index, record in enumerate(sampled, start=1):
        if not isinstance(record, dict):
            raise TypeError(f"record {index} must be an object")
        required = {"id", "title", "abstract", "keywords", "venue", "year"}
        absent = required - set(record)
        if absent:
            raise ValueError(
                f"record {index} is missing required fields: {sorted(absent)}"
            )

        title = record["title"]
        abstract = record["abstract"]
        keywords = record["keywords"]
        title_missing_count += int(is_missing(title))
        abstract_missing_count += int(is_missing(abstract))
        keywords_missing_count += int(is_missing(keywords))

        content = (
            f"Title:\n{text_value(title, 'title', index)}\n\n"
            f"Abstract:\n{text_value(abstract, 'abstract', index)}\n\n"
            f"Keywords:\n{keywords_text(keywords, index)}"
        )
        empty_content_count += int(not content.strip())
        metadata: dict[str, Any] = {
            "object_type": "paper",
            "source_id": record["id"],
            "attributes": {
                "venue": record["venue"],
                "year": record["year"],
                "keywords": keywords,
            },
        }
        if "doc_type" in record:
            metadata["doc_type"] = record["doc_type"]
        if (
            metadata.get("object_type") != "paper"
            or "source_id" not in metadata
            or not isinstance(metadata.get("attributes"), dict)
            or set(metadata["attributes"]) != {
                "venue",
                "year",
                "keywords",
            }
        ):
            metadata_incomplete_count += 1
        profiles.append(
            {
                "source": "dblp",
                "content": content,
                "metadata": metadata,
            }
        )

    write_json(output_path, profiles)
    with output_path.open("r", encoding="utf-8") as source:
        parsed_output = json.load(source)
    json_valid = isinstance(parsed_output, list) and (
        len(parsed_output) == len(profiles)
    )
    input_hash_after = sha256(input_path)
    report = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "input_count": len(sampled),
        "output_count": len(profiles),
        "empty_content_count": empty_content_count,
        "title_missing_count": title_missing_count,
        "abstract_missing_count": abstract_missing_count,
        "keywords_missing_count": keywords_missing_count,
        "json_valid": json_valid,
        "metadata_validation": {
            "required_fields": [
                "object_type",
                "source_id",
                "attributes.venue",
                "attributes.year",
                "attributes.keywords",
            ],
            "incomplete_metadata_count": metadata_incomplete_count,
            "all_metadata_complete": metadata_incomplete_count == 0,
        },
        "input_sha256_before": input_hash_before,
        "input_sha256_after": input_hash_after,
        "input_hash_unchanged": input_hash_before == input_hash_after,
        "raw_dblp_archive_read": False,
        "old_dblp_profile_read": False,
        "profile_id_generated": False,
        "label_generated": False,
        "label_pool_generated": False,
        "cde_cdi_generated": False,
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
        raise SystemExit(f"sampled DBLP input not found: {args.input}")
    report = build(args.input, args.output, args.report)
    print("DBLP RoCR v2 profile candidate construction completed")
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(f"Input records: {report['input_count']}")
    print(f"Output records: {report['output_count']}")
    print(f"JSON valid: {report['json_valid']}")
    print(f"Input hash unchanged: {report['input_hash_unchanged']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
