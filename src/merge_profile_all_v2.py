#!/usr/bin/env python3
"""Merge and deterministically shuffle RoCR v2 profile candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_MOVIELENS = Path(
    "data/profile_candidate/movielens_profile_candidate.json"
)
DEFAULT_DBLP = Path(
    "data/profile_candidate/dblp_profile_candidate.json"
)
DEFAULT_OUTPUT = Path("data/profile/profile_all.json")
DEFAULT_REPORT = Path("logs/profile_all_v2_merge_report.json")
RANDOM_SEED = 20260805


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidates(path: Path, expected_source: str) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list):
        raise TypeError(f"{path} root must be a JSON array")
    validated: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise TypeError(f"{path} record {index} must be an object")
        if set(record) != {"source", "content", "metadata"}:
            raise ValueError(f"{path} record {index} has invalid schema")
        if record["source"] != expected_source:
            raise ValueError(
                f"{path} record {index} source must be {expected_source}"
            )
        if not isinstance(record["content"], str):
            raise TypeError(f"{path} record {index} content invalid")
        if not isinstance(record["metadata"], dict):
            raise TypeError(f"{path} record {index} metadata invalid")

        metadata = dict(record["metadata"])
        if expected_source == "movielens":
            movie_id = metadata.get("movie_id")
            if movie_id is None:
                raise ValueError(
                    f"{path} record {index} metadata.movie_id missing"
                )
            if "source_id" in metadata and metadata["source_id"] != movie_id:
                raise ValueError(
                    f"{path} record {index} has conflicting source_id"
                )
            metadata["source_id"] = movie_id
        elif "source_id" not in metadata:
            raise ValueError(
                f"{path} record {index} metadata.source_id missing"
            )
        validated.append(
            {
                "source": record["source"],
                "content": record["content"],
                "metadata": metadata,
            }
        )
    return validated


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


def merge(
    movielens_path: Path,
    dblp_path: Path,
    output_path: Path,
    report_path: Path,
    seed: int,
) -> dict[str, Any]:
    input_paths = (movielens_path, dblp_path)
    hashes_before = {
        str(path): sha256(path)
        for path in input_paths
    }
    movielens = load_candidates(movielens_path, "movielens")
    dblp = load_candidates(dblp_path, "dblp")
    combined = movielens + dblp
    random.Random(seed).shuffle(combined)

    output = [
        {
            "profile_id": f"profile_{index:06d}",
            "source": record["source"],
            "content": record["content"],
            "metadata": record["metadata"],
        }
        for index, record in enumerate(combined, start=1)
    ]
    write_json(output_path, output)

    with output_path.open("r", encoding="utf-8") as source:
        parsed_output = json.load(source)
    ids = [record["profile_id"] for record in parsed_output]
    source_distribution = Counter(
        record["source"] for record in parsed_output
    )
    hashes_after = {
        str(path): sha256(path)
        for path in input_paths
    }
    empty_content_count = sum(
        not record["content"].strip()
        for record in parsed_output
    )
    report = {
        "movielens_count": len(movielens),
        "dblp_count": len(dblp),
        "total_count": len(parsed_output),
        "random_seed": seed,
        "merge_order": (
            "concatenate MovieLens then DBLP, shuffle full combined list, "
            "then assign profile_id"
        ),
        "profile_id_range": {
            "first": ids[0] if ids else None,
            "last": ids[-1] if ids else None,
        },
        "source_distribution": dict(sorted(source_distribution.items())),
        "empty_content_count": empty_content_count,
        "duplicate_profile_id_count": len(ids) - len(set(ids)),
        "profile_id_continuous": all(
            profile_id == f"profile_{index:06d}"
            for index, profile_id in enumerate(ids, start=1)
        ),
        "json_valid": (
            isinstance(parsed_output, list)
            and len(parsed_output) == len(combined)
        ),
        "input_hashes_before": hashes_before,
        "input_hashes_after": hashes_after,
        "input_hashes_unchanged": hashes_before == hashes_after,
        "original_source_id_preserved_in_metadata": all(
            "source_id" in record["metadata"]
            for record in parsed_output
        ),
        "label_generated": False,
        "label_pool_generated": False,
        "cde_cdi_generated": False,
        "triplet_generated": False,
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--movielens", type=Path, default=DEFAULT_MOVIELENS
    )
    parser.add_argument("--dblp", type=Path, default=DEFAULT_DBLP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for path in (args.movielens, args.dblp):
        if not path.is_file():
            raise SystemExit(f"input candidate not found: {path}")
    report = merge(
        args.movielens,
        args.dblp,
        args.output,
        args.report,
        args.seed,
    )
    print("RoCR v2 profile_all merge completed")
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(f"Total profiles: {report['total_count']}")
    print(f"Source distribution: {report['source_distribution']}")
    print(f"JSON valid: {report['json_valid']}")
    print(
        "Input hashes unchanged: "
        f"{report['input_hashes_unchanged']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
