#!/usr/bin/env python3
"""Randomly sample normalized profile candidates without replacement.

Each large input is streamed twice: once to count records and once to select
the sampled indices. Profile IDs and content are copied verbatim.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Mapping, TextIO

from build_movielens_profile_candidate import JsonArrayStream


DEFAULT_INPUT_DIR = Path("data/profile_candidate/normalized")
DEFAULT_OUTPUT_DIR = Path("data/profile_candidate/sampled")
DEFAULT_REPORT = Path("logs/profile_candidate_sampling_report.json")
RANDOM_SEED = 20260804
INPUT_FIELDS = {"profile_id", "content"}
DATASETS = {
    "citation": {
        "input": "citation_normalized.json",
        "output": "citation_sampled.json",
        "sample_size": 40000,
    },
    "dblp": {
        "input": "dblp_normalized.json",
        "output": "dblp_sampled.json",
        "sample_size": 40000,
    },
    "movielens": {
        "input": "movielens_normalized.json",
        "output": "movielens_sampled.json",
        "sample_size": 20000,
    },
}


def count_records(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for _ in JsonArrayStream(handle):
            count += 1
    return count


def validate_record(
    record: Any,
    path: Path,
    index: int,
) -> tuple[str, str]:
    if not isinstance(record, Mapping):
        raise TypeError(f"{path}: record {index} must be an object")
    if set(record) != INPUT_FIELDS:
        raise ValueError(
            f"{path}: record {index} must contain exactly "
            "profile_id/content"
        )
    profile_id = record["profile_id"]
    content = record["content"]
    if not isinstance(profile_id, str) or not profile_id:
        raise TypeError(
            f"{path}: record {index}.profile_id "
            "must be a non-empty string"
        )
    if not isinstance(content, str):
        raise TypeError(
            f"{path}: record {index}.content must be a string"
        )
    return profile_id, content


def write_output_record(
    handle: TextIO,
    record: Mapping[str, str],
    first: bool,
) -> None:
    if not first:
        handle.write(",\n")
    handle.write("  ")
    json.dump(record, handle, ensure_ascii=False)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary_path.replace(path)
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def sample_one(
    input_path: Path,
    output_path: Path,
    input_size: int,
    sample_size: int,
    rng: random.Random,
) -> dict[str, Any]:
    if sample_size > input_size:
        raise ValueError(
            f"{input_path}: sample size {sample_size} exceeds "
            f"input size {input_size}"
        )

    sampled_indices = set(rng.sample(range(input_size), sample_size))
    output_size = 0
    empty_content = 0
    duplicate_profile_id = 0
    seen_profile_ids: set[str] = set()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with (
            input_path.open("r", encoding="utf-8") as input_handle,
            temporary_output.open("w", encoding="utf-8") as output_handle,
        ):
            output_handle.write("[\n")
            first_output = True
            for zero_based_index, record in enumerate(
                JsonArrayStream(input_handle)
            ):
                if zero_based_index not in sampled_indices:
                    continue
                profile_id, content = validate_record(
                    record,
                    input_path,
                    zero_based_index + 1,
                )
                if profile_id in seen_profile_ids:
                    duplicate_profile_id += 1
                else:
                    seen_profile_ids.add(profile_id)
                if not content.strip():
                    empty_content += 1

                write_output_record(
                    output_handle,
                    {
                        "profile_id": profile_id,
                        "content": content,
                    },
                    first_output,
                )
                first_output = False
                output_size += 1
            output_handle.write("\n]\n")
        temporary_output.replace(output_path)
    except BaseException:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    if output_size != sample_size:
        raise RuntimeError(
            f"{input_path}: expected {sample_size} sampled records; "
            f"wrote {output_size}"
        )
    return {
        "empty_content": empty_content,
        "duplicate_profile_id": duplicate_profile_id,
        "profile_id_unique": duplicate_profile_id == 0,
        "json_valid": True,
        "content_modified": False,
        "profile_id_modified": False,
    }


def sample_all(
    input_dir: Path,
    output_dir: Path,
    report_path: Path,
    seed: int,
) -> dict[str, Any]:
    input_size: dict[str, int] = {}
    output_size: dict[str, int] = {}
    validation: dict[str, dict[str, Any]] = {}
    sample_sizes = {
        name: int(config["sample_size"])
        for name, config in DATASETS.items()
    }
    input_paths: dict[str, Path] = {}

    for dataset_name, config in DATASETS.items():
        input_path = input_dir / str(config["input"])
        if not input_path.is_file():
            raise FileNotFoundError(
                f"{dataset_name} input file not found: {input_path}"
            )
        input_paths[dataset_name] = input_path
        input_size[dataset_name] = count_records(input_path)

    rng = random.Random(seed)
    for dataset_name, config in DATASETS.items():
        output_path = output_dir / str(config["output"])
        validation[dataset_name] = sample_one(
            input_paths[dataset_name],
            output_path,
            input_size[dataset_name],
            sample_sizes[dataset_name],
            rng,
        )
        output_size[dataset_name] = sample_sizes[dataset_name]

    report: dict[str, Any] = {
        "seed": seed,
        "sample_size": sample_sizes,
        "input_size": input_size,
        "output_size": output_size,
        "validation": validation,
        "sampling_method": (
            "random.sample without replacement; sampled records retain "
            "their original input order"
        ),
        "normalized_inputs_modified": False,
    }
    write_json(report_path, report)
    return report


def print_summary(report: Mapping[str, Any]) -> None:
    print(f"seed: {report['seed']}")
    for dataset_name in DATASETS:
        print(
            f"{dataset_name}: input={report['input_size'][dataset_name]}, "
            f"output={report['output_size'][dataset_name]}, "
            f"validation={report['validation'][dataset_name]}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        report = sample_all(
            args.input_dir,
            args.output_dir,
            args.report,
            args.seed,
        )
        print_summary(report)
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        TypeError,
        UnicodeDecodeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
