#!/usr/bin/env python3
"""Uniformly sample DBLP v14 records for the RoCR v2 CDI pipeline."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from build_dblp_profile_candidate import JsonArrayStream


DEFAULT_RAW_DIR = Path("data/raw/dblp")
DEFAULT_OUTPUT = Path("data/profile_candidate/dblp_sampled.json")
DEFAULT_REPORT = Path("logs/dblp_sampling_v2_report.json")
ARCHIVE_NAME = "dblp_v14.tar"
JSON_MEMBER_NAME = "dblp_v14.json"
SAMPLE_SIZE = 40_000
RANDOM_SEED = 20260805
PROGRESS_INTERVAL = 500_000
OUTPUT_FIELDS = (
    "id",
    "title",
    "abstract",
    "keywords",
    "venue",
    "year",
    "authors",
)
REQUIRED_FIELDS = ("id", "title", "abstract", "keywords", "venue", "year")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_archive(raw_dir: Path) -> Path:
    matches = sorted(
        path for path in raw_dir.iterdir()
        if path.is_file() and path.suffix == ".tar"
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one TAR in {raw_dir}, found {matches}"
        )
    return matches[0]


def project_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep existing DBLP fields without deriving or expanding values."""
    return {
        field: record.get(field)
        for field in OUTPUT_FIELDS
        if field in record
    }


def reservoir_sample(
    archive_path: Path,
    member_name: str,
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    rng = random.Random(seed)
    reservoir: list[tuple[int, dict[str, Any]]] = []
    field_presence: Counter[str] = Counter()
    all_fields: set[str] = set()
    total_records = 0

    with tarfile.open(archive_path, mode="r:") as archive:
        try:
            member = archive.getmember(member_name)
        except KeyError as error:
            raise FileNotFoundError(
                f"{member_name} not found in {archive_path}"
            ) from error
        extracted = archive.extractfile(member)
        if extracted is None:
            raise OSError(f"cannot read TAR member {member_name}")
        with extracted:
            text = io.TextIOWrapper(extracted, encoding="utf-8")
            for total_records, value in enumerate(
                JsonArrayStream(text), start=1
            ):
                if not isinstance(value, Mapping):
                    raise TypeError(
                        f"DBLP record {total_records} must be an object"
                    )
                all_fields.update(value.keys())
                for field in REQUIRED_FIELDS:
                    if field in value:
                        field_presence[field] += 1
                if "authors" in value:
                    field_presence["authors"] += 1

                selected = project_record(value)
                if total_records <= sample_size:
                    reservoir.append((total_records, selected))
                else:
                    position = rng.randrange(total_records)
                    if position < sample_size:
                        reservoir[position] = (total_records, selected)
                if total_records % PROGRESS_INTERVAL == 0:
                    print(
                        f"Scanned {total_records:,} DBLP records",
                        flush=True,
                    )

    if total_records < sample_size:
        raise ValueError(
            f"DBLP has {total_records} records, fewer than {sample_size}"
        )
    # Stable source-order output makes reruns directly comparable while the
    # selected set remains a uniform reservoir sample.
    reservoir.sort(key=lambda item: item[0])
    records = [record for _, record in reservoir]
    field_check = {
        "all_observed_raw_fields": sorted(all_fields),
        "required_fields": list(REQUIRED_FIELDS),
        "retained_fields": list(OUTPUT_FIELDS),
        "field_presence_in_full_dataset": {
            field: field_presence[field]
            for field in OUTPUT_FIELDS
        },
        "sample_missing_field_count": {
            field: sum(field not in record for record in records)
            for field in OUTPUT_FIELDS
        },
    }
    return records, total_records, field_check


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


def sample(
    raw_dir: Path,
    output_path: Path,
    report_path: Path,
    sample_size: int,
    seed: int,
) -> dict[str, Any]:
    archive_path = resolve_archive(raw_dir)
    archive_hash_before = sha256(archive_path)
    records, total_records, field_check = reservoir_sample(
        archive_path,
        JSON_MEMBER_NAME,
        sample_size,
        seed,
    )
    write_json(output_path, records)
    with output_path.open("r", encoding="utf-8") as source:
        parsed = json.load(source)
    json_valid = isinstance(parsed, list) and len(parsed) == sample_size
    archive_hash_after = sha256(archive_path)

    report = {
        "raw_directory": str(raw_dir),
        "raw_archive": str(archive_path),
        "archive_member": JSON_MEMBER_NAME,
        "original_record_count": total_records,
        "sample_count": len(records),
        "random_seed": seed,
        "sampling_method": "uniform reservoir sampling without replacement",
        "output_file": str(output_path),
        "output_file_size_bytes": output_path.stat().st_size,
        "field_check": field_check,
        "json_valid": json_valid,
        "raw_archive_sha256_before": archive_hash_before,
        "raw_archive_sha256_after": archive_hash_after,
        "raw_archive_hash_unchanged": (
            archive_hash_before == archive_hash_after
        ),
        "profile_id_generated": False,
        "content_generated": False,
        "label_generated": False,
        "cdi_generated": False,
        "triplet_generated": False,
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.raw_dir.is_dir():
        raise SystemExit(f"DBLP raw directory not found: {args.raw_dir}")
    report = sample(
        args.raw_dir,
        args.output,
        args.report,
        args.sample_size,
        args.seed,
    )
    print("DBLP v2 sampling completed")
    print(f"Original records: {report['original_record_count']}")
    print(f"Sample records: {report['sample_count']}")
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(f"JSON valid: {report['json_valid']}")
    print(
        "Raw hash unchanged: "
        f"{report['raw_archive_hash_unchanged']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
