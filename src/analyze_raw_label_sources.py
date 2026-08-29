#!/usr/bin/env python3
"""Read-only analysis of raw fields that may support label extraction.

No profile data is generated and no cleaning or field mapping is performed.
Large JSON sources are scanned incrementally.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import tarfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Mapping

from audit_movielens_profile_preference import write_json
from build_movielens_profile_candidate import JsonArrayStream


DEFAULT_CITATION = Path("data/raw/citation/train_questions.json")
DEFAULT_DBLP = Path("data/raw/dblp/dblp_v14.tar")
DEFAULT_MOVIE_DIR = Path("data/raw/movie/ml-25m")
DEFAULT_REPORT = Path("logs/raw_label_source_analysis.json")
DBLP_MEMBER = "dblp_v14.json"
RANDOM_SEED = 20260804
SAMPLE_SIZE = 10
CITATION_TARGET_FIELDS = (
    "topic",
    "category",
    "keyword",
    "keywords",
    "label",
    "reference",
    "references",
)
DBLP_TARGET_FIELDS = (
    "title",
    "abstract",
    "keywords",
    "venue",
    "category",
    "topic",
)


def value_type(value: Any) -> str:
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


@dataclass
class Reservoir:
    rng: random.Random
    limit: int = SAMPLE_SIZE
    seen: int = 0
    values: list[Any] = field(default_factory=list)

    def add(self, value: Any) -> None:
        self.seen += 1
        if len(self.values) < self.limit:
            self.values.append(value)
            return
        replacement_index = self.rng.randrange(self.seen)
        if replacement_index < self.limit:
            self.values[replacement_index] = value


def iter_binary_json_array(handle: BinaryIO) -> Iterable[Any]:
    text_handle = io.TextIOWrapper(handle, encoding="utf-8")
    yield from JsonArrayStream(text_handle)


def normalize_counter(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items()))


def analyze_citation(path: Path, seed: int) -> dict[str, Any]:
    samples = Reservoir(random.Random(seed))
    record_count = 0
    top_level_fields: Counter[str] = Counter()
    top_level_types: dict[str, Counter[str]] = {}
    profile_document_fields: Counter[str] = Counter()
    profile_document_types: dict[str, Counter[str]] = {}
    target_presence: Counter[str] = Counter()

    with path.open("r", encoding="utf-8") as source:
        for record_count, record in enumerate(
            JsonArrayStream(source), start=1
        ):
            if not isinstance(record, Mapping):
                raise TypeError(
                    f"Citation record {record_count} must be an object"
                )
            samples.add(record)
            record_keys = {str(key).casefold() for key in record}
            for raw_key, value in record.items():
                key = str(raw_key)
                top_level_fields[key] += 1
                top_level_types.setdefault(key, Counter())[
                    value_type(value)
                ] += 1

            profile = record.get("profile")
            nested_keys: set[str] = set()
            if isinstance(profile, list):
                for document in profile:
                    if not isinstance(document, Mapping):
                        continue
                    for raw_key, value in document.items():
                        key = str(raw_key)
                        nested_keys.add(key.casefold())
                        profile_document_fields[key] += 1
                        profile_document_types.setdefault(key, Counter())[
                            value_type(value)
                        ] += 1

            available_keys = record_keys | nested_keys
            for target in CITATION_TARGET_FIELDS:
                if target in available_keys:
                    target_presence[target] += 1

    return {
        "path": str(path.resolve()),
        "record_count": record_count,
        "top_level_field_distribution": normalize_counter(
            top_level_fields
        ),
        "top_level_field_types": {
            key: normalize_counter(types)
            for key, types in sorted(top_level_types.items())
        },
        "profile_document_field_distribution": normalize_counter(
            profile_document_fields
        ),
        "profile_document_field_types": {
            key: normalize_counter(types)
            for key, types in sorted(profile_document_types.items())
        },
        "target_field_check": {
            target: {
                "exists": target_presence[target] > 0,
                "records_with_field": target_presence[target],
            }
            for target in CITATION_TARGET_FIELDS
        },
        "random_10_samples": samples.values,
    }


def analyze_dblp(path: Path, seed: int) -> dict[str, Any]:
    samples = Reservoir(random.Random(seed))
    record_count = 0
    field_distribution: Counter[str] = Counter()
    field_types: dict[str, Counter[str]] = {}
    target_presence: Counter[str] = Counter()

    with tarfile.open(path, mode="r:") as archive:
        members = [
            member for member in archive.getmembers() if member.isfile()
        ]
        matching_members = [
            member for member in members if member.name == DBLP_MEMBER
        ]
        if len(matching_members) != 1:
            raise ValueError(
                f"expected TAR member {DBLP_MEMBER!r}, found "
                f"{[member.name for member in members]!r}"
            )
        extracted = archive.extractfile(matching_members[0])
        if extracted is None:
            raise OSError(f"cannot read TAR member {DBLP_MEMBER}")
        with extracted:
            for record_count, record in enumerate(
                iter_binary_json_array(extracted), start=1
            ):
                if not isinstance(record, Mapping):
                    raise TypeError(
                        f"DBLP record {record_count} must be an object"
                    )
                samples.add(record)
                folded_keys = {str(key).casefold() for key in record}
                for raw_key, value in record.items():
                    key = str(raw_key)
                    field_distribution[key] += 1
                    field_types.setdefault(key, Counter())[
                        value_type(value)
                    ] += 1
                for target in DBLP_TARGET_FIELDS:
                    if target in folded_keys:
                        target_presence[target] += 1

    return {
        "path": str(path.resolve()),
        "tar_member": DBLP_MEMBER,
        "record_count": record_count,
        "field_distribution": normalize_counter(field_distribution),
        "field_types": {
            key: normalize_counter(types)
            for key, types in sorted(field_types.items())
        },
        "target_field_check": {
            target: {
                "exists": target_presence[target] > 0,
                "records_with_field": target_presence[target],
            }
            for target in DBLP_TARGET_FIELDS
        },
        "random_10_samples": samples.values,
    }


def analyze_csv(path: Path, seed: int) -> dict[str, Any]:
    samples = Reservoir(random.Random(seed))
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = list(reader.fieldnames or [])
        for row_count, row in enumerate(reader, start=1):
            samples.add(dict(row))
    return {
        "path": str(path.resolve()),
        "fields": fields,
        "row_count": row_count,
        "random_10_samples": samples.values,
    }


def analyze_movielens(directory: Path, seed: int) -> dict[str, Any]:
    movies = analyze_csv(directory / "movies.csv", seed)
    tags = analyze_csv(directory / "tags.csv", seed + 1)
    ratings = analyze_csv(directory / "ratings.csv", seed + 2)
    tag_fields = set(tags["fields"])
    return {
        "movies.csv": movies,
        "tags.csv": tags,
        "ratings.csv": ratings,
        "tag_source_confirmation": {
            "source_file": "tags.csv",
            "tag_field": "tag",
            "movie_join_field": "movieId",
            "user_field": "userId",
            "timestamp_field": "timestamp",
            "confirmed": {
                "tag",
                "movieId",
                "userId",
                "timestamp",
            }.issubset(tag_fields),
            "note": (
                "MovieLens free-text tag originates from tags.csv and can "
                "be joined to movies.csv by movieId."
            ),
        },
    }


def run(
    citation_path: Path,
    dblp_path: Path,
    movie_dir: Path,
    report_path: Path,
    seed: int,
) -> dict[str, Any]:
    report = {
        "analysis_type": "read-only raw label source inspection",
        "random_seed": seed,
        "citation": analyze_citation(citation_path, seed),
        "dblp": analyze_dblp(dblp_path, seed + 10),
        "movielens": analyze_movielens(movie_dir, seed + 20),
        "raw_files_modified": False,
        "profile_generated": False,
        "data_cleaned": False,
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--citation", type=Path, default=DEFAULT_CITATION)
    parser.add_argument("--dblp", type=Path, default=DEFAULT_DBLP)
    parser.add_argument("--movie-dir", type=Path, default=DEFAULT_MOVIE_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    required_paths = (
        args.citation,
        args.dblp,
        args.movie_dir / "movies.csv",
        args.movie_dir / "tags.csv",
        args.movie_dir / "ratings.csv",
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"required raw files missing: {missing}")
    report = run(
        args.citation,
        args.dblp,
        args.movie_dir,
        args.report,
        args.seed,
    )
    print(
        "citation records: "
        f"{report['citation']['record_count']}"
    )
    print(f"dblp records: {report['dblp']['record_count']}")
    print(
        "MovieLens rows: "
        f"movies={report['movielens']['movies.csv']['row_count']}, "
        f"tags={report['movielens']['tags.csv']['row_count']}, "
        f"ratings={report['movielens']['ratings.csv']['row_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
