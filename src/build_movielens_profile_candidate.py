#!/usr/bin/env python3
"""Build MovieLens profile candidates directly from raw CSV files.

No prior MovieLens profile artifact is read. Tags are attached in their raw CSV
order without filtering, deduplication, normalization, or semantic judgment.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, TextIO


DEFAULT_RAW_DIR = Path("data/raw/movie")
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/movielens_profile_candidate.json"
)
DEFAULT_REPORT = Path("logs/movielens_profile_candidate_report.json")


def resolve_data_dir(raw_dir: Path) -> Path:
    required = ("movies.csv", "tags.csv")
    if all((raw_dir / name).is_file() for name in required):
        return raw_dir
    nested = raw_dir / "ml-25m"
    if all((nested / name).is_file() for name in required):
        return nested
    raise FileNotFoundError(
        f"could not find movies.csv and tags.csv under {raw_dir}"
    )


def load_tags(path: Path) -> tuple[dict[str, list[str]], int]:
    tags_by_movie: dict[str, list[str]] = defaultdict(list)
    tag_row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        expected_fields = ["userId", "movieId", "tag", "timestamp"]
        if reader.fieldnames != expected_fields:
            raise ValueError(
                f"{path}: expected fields {expected_fields}, "
                f"got {reader.fieldnames}"
            )
        for tag_row_count, row in enumerate(reader, start=1):
            # Preserve tag text exactly as parsed from the raw CSV.
            tags_by_movie[row["movieId"]].append(row["tag"])
    return dict(tags_by_movie), tag_row_count


def write_profile(
    destination: TextIO,
    profile_number: int,
    title: str,
    genres: str,
    tags: list[str],
    first_record: bool,
) -> bool:
    if not first_record:
        destination.write(",\n")
    profile = {
        "profile_id": f"movielens_{profile_number:08d}",
        "content": f"Movie title: {title}.\nGenre: {genres}.",
        "source": "movielens",
        "metadata": {"tags": tags},
    }
    destination.write("  ")
    json.dump(profile, destination, ensure_ascii=False)
    return False


def build(
    movies_path: Path,
    tags_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    tags_by_movie, input_tag_rows = load_tags(tags_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.name}.tmp")
    input_movie_count = 0
    tagged_movie_count = 0
    untagged_movie_count = 0
    empty_content_count = 0
    movie_ids: set[str] = set()

    try:
        with (
            movies_path.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source,
            temporary_output.open("w", encoding="utf-8") as destination,
        ):
            reader = csv.DictReader(source)
            expected_fields = ["movieId", "title", "genres"]
            if reader.fieldnames != expected_fields:
                raise ValueError(
                    f"{movies_path}: expected fields {expected_fields}, "
                    f"got {reader.fieldnames}"
                )
            destination.write("[\n")
            first_record = True
            for input_movie_count, row in enumerate(reader, start=1):
                movie_id = row["movieId"]
                if movie_id in movie_ids:
                    raise ValueError(
                        f"duplicate movieId in movies.csv: {movie_id!r}"
                    )
                movie_ids.add(movie_id)
                tags = tags_by_movie.get(movie_id, [])
                if tags:
                    tagged_movie_count += 1
                else:
                    untagged_movie_count += 1
                content = (
                    f"Movie title: {row['title']}.\n"
                    f"Genre: {row['genres']}."
                )
                if not content:
                    empty_content_count += 1
                first_record = write_profile(
                    destination,
                    input_movie_count,
                    row["title"],
                    row["genres"],
                    tags,
                    first_record,
                )
            destination.write("\n]\n")
        temporary_output.replace(output_path)
    except BaseException:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    orphan_tag_movie_ids = sorted(set(tags_by_movie) - movie_ids)
    return {
        "input_movie_count": input_movie_count,
        "output_profile_count": input_movie_count,
        "tagged_movie_count": tagged_movie_count,
        "untagged_movie_count": untagged_movie_count,
        "empty_content_count": empty_content_count,
        "input_tag_row_count": input_tag_rows,
        "orphan_tag_movie_id_count": len(orphan_tag_movie_ids),
        "orphan_tag_movie_id_examples": orphan_tag_movie_ids[:20],
    }


def validate_output(path: Path, expected_count: int) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        profiles = json.load(source)
    if not isinstance(profiles, list):
        raise TypeError("output root must be a JSON array")
    if len(profiles) != expected_count:
        raise ValueError(
            f"expected {expected_count} profiles, got {len(profiles)}"
        )

    empty_content = 0
    duplicate_profile_id = 0
    seen_ids: set[str] = set()
    for index, profile in enumerate(profiles, start=1):
        if not isinstance(profile, Mapping):
            raise TypeError(f"profile {index} must be an object")
        if set(profile) != {
            "profile_id",
            "content",
            "source",
            "metadata",
        }:
            raise ValueError(f"profile {index} has invalid schema")
        expected_id = f"movielens_{index:08d}"
        if profile["profile_id"] != expected_id:
            raise ValueError(
                f"profile {index} expected {expected_id}, "
                f"got {profile['profile_id']!r}"
            )
        if profile["profile_id"] in seen_ids:
            duplicate_profile_id += 1
        seen_ids.add(profile["profile_id"])
        if not isinstance(profile["content"], str) or not profile["content"]:
            empty_content += 1
        if profile["source"] != "movielens":
            raise ValueError(f"profile {index} has invalid source")
        metadata = profile["metadata"]
        if (
            not isinstance(metadata, Mapping)
            or set(metadata) != {"tags"}
            or not isinstance(metadata["tags"], list)
            or not all(isinstance(tag, str) for tag in metadata["tags"])
        ):
            raise ValueError(f"profile {index} has invalid tags metadata")

    return {
        "json_valid": True,
        "profile_id_continuous": True,
        "duplicate_profile_id": duplicate_profile_id,
        "empty_content": empty_content,
        "schema_valid": True,
    }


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
    raw_dir: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    data_dir = resolve_data_dir(raw_dir)
    build_statistics = build(
        data_dir / "movies.csv",
        data_dir / "tags.csv",
        output_path,
    )
    validation = validate_output(
        output_path,
        build_statistics["output_profile_count"],
    )
    report: dict[str, Any] = {
        **build_statistics,
        "json_validity_check": validation["json_valid"],
        "profile_id_continuity_check": validation[
            "profile_id_continuous"
        ],
        "validation": validation,
        "raw_data_directory": str(data_dir),
        "raw_files_modified": False,
        "previous_movielens_profiles_used": False,
        "cde_cdi_split_performed": False,
        "triplet_generated": False,
        "label_generated": False,
        "positive_negative_generated": False,
        "tags_filtered": False,
        "tags_deduplicated": False,
    }
    write_report(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run(args.raw_dir, args.output, args.report)
    print(f"input movies: {report['input_movie_count']}")
    print(f"output profiles: {report['output_profile_count']}")
    print(f"movies with tags: {report['tagged_movie_count']}")
    print(f"movies without tags: {report['untagged_movie_count']}")
    print("MovieLens profile candidate construction completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
