#!/usr/bin/env python3
"""Build RoCR v2 MovieLens profile candidates from raw CSV files only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_RAW_DIR = Path("data/raw/movie")
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/movielens_profile_candidate.json"
)
DEFAULT_REPORT = Path(
    "logs/movielens_profile_candidate_v2_report.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_raw_files(raw_dir: Path) -> dict[str, Path]:
    """Resolve one unambiguous copy of each required MovieLens CSV."""
    resolved: dict[str, Path] = {}
    for filename in ("movies.csv", "tags.csv", "ratings.csv"):
        matches = sorted(
            path for path in raw_dir.rglob(filename) if path.is_file()
        )
        if filename in {"movies.csv", "tags.csv"} and len(matches) != 1:
            raise FileNotFoundError(
                f"expected exactly one {filename} below {raw_dir}, "
                f"found {len(matches)}: {matches}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous {filename} below {raw_dir}: {matches}"
            )
        if matches:
            resolved[filename] = matches[0]
    return resolved


def load_tags(path: Path) -> tuple[dict[str, list[str]], int]:
    tags_by_movie: dict[str, list[str]] = defaultdict(list)
    total_tags = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["userId", "movieId", "tag", "timestamp"]:
            raise ValueError(
                f"unexpected tags.csv fields: {reader.fieldnames}"
            )
        for row_number, row in enumerate(reader, start=2):
            movie_id = row.get("movieId")
            tag = row.get("tag")
            if movie_id is None or tag is None:
                raise ValueError(
                    f"tags.csv row {row_number} is missing movieId or tag"
                )
            # Preserve tag text exactly as parsed from the original CSV.
            tags_by_movie[movie_id].append(tag)
            total_tags += 1
    return tags_by_movie, total_tags


def load_movies(
    path: Path,
    tags_by_movie: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], int]:
    profiles: list[dict[str, Any]] = []
    empty_content_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["movieId", "title", "genres"]:
            raise ValueError(
                f"unexpected movies.csv fields: {reader.fieldnames}"
            )
        for row_number, row in enumerate(reader, start=2):
            movie_id = row.get("movieId")
            title = row.get("title")
            genres = row.get("genres")
            if movie_id is None or title is None or genres is None:
                raise ValueError(
                    f"movies.csv row {row_number} has missing fields"
                )
            content = (
                f"Movie Title:\n{title}\n\n"
                f"Genre:\n{genres}"
            )
            if not content.strip():
                empty_content_count += 1
            profiles.append(
                {
                    "source": "movielens",
                    "content": content,
                    "metadata": {
                        "movie_id": movie_id,
                        "title": title,
                        "genres": genres,
                        "raw_tags": list(tags_by_movie.get(movie_id, [])),
                    },
                }
            )
    return profiles, empty_content_count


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
    raw_dir: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    raw_files = resolve_raw_files(raw_dir)
    movies_path = raw_files["movies.csv"]
    tags_path = raw_files["tags.csv"]
    ratings_path = raw_files.get("ratings.csv")
    checked_paths = [movies_path, tags_path]
    if ratings_path is not None:
        checked_paths.append(ratings_path)

    hashes_before = {
        str(path): sha256(path)
        for path in checked_paths
    }
    tags_by_movie, total_tags = load_tags(tags_path)
    profiles, empty_content_count = load_movies(
        movies_path, tags_by_movie
    )
    write_json(output_path, profiles)

    # Parse the written output to perform an actual JSON validity check.
    with output_path.open("r", encoding="utf-8") as source:
        parsed_output = json.load(source)
    json_valid = isinstance(parsed_output, list) and (
        len(parsed_output) == len(profiles)
    )
    hashes_after = {
        str(path): sha256(path)
        for path in checked_paths
    }
    no_tag_count = sum(
        not profile["metadata"]["raw_tags"]
        for profile in profiles
    )
    report = {
        "raw_directory": str(raw_dir),
        "raw_files": {
            "movies": str(movies_path),
            "tags": str(tags_path),
            "ratings": str(ratings_path) if ratings_path else None,
        },
        "ratings_file_check": {
            "exists": ratings_path is not None,
            "size_bytes": (
                ratings_path.stat().st_size if ratings_path else None
            ),
            "used_for_profile_construction": False,
        },
        "input_movie_count": len(profiles),
        "output_profile_count": len(parsed_output),
        "empty_content_count": empty_content_count,
        "no_tag_profile_count": no_tag_count,
        "total_raw_tag_count": total_tags,
        "json_valid": json_valid,
        "raw_file_hashes_before": hashes_before,
        "raw_file_hashes_after": hashes_after,
        "raw_file_hashes_unchanged": hashes_before == hashes_after,
        "old_profile_candidate_files_read": False,
        "profile_id_generated": False,
        "label_generated": False,
        "cde_cdi_generated": False,
        "triplet_generated": False,
    }
    write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.raw_dir.is_dir():
        raise SystemExit(f"raw MovieLens directory not found: {args.raw_dir}")
    report = build(args.raw_dir, args.output, args.report)
    print("MovieLens v2 profile candidate construction completed")
    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(f"Input movies: {report['input_movie_count']}")
    print(f"Output profiles: {report['output_profile_count']}")
    print(f"No-tag profiles: {report['no_tag_profile_count']}")
    print(f"Raw tags: {report['total_raw_tag_count']}")
    print(f"JSON valid: {report['json_valid']}")
    print(
        "Raw hashes unchanged: "
        f"{report['raw_file_hashes_unchanged']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
