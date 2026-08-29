"""Build reproducible MovieLens CDE training triplets."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    ROOT / "data/profile_candidate/movielens_cde_label_source_train.json"
)
LABEL_POOL_PATH = ROOT / "data/labels/movielens_cde_label_pool.json"
PROFILE_PATH = ROOT / "data/profile/movielens_cde_profile.json"
OUTPUT_PATH = ROOT / "data/triplets/cde_triplets_train.json"
SEED = 42
AUGMENTATION_FACTOR = 5
MAX_NEGATIVE_RESAMPLE_ATTEMPTS = 100
PROFILE_CONTENT_PATTERN = re.compile(
    r"^The movie (?P<title>.+) released in (?P<year>\d{4}) is about .+\.$"
)


def load_json_list(path: Path) -> list[Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError(f"JSON root must be a list: {path}")
    return records


def normalize_labels(labels: Any, *, context: str) -> list[str]:
    if not isinstance(labels, list):
        raise TypeError(f"labels must be a list for {context}.")
    normalized: list[str] = []
    seen: set[str] = set()
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Invalid label for {context}: {label!r}")
        cleaned = label.strip().lower()
        if cleaned not in seen:
            normalized.append(cleaned)
            seen.add(cleaned)
    if not normalized:
        raise ValueError(f"No usable labels for {context}.")
    return normalized


def load_label_pool(
    records: list[dict[str, Any]],
) -> tuple[list[str], dict[str, set[str]]]:
    """Build the global pool and per-movie true-label map from label source."""
    global_labels: set[str] = set()
    movie_label_map: dict[str, set[str]] = {}

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Label-source record {index} is not an object.")
        movie_id = str(record.get("movie_id", "")).strip()
        if not movie_id:
            raise ValueError(f"Label-source record {index} has no movie_id.")
        if movie_id in movie_label_map:
            raise ValueError(f"Duplicate movie_id in label source: {movie_id}")

        labels = set(
            normalize_labels(
                record.get("labels"),
                context=f"movie_id={movie_id}",
            )
        )
        movie_label_map[movie_id] = labels
        global_labels.update(labels)

    if not global_labels:
        raise ValueError("Label pool is empty.")
    return sorted(global_labels), movie_label_map


def load_profile_lookup() -> dict[str, tuple[str, str]]:
    profiles = load_json_list(PROFILE_PATH)
    lookup: dict[str, tuple[str, str]] = {}
    for index, profile in enumerate(profiles):
        if not isinstance(profile, dict):
            raise TypeError(f"Profile {index} is not an object.")
        movie_id = str(profile.get("movie_id", "")).strip()
        content = profile.get("content")
        if not movie_id or not isinstance(content, str):
            raise ValueError(f"Invalid profile at index {index}.")
        match = PROFILE_CONTENT_PATTERN.fullmatch(content.strip())
        if match is None:
            raise ValueError(
                f"Cannot parse title/year from profile movie_id={movie_id}."
            )
        lookup[movie_id] = (match.group("title"), match.group("year"))
    return lookup


def resolve_title_year(
    record: dict[str, Any],
    movie_id: str,
    profile_lookup: dict[str, tuple[str, str]],
) -> tuple[str, str]:
    title = record.get("title")
    year = record.get("year")
    if title is not None and year is not None:
        title_text = str(title).strip()
        year_text = str(year).strip()
        if title_text and re.fullmatch(r"\d{4}", year_text):
            return title_text, year_text
    try:
        return profile_lookup[movie_id]
    except KeyError as error:
        raise KeyError(
            f"No title/year found for movie_id={movie_id}."
        ) from error


def format_label_list(labels: list[str]) -> str:
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def render_text(title: str, year: str, labels: list[str]) -> str:
    return (
        f"The movie {title} released in {year} is about "
        f"{format_label_list(labels)}."
    )


def build_triplets(
    records: list[dict[str, Any]],
    label_pool: list[str],
    movie_label_map: dict[str, set[str]],
    profile_lookup: dict[str, tuple[str, str]],
) -> tuple[list[dict[str, str]], int]:
    rng = random.Random(SEED)
    triplets: list[dict[str, str]] = []
    original_label_total = 0

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Input record {index} is not an object.")
        movie_id = str(record.get("movie_id", "")).strip()
        if not movie_id:
            raise ValueError(f"Input record {index} has no movie_id.")
        try:
            true_labels = movie_label_map[movie_id]
        except KeyError as error:
            raise KeyError(
                f"No labels found in movie_label_map for movie_id={movie_id}."
            ) from error
        num_labels = len(true_labels)
        original_labels = sorted(true_labels)
        negative_candidates = [
            label for label in label_pool if label not in true_labels
        ]
        if len(negative_candidates) < num_labels:
            continue

        title, year = resolve_title_year(record, movie_id, profile_lookup)
        anchor = render_text(title, year, original_labels)
        used_negative_combinations: set[tuple[str, ...]] = set()
        for _ in range(AUGMENTATION_FACTOR):
            negative_labels: list[str] | None = None
            negative_key: tuple[str, ...] | None = None
            for _attempt in range(MAX_NEGATIVE_RESAMPLE_ATTEMPTS):
                sampled_labels = rng.sample(
                    negative_candidates,
                    k=num_labels,
                )
                sampled_key = tuple(sorted(sampled_labels))
                negative_labels = sampled_labels
                negative_key = sampled_key
                if sampled_key not in used_negative_combinations:
                    break

            if negative_labels is None or negative_key is None:
                raise RuntimeError(
                    f"Negative sampling failed for movie_id={movie_id}."
                )
            if true_labels.intersection(negative_labels):
                raise RuntimeError(
                    f"Negative labels overlap originals for movie_id={movie_id}."
                )

            # After bounded retries, a duplicate combination is allowed when
            # the candidate space cannot provide five distinct combinations.
            used_negative_combinations.add(negative_key)
            negative = render_text(title, year, negative_labels)
            triplets.append(
                {
                    "movie_id": movie_id,
                    "anchor": anchor,
                    "positive": anchor,
                    "negative": negative,
                }
            )
        original_label_total += len(original_labels)

    return triplets, original_label_total


def main() -> None:
    raw_records = load_json_list(INPUT_PATH)
    records: list[dict[str, Any]] = []
    for index, record in enumerate(raw_records):
        if not isinstance(record, dict):
            raise TypeError(f"Input record {index} is not an object.")
        records.append(record)

    label_pool, movie_label_map = load_label_pool(records)
    needs_profile_lookup = any(
        record.get("title") is None or record.get("year") is None
        for record in records
    )
    profile_lookup = load_profile_lookup() if needs_profile_lookup else {}
    triplets, original_label_total = build_triplets(
        records,
        label_pool,
        movie_label_map,
        profile_lookup,
    )
    expected_triplet_count = len(records) * AUGMENTATION_FACTOR
    if len(triplets) != expected_triplet_count:
        raise RuntimeError(
            "Generated triplet count does not match input movie count times "
            f"augmentation factor: expected {expected_triplet_count}, "
            f"generated {len(triplets)}."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(triplets, stream, ensure_ascii=False, indent=2)

    average_labels = (
        original_label_total / len(records) if records else 0.0
    )
    print(f"Input movie count: {len(records)}")
    print(f"Augmentation factor: {AUGMENTATION_FACTOR}")
    print(
        "Expected triplet count: "
        f"{len(records)} * {AUGMENTATION_FACTOR} = {expected_triplet_count}"
    )
    print(f"Generated triplet count: {len(triplets)}")
    print(f"Label pool size: {len(label_pool)}")
    print(f"average labels: {average_labels:.6f}")
    print(f"seed: {SEED}")
    print(f"output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
