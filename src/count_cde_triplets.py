"""Count raw CDE profiles and optionally verify k=5 triplet expansion."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = (
    ROOT / "data/profile_candidate/movielens_cde_label_source.json"
)
TRIPLET_PATH = ROOT / "data/triplets/cde_triplets_train.json"
EXPECTED_K = 5


def load_json_array(path: Path) -> list[Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError(f"JSON root must be an array: {path}")
    return records


def is_valid_profile(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and "movie_id" in record
        and "labels" in record
        and str(record["movie_id"]).strip() != ""
        and isinstance(record["labels"], list)
    )


def main() -> None:
    profiles = load_json_array(PROFILE_PATH)
    raw_profile_count = len(profiles)
    valid_profiles = 0
    invalid_profiles = 0
    movie_ids: list[str] = []

    for profile in profiles:
        if not is_valid_profile(profile):
            invalid_profiles += 1
            continue
        valid_profiles += 1
        movie_ids.append(str(profile["movie_id"]).strip())

    movie_id_counts = Counter(movie_ids)
    unique_movie_count = len(movie_id_counts)
    duplicate_movie_ids = sum(
        count - 1 for count in movie_id_counts.values() if count > 1
    )
    expected_triplet_count = unique_movie_count * EXPECTED_K

    print(f"CDE raw profile count: {raw_profile_count}")
    print(f"Unique movie count: {unique_movie_count}")
    print(f"Valid profiles: {valid_profiles}")
    print(f"Invalid profiles: {invalid_profiles}")
    print(f"Duplicate movie ids: {duplicate_movie_ids}")
    print()

    if TRIPLET_PATH.is_file():
        triplets = load_json_array(TRIPLET_PATH)
        print(f"CDE triplet count: {len(triplets)}")
    else:
        print("CDE triplet count: unavailable (file not found)")
    print(
        "Expected triplet count from k=5: "
        f"{unique_movie_count} * {EXPECTED_K} = {expected_triplet_count}"
    )
    print()
    print(f"CDI target raw sample count: {unique_movie_count}")


if __name__ == "__main__":
    main()
