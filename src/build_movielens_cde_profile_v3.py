"""Build MovieLens CDE profiles from the original ml-25m movies and tags."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MOVIES_PATH = ROOT / "data/raw/movie/ml-25m/movies.csv"
TAGS_PATH = ROOT / "data/raw/movie/ml-25m/tags.csv"
OUTPUT_PATH = ROOT / "data/profile/movielens_cde_profile.json"
LABEL_SOURCE_PATH = (
    ROOT / "data/profile_candidate/movielens_cde_label_source.json"
)

REMOVED_TAGS = {
    "owned",
    "seen",
    "watched",
    "want to see",
    "collection",
    "imdb top 250",
    "netflix",
    "dvd",
}
RELEASE_YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    source_path: Path,
) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            f"Missing required columns in {source_path}: {missing}"
        )


def clean_tags(tags: pd.DataFrame) -> pd.DataFrame:
    """Normalize tags before per-movie ranking."""
    cleaned = tags[["movieId", "userId", "tag"]].copy()
    cleaned["tag"] = cleaned["tag"].astype("string").str.lower().str.strip()
    cleaned = cleaned[
        cleaned["tag"].notna()
        & cleaned["tag"].ne("")
    ]
    return cleaned


def is_valid_semantic_tag(tag: str) -> bool:
    return bool(tag) and tag == tag.lower() and tag not in REMOVED_TAGS


def select_movie_labels(tags: pd.DataFrame) -> dict[object, list[str]]:
    """Filter at most five semantic tags from each movie's local top ten."""
    tag_counts = (
        tags.groupby(["movieId", "tag"], as_index=False, sort=False)["userId"]
        .nunique()
        .rename(columns={"userId": "unique_user_count"})
    )

    selected: dict[object, list[str]] = {}
    for movie_id, movie_tags in tag_counts.groupby("movieId", sort=False):
        # Ranking is local to this movie. The tag name only resolves ties so
        # repeated runs produce identical output.
        ranked = movie_tags.sort_values(
            ["unique_user_count", "tag"],
            ascending=[False, True],
            kind="mergesort",
        )
        top_ten_candidates = ranked["tag"].head(10).tolist()
        valid_labels = [
            tag for tag in top_ten_candidates if is_valid_semantic_tag(tag)
        ][:5]
        if valid_labels:
            selected[movie_id] = valid_labels
    return selected


def extract_release_year(title: str) -> str | None:
    match = RELEASE_YEAR_PATTERN.search(title)
    return match.group(1) if match else None


def format_tag_list(labels: list[str]) -> str:
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def build_profiles(
    movies: pd.DataFrame,
    selected_labels: dict[object, list[str]],
) -> tuple[
    list[dict[str, str]],
    list[dict[str, object]],
    int,
]:
    profiles: list[dict[str, str]] = []
    label_sources: list[dict[str, object]] = []
    selected_label_total = 0
    for movie in movies.itertuples(index=False):
        labels = selected_labels.get(movie.movieId, [])
        if not labels:
            continue

        title = str(movie.title)
        release_year = extract_release_year(title)
        if release_year is None:
            continue

        title_without_year = RELEASE_YEAR_PATTERN.sub("", title).strip()
        tag_text = format_tag_list(labels)
        profiles.append(
            {
                "movie_id": str(movie.movieId),
                "content": (
                    f"The movie {title_without_year} released in "
                    f"{release_year} is about {tag_text}."
                ),
            }
        )
        label_sources.append(
            {
                "movie_id": str(movie.movieId),
                "labels": labels,
            }
        )
        selected_label_total += len(labels)
    return profiles, label_sources, selected_label_total


def save_label_source(label_sources: list[dict[str, object]]) -> None:
    LABEL_SOURCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LABEL_SOURCE_PATH.open("w", encoding="utf-8") as stream:
        json.dump(label_sources, stream, ensure_ascii=False, indent=2)


def validate_saved_outputs() -> None:
    with OUTPUT_PATH.open("r", encoding="utf-8") as stream:
        profiles = json.load(stream)
    with LABEL_SOURCE_PATH.open("r", encoding="utf-8") as stream:
        label_sources = json.load(stream)

    if not isinstance(profiles, list) or not isinstance(label_sources, list):
        raise RuntimeError("Generated JSON files must contain arrays.")
    if len(profiles) != len(label_sources):
        raise RuntimeError("Profile and label-source counts do not match.")

    for index, (profile, label_source) in enumerate(
        zip(profiles, label_sources)
    ):
        if set(profile) != {"movie_id", "content"}:
            raise RuntimeError(f"Invalid profile schema at index {index}.")
        if set(label_source) != {"movie_id", "labels"}:
            raise RuntimeError(f"Invalid label-source schema at index {index}.")
        movie_id = profile["movie_id"]
        labels = label_source["labels"]
        if not isinstance(movie_id, str) or movie_id != label_source["movie_id"]:
            raise RuntimeError(f"movie_id mismatch at index {index}.")
        if (
            not isinstance(labels, list)
            or not labels
            or any(
                not isinstance(tag, str)
                or not tag
                or tag != tag.lower()
                for tag in labels
            )
        ):
            raise RuntimeError(f"Invalid labels at index {index}.")
        expected_tag_suffix = f"is about {format_tag_list(labels)}."
        if not profile["content"].endswith(expected_tag_suffix):
            raise RuntimeError(
                f"Content/label order mismatch at index {index}."
            )


def main() -> None:
    if not MOVIES_PATH.is_file():
        raise FileNotFoundError(f"Movie file not found: {MOVIES_PATH}")
    if not TAGS_PATH.is_file():
        raise FileNotFoundError(f"Tag file not found: {TAGS_PATH}")

    movies = pd.read_csv(
        MOVIES_PATH,
        usecols=["movieId", "title", "genres"],
    )
    tags = pd.read_csv(
        TAGS_PATH,
        usecols=["userId", "movieId", "tag"],
    )
    require_columns(movies, {"movieId", "title", "genres"}, MOVIES_PATH)
    require_columns(tags, {"userId", "movieId", "tag"}, TAGS_PATH)

    raw_tagged_movie_ids = set(tags["movieId"].dropna().unique())
    movie_ids = set(movies["movieId"].dropna().unique())
    movies_with_tags = len(raw_tagged_movie_ids.intersection(movie_ids))

    cleaned_tags = clean_tags(tags)
    selected_labels = select_movie_labels(cleaned_tags)
    profiles, label_sources, selected_label_total = build_profiles(
        movies,
        selected_labels,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(profiles, stream, ensure_ascii=False, indent=2)
    save_label_source(label_sources)
    validate_saved_outputs()

    total_movies = len(movies)
    generated_profiles = len(profiles)
    skipped_movies = total_movies - generated_profiles
    average_labels = (
        selected_label_total / generated_profiles
        if generated_profiles
        else 0.0
    )
    print(f"total movies: {total_movies}")
    print(f"movies with tags: {movies_with_tags}")
    print(f"generated profiles: {generated_profiles}")
    print(f"generated label sources: {len(label_sources)}")
    print(f"skipped movies: {skipped_movies}")
    print(f"average labels per movie: {average_labels:.6f}")
    print(f"output: {OUTPUT_PATH}")
    print(f"label source output: {LABEL_SOURCE_PATH}")


if __name__ == "__main__":
    main()
