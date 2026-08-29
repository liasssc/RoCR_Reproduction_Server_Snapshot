import csv
import json
from pathlib import Path


RAW_DIR = Path("data/movie/raw/ml-latest-small")
OUTPUT_PATH = Path("data/movie/triplets/movie_cdi_triplets_k5.json")

K = 5
MAX_SAMPLES = 2000


def load_movies():
    movies = {}

    with open(RAW_DIR / "movies.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            movies[row["movieId"]] = {
                "title": row["title"].strip(),
                "genres": row["genres"].strip()
            }

    return movies


def load_tags():
    tags = []

    with open(RAW_DIR / "tags.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            tag = row["tag"].strip()

            if not tag:
                continue

            tags.append(
                {
                    "movieId": row["movieId"],
                    "tag": tag
                }
            )

    return tags


def build_implicit_statement(title, genres, tag):
    return (
        f'A user described the movie "{title}" with the tag "{tag}".\n'
        f"Movie genres: {genres}."
    )


def main():
    print("Loading MovieLens movies and tags...")

    movies = load_movies()
    tags = load_tags()

    print(f"Movies: {len(movies)}")
    print(f"Tags: {len(tags)}")

    triplets = []
    triplet_id = 0
    used_source = 0

    for row in tags:
        movie_id = row["movieId"]

        if movie_id not in movies:
            continue

        title = movies[movie_id]["title"]
        genres = movies[movie_id]["genres"]
        tag = row["tag"]

        content = build_implicit_statement(
            title=title,
            genres=genres,
            tag=tag
        )

        for k in range(K):
            triplets.append(
                {
                    "id": triplet_id,
                    "source_id": used_source,
                    "k": k,
                    "anchor": content,
                    "positive": content,
                    "negative": content,
                    "source": "Movie-CDI"
                }
            )

            triplet_id += 1

        used_source += 1

        if used_source >= MAX_SAMPLES:
            break

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            triplets,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved CDI triplets: {len(triplets)}")
    print(f"Output: {OUTPUT_PATH}")

    print()
    print("=" * 80)
    print("Preview")
    print("=" * 80)
    print(triplets[0])
    print("=" * 80)


if __name__ == "__main__":
    main()
