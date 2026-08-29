import json
import csv
from pathlib import Path


# =====================================
# Config
# =====================================

RAW_DIR = Path("data/movie/raw")
OUTPUT_PATH = Path("data/movie/processed/movie_processed.json")
MAX_SAMPLES = 2000


# =====================================
# MovieLens Loader
# =====================================

def find_file(filename):
    files = list(RAW_DIR.rglob(filename))
    if len(files) == 0:
        return None
    return files[0]


def load_csv(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    return data


def load_movielens():
    movies_path = find_file("movies.csv")
    tags_path = find_file("tags.csv")

    if movies_path is None:
        raise FileNotFoundError("Cannot find movies.csv under data/movie/raw/")

    print(f"Found movies.csv: {movies_path}")

    movies = load_csv(movies_path)

    movie_map = {}

    for row in movies:
        movie_id = row["movieId"]
        title = row["title"].strip()
        genres = row["genres"].strip()

        movie_map[movie_id] = {
            "title": title,
            "genres": genres
        }

    processed = []

    # =====================================
    # Prefer tags.csv as Movie Tagging label
    # =====================================

    if tags_path is not None:
        print(f"Found tags.csv: {tags_path}")

        tags = load_csv(tags_path)

        for row in tags:
            movie_id = row["movieId"]

            if movie_id not in movie_map:
                continue

            tag = row["tag"].strip()

            if not tag:
                continue

            title = movie_map[movie_id]["title"]
            genres = movie_map[movie_id]["genres"]

            content = (
                f"Movie title: {title}\n"
                f"Movie genres: {genres}"
            )

            processed.append(
                {
                    "id": len(processed),
                    "content": content,
                    "label": tag
                }
            )

            if len(processed) >= MAX_SAMPLES:
                break

    # =====================================
    # Fallback: use genre as label
    # =====================================

    if len(processed) == 0:
        print("No usable tags found. Falling back to genres as labels.")

        for row in movies:
            title = row["title"].strip()
            genres = row["genres"].strip()

            if not title or not genres:
                continue

            genre_list = [
                g.strip()
                for g in genres.split("|")
                if g.strip() and g.strip() != "(no genres listed)"
            ]

            if len(genre_list) == 0:
                continue

            label = genre_list[0]

            content = f"Movie title: {title}"

            processed.append(
                {
                    "id": len(processed),
                    "content": content,
                    "label": label
                }
            )

            if len(processed) >= MAX_SAMPLES:
                break

    return processed


# =====================================
# Save
# =====================================

def save_processed(data):
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved to: {OUTPUT_PATH}")


def preview(data):
    print()
    print("=" * 80)
    print("Preview sample")
    print("=" * 80)

    print("ID:")
    print(data[0]["id"])

    print()
    print("Content:")
    print(data[0]["content"])

    print()
    print("Label:")
    print(data[0]["label"])

    print("=" * 80)


# =====================================
# Main
# =====================================

def main():
    print("Preparing Movie CDE data...")

    processed = load_movielens()

    print(f"Valid samples: {len(processed)}")

    if len(processed) == 0:
        raise ValueError("No valid movie content-label samples found.")

    save_processed(processed)

    preview(processed)


if __name__ == "__main__":
    main()