import json
import random
from pathlib import Path


# =====================================
# Config
# =====================================

INPUT_PATH = Path("data/movie/processed/movie_processed_clean.json")
OUTPUT_PATH = Path("data/movie/triplets/movie_cde_triplets_clean_k5.json")

K = 5
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# =====================================
# Helper
# =====================================

def format_text(content, label):
    return (
        f"{content}\n\n"
        f"[LABEL] {label}"
    )


# =====================================
# Main
# =====================================

def main():
    print("Loading processed movie data...")

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded samples: {len(data)}")

    labels = sorted(
        list(
            set(item["label"] for item in data)
        )
    )

    print(f"Unique labels: {len(labels)}")

    triplets = []
    triplet_id = 0

    for item in data:
        content = item["content"]
        true_label = item["label"]

        wrong_labels = [
            label for label in labels
            if label != true_label
        ]

        if len(wrong_labels) == 0:
            continue

        for k in range(K):
            wrong_label = random.choice(wrong_labels)

            anchor = format_text(
                content,
                true_label
            )

            positive = anchor

            negative = format_text(
                content,
                wrong_label
            )

            triplets.append(
                {
                    "id": triplet_id,
                    "source_id": item["id"],
                    "k": k,
                    "anchor": anchor,
                    "positive": positive,
                    "negative": negative,
                    "true_label": true_label,
                    "negative_label": wrong_label
                }
            )

            triplet_id += 1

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
            triplets,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved triplets: {len(triplets)}")
    print(f"Output: {OUTPUT_PATH}")

    print()
    print("=" * 80)
    print("Preview")
    print("=" * 80)

    print("Anchor:")
    print(triplets[0]["anchor"])

    print()
    print("Positive:")
    print(triplets[0]["positive"])

    print()
    print("Negative:")
    print(triplets[0]["negative"])

    print()
    print("k:")
    print(triplets[0]["k"])

    print("=" * 80)


if __name__ == "__main__":
    main()