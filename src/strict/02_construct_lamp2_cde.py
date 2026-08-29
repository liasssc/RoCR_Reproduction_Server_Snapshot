import json
import random
from pathlib import Path


INPUT_PATH = Path("data/lamp2/processed/lamp2_user_based_processed.json")
OUTPUT_PATH = Path("data/lamp2/triplets/lamp2_cde_triplets_k5.json")

K = 5
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


def format_text(content, label):
    return (
        f"{content}\n\n"
        f"[LABEL] {label}"
    )


def main():
    print("Loading processed LaMP2 data...")

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    labels = sorted(list(set(item["label"] for item in data)))

    print(f"Loaded samples: {len(data)}")
    print(f"Unique labels: {len(labels)}")
    print(f"Labels: {labels}")

    triplets = []
    triplet_id = 0

    for item in data:
        content = item["content_cde"].strip()
        true_label = item["label"].strip()

        wrong_labels = [
            label for label in labels
            if label != true_label
        ]

        for k in range(K):
            wrong_label = random.choice(wrong_labels)

            anchor = format_text(content, true_label)
            positive = anchor
            negative = format_text(content, wrong_label)

            triplets.append(
                {
                    "id": triplet_id,
                    "sample_id": item["id"],
                    "split": item["split"],
                    "k": k,
                    "anchor": anchor,
                    "positive": positive,
                    "negative": negative,
                    "true_label": true_label,
                    "negative_label": wrong_label,
                    "source": "LaMP2-CDE"
                }
            )

            triplet_id += 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(triplets, f, ensure_ascii=False, indent=2)

    print(f"Saved CDE triplets: {len(triplets)}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nPreview:")
    print(json.dumps(triplets[0], ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
