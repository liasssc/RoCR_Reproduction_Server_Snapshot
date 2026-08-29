import json
import random
from pathlib import Path

from datasets import load_dataset


# =====================================
# Config
# =====================================

DATASET_NAME = "alireza7/LaMP-QA"
DATASET_CONFIG = "Art_and_Entertainment"

NUM_SAMPLES = 5000
MAX_PROFILE_DOCS_PER_SAMPLE = 50

OUTPUT_PATH = "data/triplets/mips_triplets.json"

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


# =====================================
# Load LaMP
# =====================================

print("Loading LaMP dataset...")

dataset = load_dataset(
    DATASET_NAME,
    DATASET_CONFIG,
    split=f"train[:{NUM_SAMPLES}]"
)

print(f"Loaded {len(dataset)} samples")


# =====================================
# Construct MIPS-aligned Triplets
# =====================================

triplets = []
triplet_id = 0

for item in dataset:

    question = item["question"].strip()
    target_category = item["category"].strip()

    profiles = item["profile"][:MAX_PROFILE_DOCS_PER_SAMPLE]

    positive_candidates = []
    negative_candidates = []

    for p in profiles:

        text = p["text"].strip()
        category = p["category"].strip()

        doc_text = (
            f"{text}\n\n"
            f"[LABEL] {category}"
        )

        if category == target_category:
            positive_candidates.append(
                {
                    "text": doc_text,
                    "category": category
                }
            )
        else:
            negative_candidates.append(
                {
                    "text": doc_text,
                    "category": category
                }
            )

    if len(positive_candidates) == 0:
        continue

    if len(negative_candidates) == 0:
        continue

    positive = random.choice(
        positive_candidates
    )

    negative = random.choice(
        negative_candidates
    )

    triplets.append(
        {
            "id": triplet_id,
            "anchor": question,
            "positive": positive["text"],
            "negative": negative["text"],
            "target_category": target_category,
            "negative_category": negative["category"],
            "source": "MIPS"
        }
    )

    triplet_id += 1


# =====================================
# Save
# =====================================

Path("data/triplets").mkdir(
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

print()
print(f"Saved {len(triplets)} MIPS-aligned triplets")
print(f"Output: {OUTPUT_PATH}")


# =====================================
# Preview
# =====================================

print()
print("=" * 80)

print("Anchor / Question:")
print(triplets[0]["anchor"][:800])

print()
print("Positive / Same-category profile:")
print(triplets[0]["positive"][:800])

print()
print("Negative / Different-category profile:")
print(triplets[0]["negative"][:800])

print()
print("Target category:")
print(triplets[0]["target_category"])

print()
print("Negative category:")
print(triplets[0]["negative_category"])

print("=" * 80)