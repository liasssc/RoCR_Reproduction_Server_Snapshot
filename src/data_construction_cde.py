import json
import random
from pathlib import Path

from datasets import load_dataset

# =====================================
# Config
# =====================================

NUM_SAMPLES = 1000
OUTPUT_PATH = "data/triplets/cde_triplets.json"
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# =====================================
# Load Dataset
# =====================================

print("Loading LaMP dataset...")
dataset = load_dataset(
    "alireza7/LaMP-QA",
    "Art_and_Entertainment",
    split=f"train[:{NUM_SAMPLES}]"
)
print(f"Loaded {len(dataset)} samples")

# =====================================
# Collect Labels
# =====================================

all_labels = set()
for item in dataset:
    for p in item["profile"]:
        if "category" in p:
            all_labels.add(p["category"].strip())

all_labels = list(all_labels)
print(f"Found labels: {all_labels}")

# =====================================
# Construct CDE Triplets
# =====================================

triplets = []
triplet_id = 0

for item in dataset:
    profiles = item["profile"]
    for profile in profiles:
        content = profile["text"].strip()
        true_label = profile["category"].strip()

        candidate_labels = [x for x in all_labels if x != true_label]
        if len(candidate_labels) == 0:
            continue

        wrong_label = random.choice(candidate_labels)

        anchor = f"{content}\n\n[LABEL] {true_label}"
        positive = anchor
        negative = f"{content}\n\n[LABEL] {wrong_label}"

        triplets.append({
            "id": triplet_id,
            "anchor": anchor,
            "positive": positive,
            "negative": negative,
            "true_label": true_label,
            "negative_label": wrong_label
        })
        triplet_id += 1

# =====================================
# Save
# =====================================

Path("data/triplets").mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(triplets, f, ensure_ascii=False, indent=2)

print()
print(f"Saved {len(triplets)} triplets")
print(f"Output: {OUTPUT_PATH}")

# =====================================
# Preview
# =====================================

print()
print("=" * 80)
print("Anchor")
print(triplets[0]["anchor"][:1000])
print()
print("Positive")
print(triplets[0]["positive"][:1000])
print()
print("Negative")
print(triplets[0]["negative"][:1000])
print("=" * 80)