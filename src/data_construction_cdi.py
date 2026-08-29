import json
from pathlib import Path

from datasets import load_dataset


# =====================================
# Config
# =====================================

NUM_SAMPLES = 1000

OUTPUT_PATH = "data/triplets/cdi_triplets.json"


# =====================================
# Load HH-RLHF
# =====================================

print("Loading HH-RLHF dataset...")

dataset = load_dataset(
    "Anthropic/hh-rlhf",
    split=f"train[:{NUM_SAMPLES}]"
)

print(f"Loaded {len(dataset)} samples")


# =====================================
# Construct Triplets
# =====================================

triplets = []

for idx, item in enumerate(dataset):

    chosen = item["chosen"].strip()

    rejected = item["rejected"].strip()

    # ------------------------------
    # Paper 3.3.1 CDE Mapping
    #
    # Anchor   = preferred response
    # Positive = anchor duplicate
    # Negative = non-preferred response
    # ------------------------------

    anchor = chosen

    positive = chosen

    negative = rejected

    triplets.append(
        {
            "id": idx,
            "anchor": anchor,
            "positive": positive,
            "negative": negative
        }
    )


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

print(f"\nSaved {len(triplets)} triplets")
print(f"Output: {OUTPUT_PATH}")


# =====================================
# Preview
# =====================================

print("\nExample Triplet")

print("=" * 80)

print("Anchor:")
print(triplets[0]["anchor"][:500])

print("\nPositive:")
print(triplets[0]["positive"][:500])

print("\nNegative:")
print(triplets[0]["negative"][:500])

print("=" * 80)