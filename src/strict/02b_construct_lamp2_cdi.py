import json
from pathlib import Path


INPUT_PATH = Path("data/lamp2/processed/lamp2_user_based_processed.json")
OUTPUT_PATH = Path("data/lamp2/triplets/lamp2_cdi_triplets_k5.json")

K = 5


def remove_profile_tags(profile):
    parts = []

    for p in profile:
        desc = p.get("description", "").strip()

        if desc:
            parts.append(f"Description: {desc}")

    return "\n".join(parts)


def build_cdi_content(item):
    query = item["input"].strip()
    profile_text = remove_profile_tags(item["profile"])

    return (
        f"[QUERY]\n{query}\n\n"
        f"[PROFILE]\n{profile_text}"
    )


def main():
    print("Loading processed LaMP2 data...")

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded samples: {len(data)}")

    triplets = []
    triplet_id = 0

    for item in data:
        content = build_cdi_content(item)

        if not content.strip():
            continue

        for k in range(K):
            triplets.append(
                {
                    "id": triplet_id,
                    "sample_id": item["id"],
                    "split": item["split"],
                    "k": k,
                    "anchor": content,
                    "positive": content,
                    "negative": content,
                    "source": "LaMP2-CDI"
                }
            )

            triplet_id += 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(triplets, f, ensure_ascii=False, indent=2)

    print(f"Saved CDI triplets: {len(triplets)}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nPreview:")
    print(json.dumps(triplets[0], ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
