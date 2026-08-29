import json
from collections import Counter
from pathlib import Path


BASE_DIR = Path("data/lamp2/user_based")
OUTPUT_DIR = Path("data/lamp2/processed")

TRAIN_INPUTS = BASE_DIR / "train_inputs.json"
TRAIN_OUTPUTS = BASE_DIR / "train_outputs.json"
VAL_INPUTS = BASE_DIR / "validation_inputs.json"
VAL_OUTPUTS = BASE_DIR / "validation_outputs.json"
TEST_INPUTS = BASE_DIR / "test_inputs.json"
TEST_OUTPUTS = BASE_DIR / "test_outputs.json"

OUTPUT_PATH = OUTPUT_DIR / "lamp2_user_based_processed.json"
REPORT_PATH = OUTPUT_DIR / "lamp2_user_based_report.json"


def build_profile_text(profile):
    lines = []

    for item in profile:
        tag = item.get("tag", "").strip()
        desc = item.get("description", "").strip()

        parts = []

        if tag:
            parts.append(f"Tag: {tag}")

        if desc:
            parts.append(f"Description: {desc}")

        if parts:
            lines.append(" | ".join(parts))

    return "\n".join(lines)


def build_content(query, profile_text):
    query = query.strip()
    profile_text = profile_text.strip()

    if profile_text:
        return (
            f"[QUERY]\n{query}\n\n"
            f"[PROFILE]\n{profile_text}"
        )

    return f"[QUERY]\n{query}"


def load_split(split_name, input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        inputs = json.load(f)

    with open(output_path, "r", encoding="utf-8") as f:
        outputs = json.load(f)

    gold_map = {
        item["id"]: item["output"]
        for item in outputs["golds"]
    }

    processed = []

    for item in inputs:
        sample_id = item["id"]
        query = item["input"]
        profile = item.get("profile", [])

        label = gold_map.get(sample_id)

        if label is None:
            continue

        profile_text = build_profile_text(profile)
        content = build_content(query, profile_text)

        processed.append(
            {
                "id": sample_id,
                "split": split_name,
                "input": query,
                "label": label,
                "profile": profile,
                "profile_text": profile_text,
                "content_cde": content,
                "content_cdi": content
            }
        )

    return processed


def main():
    print("Processing LaMP 2 user-based dataset...")

    train_data = load_split(
        "train",
        TRAIN_INPUTS,
        TRAIN_OUTPUTS
    )

    val_data = load_split(
        "validation",
        VAL_INPUTS,
        VAL_OUTPUTS
    )

    test_data = load_split(
        "test",
        TEST_INPUTS,
        TEST_OUTPUTS
    )

    all_data = train_data + val_data + test_data

    label_counter = Counter(
        item["label"]
        for item in all_data
    )

    split_counter = Counter(
        item["split"]
        for item in all_data
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            all_data,
            f,
            ensure_ascii=False,
            indent=2
        )

    report = {
        "total_samples": len(all_data),
        "split_counts": dict(split_counter),
        "unique_labels": len(label_counter),
        "label_distribution": label_counter.most_common(),
        "example_sample": all_data[0] if all_data else None
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved processed data: {OUTPUT_PATH}")
    print(f"Saved report: {REPORT_PATH}")
    print(f"Total samples: {len(all_data)}")
    print(f"Split counts: {dict(split_counter)}")
    print(f"Unique labels: {len(label_counter)}")
    print("Top labels:")
    for label, count in label_counter.most_common(20):
        print(label, count)


if __name__ == "__main__":
    main()
