import json
import re
from collections import Counter
from pathlib import Path


INPUT_PATH = Path("data/movie/processed/movie_processed.json")
OUTPUT_PATH = Path("data/movie/processed/movie_processed_clean.json")
REPORT_PATH = Path("data/movie/processed/movie_label_clean_report.json")

MIN_LABEL_FREQ = 2
MAX_WORDS = 4
MIN_LABEL_LEN = 2
MAX_LABEL_LEN = 30


BAD_KEYWORDS = [
    "actor",
    "actress",
    "director",
    "based on",
    "oscar",
    "academy",
    "netflix",
    "dvd",
    "criterion",
    "remake",
    "sequel",
    "franchise",
]


def normalize_label(label):
    label = label.strip()
    label = label.replace("_", " ")
    label = re.sub(r"\s+", " ", label)
    return label


def looks_like_person_name(label):
    words = label.split()

    if len(words) < 2:
        return False

    capitalized = 0

    for w in words:
        if len(w) > 0 and w[0].isupper():
            capitalized += 1

    return capitalized >= 2


def is_good_label(label, freq):
    label_norm = normalize_label(label)
    label_lower = label_norm.lower()

    if freq < MIN_LABEL_FREQ:
        return False, "low_frequency"

    if len(label_lower) < MIN_LABEL_LEN:
        return False, "too_short"

    if len(label_lower) > MAX_LABEL_LEN:
        return False, "too_long"

    if len(label_lower.split()) > MAX_WORDS:
        return False, "too_many_words"

    if any(ch.isdigit() for ch in label_lower):
        return False, "contains_digit"

    if looks_like_person_name(label_norm):
        return False, "looks_like_person_name"

    for bad in BAD_KEYWORDS:
        if bad in label_lower:
            return False, "bad_keyword"

    if re.search(r"[^a-zA-Z\s\-']", label_norm):
        return False, "special_char"

    return True, "kept"


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded samples: {len(data)}")

    for item in data:
        item["label"] = normalize_label(item["label"])

    label_counter = Counter(
        item["label"]
        for item in data
    )

    kept = []
    removed = []

    reason_counter = Counter()

    for item in data:
        label = item["label"]
        freq = label_counter[label]

        ok, reason = is_good_label(
            label,
            freq
        )

        reason_counter[reason] += 1

        if ok:
            kept.append(item)
        else:
            removed.append(
                {
                    "id": item["id"],
                    "content": item["content"],
                    "label": label,
                    "freq": freq,
                    "reason": reason
                }
            )

    kept_labels = Counter(
        item["label"]
        for item in kept
    )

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
            kept,
            f,
            ensure_ascii=False,
            indent=2
        )

    report = {
        "input_samples": len(data),
        "kept_samples": len(kept),
        "removed_samples": len(removed),
        "unique_labels_before": len(label_counter),
        "unique_labels_after": len(kept_labels),
        "remove_reasons": dict(reason_counter),
        "top_kept_labels": kept_labels.most_common(50),
        "removed_examples": removed[:50]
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

    print("Cleaning finished")
    print(f"Kept samples: {len(kept)}")
    print(f"Unique labels after cleaning: {len(kept_labels)}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Report: {REPORT_PATH}")

    print()
    print("Top kept labels:")
    for label, count in kept_labels.most_common(20):
        print(label, count)


if __name__ == "__main__":
    main()
