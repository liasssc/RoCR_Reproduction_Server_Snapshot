"""Build the complete MovieLens CDE label pool from labeled profiles."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/profile/movielens_cde_labeled_profile.json"
OUTPUT = ROOT / "data/labels/movielens_cde_label_pool.json"
REPORT = ROOT / "logs/movielens_cde_label_pool_build_report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_label(value: object) -> str:
    return value.strip().lower() if isinstance(value, str) else ""


def main() -> None:
    input_hash_before = sha256(INPUT)
    with INPUT.open("r", encoding="utf-8") as stream:
        profiles = json.load(stream)
    if not isinstance(profiles, list):
        raise TypeError("Input profile file must contain a JSON array.")

    frequencies: Counter[str] = Counter()
    ordered_unique: list[str] = []
    seen: set[str] = set()
    empty_label_count = 0

    for index, record in enumerate(profiles):
        if not isinstance(record, dict) or "label" not in record:
            raise ValueError(f"Profile {index} has no label field.")
        label = normalize_label(record["label"])
        if not label:
            empty_label_count += 1
            continue
        frequencies[label] += 1
        if label not in seen:
            ordered_unique.append(label)
            seen.add(label)

    label_pool = [{"label": label} for label in ordered_unique]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as stream:
        json.dump(label_pool, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    json_valid = True
    try:
        with OUTPUT.open("r", encoding="utf-8") as stream:
            checked = json.load(stream)
    except (OSError, json.JSONDecodeError):
        checked = []
        json_valid = False

    output_labels = [
        item.get("label")
        for item in checked
        if isinstance(item, dict)
    ]
    output_label_set = set(output_labels)
    missing_profile_labels = sorted(
        label for label in frequencies if label not in output_label_set
    )
    output_duplicate_count = len(output_labels) - len(output_label_set)
    input_hash_after = sha256(INPUT)

    validation = {
        "json_valid": json_valid and isinstance(checked, list),
        "schema_valid": all(
            isinstance(item, dict)
            and set(item.keys()) == {"label"}
            and isinstance(item["label"], str)
            and bool(item["label"])
            for item in checked
        ),
        "all_profile_labels_covered": not missing_profile_labels,
        "missing_profile_labels": missing_profile_labels,
        "output_duplicate_label_count": output_duplicate_count,
        "output_labels_unique": output_duplicate_count == 0,
        "input_file_unchanged": input_hash_before == input_hash_after,
    }
    report = {
        "input_profile_count": len(profiles),
        "unique_label_count": len(ordered_unique),
        "label_total_occurrence_count": sum(frequencies.values()),
        "top_50_label_frequency": [
            {"label": label, "count": count}
            for label, count in frequencies.most_common(50)
        ],
        "empty_label_exists": empty_label_count > 0,
        "empty_label_count": empty_label_count,
        "duplicate_label_exists_in_output": output_duplicate_count > 0,
        "duplicate_label_count_in_output": output_duplicate_count,
        "repeated_label_occurrence_count_in_input": (
            sum(frequencies.values()) - len(frequencies)
        ),
        "validation": validation,
        "input_sha256_before": input_hash_before,
        "input_sha256_after": input_hash_after,
        "output_sha256": sha256(OUTPUT),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    checks_passed = (
        validation["json_valid"]
        and validation["schema_valid"]
        and validation["all_profile_labels_covered"]
        and validation["output_labels_unique"]
        and validation["input_file_unchanged"]
    )
    if not checks_passed:
        raise RuntimeError(f"Label-pool validation failed: {validation}")

    print(json.dumps({
        "output": str(OUTPUT),
        "label_count": len(ordered_unique),
        "validation": validation,
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
