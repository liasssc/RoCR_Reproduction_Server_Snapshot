"""Add wrong-label sampling eligibility to the MovieLens CDE label pool."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/labels/movielens_cde_label_pool.json"
OUTPUT = ROOT / "data/labels/movielens_cde_label_pool_v2.json"
REPORT = ROOT / "logs/movielens_cde_label_pool_v2_report.json"
PROFILE = ROOT / "data/profile/movielens_cde_labeled_profile.json"

# Conservative, reusable movie genres, themes, and styles present in v1.
NEGATIVE_SAMPLING_LABELS = {
    "action",
    "adventure",
    "alien",
    "animation",
    "anthology",
    "biography",
    "black humor",
    "children",
    "comedy",
    "coming of age",
    "courtroom",
    "courtroom drama",
    "crime",
    "cult classic",
    "dark comedy",
    "dark fantasy",
    "documentary",
    "drama",
    "dystopia",
    "fake documentary",
    "family",
    "fantasy",
    "film noir",
    "gangster",
    "global warming",
    "heist",
    "history",
    "horror",
    "military",
    "melodrama",
    "musical",
    "mystery",
    "neo-noir",
    "noir",
    "organized crime",
    "period drama",
    "politics",
    "post-apocalyptic",
    "psychodrama",
    "psychological",
    "psychological drama",
    "psychology",
    "religion",
    "romance",
    "road movie",
    "satire",
    "sci fi",
    "sci-fi",
    "science fiction",
    "screwball comedy",
    "slapstick comedy",
    "social issues",
    "sports",
    "stand-up comedy",
    "surreal",
    "survival",
    "supernatural",
    "suspense",
    "thriller",
    "time travel",
    "war",
    "western",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    input_hash_before = sha256(INPUT)
    profile_hash_before = sha256(PROFILE)
    with INPUT.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError("Input label pool must be a JSON array.")

    output_records: list[dict] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Label record {index} is not an object.")
        label = record.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Label record {index} has an invalid label.")
        enriched = dict(record)
        enriched["allow_negative_sampling"] = (
            label.strip().lower() in NEGATIVE_SAMPLING_LABELS
        )
        output_records.append(enriched)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as stream:
        json.dump(output_records, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    json_valid = True
    try:
        with OUTPUT.open("r", encoding="utf-8") as stream:
            checked = json.load(stream)
    except (OSError, json.JSONDecodeError):
        checked = []
        json_valid = False

    unchanged_original_fields = (
        isinstance(checked, list)
        and len(checked) == len(records)
        and all(
            {
                key: value
                for key, value in output_record.items()
                if key != "allow_negative_sampling"
            }
            == input_record
            for input_record, output_record in zip(records, checked)
        )
    )
    true_records = [
        record for record in checked
        if isinstance(record, dict)
        and record.get("allow_negative_sampling") is True
    ]
    false_records = [
        record for record in checked
        if isinstance(record, dict)
        and record.get("allow_negative_sampling") is False
    ]

    def ranked_top_50(items: list[dict]) -> list[dict]:
        indexed = list(enumerate(items))
        indexed.sort(
            key=lambda pair: (
                -int(pair[1].get("frequency", 0)),
                pair[0],
            )
        )
        return [record for _, record in indexed[:50]]

    input_hash_after = sha256(INPUT)
    profile_hash_after = sha256(PROFILE)
    validation = {
        "json_valid": json_valid and isinstance(checked, list),
        "record_count_preserved": len(checked) == len(records),
        "all_original_labels_preserved": unchanged_original_fields,
        "only_allow_negative_sampling_added": unchanged_original_fields,
        "allow_negative_sampling_is_boolean": all(
            isinstance(record, dict)
            and isinstance(record.get("allow_negative_sampling"), bool)
            for record in checked
        ),
        "input_label_pool_unchanged": input_hash_before == input_hash_after,
        "labeled_profile_unchanged": profile_hash_before == profile_hash_after,
    }
    report = {
        "total_labels": len(checked),
        "allow_negative_sampling_true_count": len(true_records),
        "allow_negative_sampling_false_count": len(false_records),
        "true_list_top_50": ranked_top_50(true_records),
        "false_list_top_50": ranked_top_50(false_records),
        "validation": validation,
        "input_sha256_before": input_hash_before,
        "input_sha256_after": input_hash_after,
        "profile_sha256_before": profile_hash_before,
        "profile_sha256_after": profile_hash_after,
        "output_sha256": sha256(OUTPUT),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    if not all(validation.values()):
        raise RuntimeError(f"Label-pool v2 validation failed: {validation}")
    print(json.dumps({
        "output": str(OUTPUT),
        "true_count": len(true_records),
        "false_count": len(false_records),
        "validation": validation,
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
