"""Build text-level RoCR CDE triplets from MovieLens labeled profiles.

The positive text is not stored because it is exactly equal to the anchor.
This script performs no tokenization, embedding, Torch, or model operations.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILES = ROOT / "data/profile/movielens_cde_labeled_profile.json"
DEFAULT_LABEL_POOL = ROOT / "data/labels/movielens_cde_label_pool_v2.json"
DEFAULT_OUTPUT = ROOT / "data/triplets/content_triplets.json"
DEFAULT_REPORT = ROOT / "logs/content_triplets_build_report.json"
DEFAULT_SEED = 20260805
DEFAULT_K = 5
LABEL_SEPARATOR = "\n\nLabel:\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build text-only MovieLens CDE anchor/negative triplets."
    )
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--label-pool", type=Path, default=DEFAULT_LABEL_POOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def normalize_label(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("Label values must be strings.")
    label = value.strip().lower()
    if not label:
        raise ValueError("Labels must not be empty.")
    return label


def split_labeled_text(text: str) -> tuple[str, str]:
    """Split ``content + Label + label`` using the final label separator."""
    if not isinstance(text, str) or LABEL_SEPARATOR not in text:
        raise ValueError("Labeled text does not contain the label separator.")
    content, label = text.rsplit(LABEL_SEPARATOR, 1)
    if not label:
        raise ValueError("Labeled text contains an empty label.")
    return content, label


def extract_label_pool(raw_pool: Any) -> list[str]:
    """Extract eligible wrong labels from the v2 object-list label pool."""
    if not isinstance(raw_pool, list):
        raise ValueError("MovieLens label pool must be a JSON list.")

    labels: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_pool):
        if not isinstance(item, dict):
            raise ValueError(
                f"Label-pool record {index} must be a JSON object."
            )
        missing = {
            field
            for field in ("label", "allow_negative_sampling")
            if field not in item
        }
        if missing:
            raise ValueError(
                f"Label-pool record {index} is missing required fields: "
                f"{sorted(missing)}"
            )
        if not isinstance(item["allow_negative_sampling"], bool):
            raise ValueError(
                f"Label-pool record {index} has a non-boolean "
                "allow_negative_sampling value."
            )
        label = normalize_label(item["label"])
        if item.get("allow_negative_sampling", False) and label not in seen:
            labels.append(label)
            seen.add(label)
    if not labels:
        raise ValueError("No labels allow negative sampling.")
    return labels


def validate_profiles(raw_profiles: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_profiles, list):
        raise TypeError("Labeled profile input must be a JSON array.")
    profiles: list[dict[str, Any]] = []
    for index, record in enumerate(raw_profiles):
        if not isinstance(record, dict):
            raise TypeError(f"Profile {index} is not a JSON object.")
        content = record.get("content")
        metadata = record.get("metadata")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Profile {index} has invalid content.")
        normalize_label(record.get("label"))
        if not isinstance(metadata, dict):
            raise ValueError(f"Profile {index} has invalid metadata.")
        if metadata.get("movie_id") in (None, ""):
            raise ValueError(f"Profile {index} has no movie_id.")
        profiles.append(record)
    return profiles


def main() -> None:
    args = parse_args()
    if args.k <= 0:
        raise ValueError("--k must be a positive integer.")

    profiles = validate_profiles(load_json(args.profiles))
    raw_label_pool = load_json(args.label_pool)
    label_pool = extract_label_pool(raw_label_pool)
    label_pool_set = {
        normalize_label(item["label"]) for item in raw_label_pool
    }
    rng = random.Random(args.seed)

    movie_ids = [str(item["metadata"]["movie_id"]) for item in profiles]
    duplicate_movie_id_count = sum(
        count - 1 for count in Counter(movie_ids).values() if count > 1
    )
    if duplicate_movie_id_count:
        raise ValueError(
            f"Input contains {duplicate_movie_id_count} duplicate movie_id values."
        )

    triplets: list[dict[str, str]] = []
    expected: list[tuple[str, str, str, str]] = []
    true_labels: set[str] = set()
    negative_labels: set[str] = set()

    for profile in profiles:
        movie_id = str(profile["metadata"]["movie_id"])
        content = profile["content"].rstrip()
        true_label = normalize_label(profile["label"])
        if true_label not in label_pool_set:
            raise ValueError(
                f"movie_id={movie_id}, true_label={true_label!r} "
                "does not belong to the label pool."
            )
        wrong_label_candidates = [
            label for label in label_pool if label != true_label
        ]
        if len(wrong_label_candidates) < args.k:
            raise ValueError(
                f"movie_id={movie_id} has fewer than {args.k} distinct "
                "wrong-label candidates."
            )

        # random.sample guarantees k distinct negatives for this profile.
        sampled_labels = rng.sample(wrong_label_candidates, args.k)
        anchor = f"{content}{LABEL_SEPARATOR}{true_label}"
        true_labels.add(true_label)
        for wrong_label in sampled_labels:
            negative = f"{content}{LABEL_SEPARATOR}{wrong_label}"
            triplets.append(
                {
                    "movie_id": movie_id,
                    "anchor": anchor,
                    "negative": negative,
                }
            )
            expected.append((movie_id, anchor, negative, wrong_label))
            negative_labels.add(wrong_label)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(triplets, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    json_valid = True
    try:
        checked = load_json(args.output)
        if not isinstance(checked, list):
            json_valid = False
            checked = []
    except (OSError, json.JSONDecodeError):
        checked = []
        json_valid = False

    record_errors: list[dict[str, Any]] = []
    for index, item in enumerate(checked):
        if index >= len(expected):
            record_errors.append(
                {"triplet_index": index, "reason": "unexpected_extra_record"}
            )
            continue
        movie_id, anchor, negative, wrong_label = expected[index]
        try:
            anchor_content, anchor_label = split_labeled_text(
                item.get("anchor", "") if isinstance(item, dict) else ""
            )
            negative_content, negative_label = split_labeled_text(
                item.get("negative", "") if isinstance(item, dict) else ""
            )
            _, original_true_label = split_labeled_text(anchor)
            semantic_valid = (
                anchor_content == negative_content
                and anchor_label == original_true_label
                and negative_label == wrong_label
                and anchor_label != negative_label
            )
        except ValueError:
            semantic_valid = False
        valid = (
            isinstance(item, dict)
            and set(item.keys()) == {"movie_id", "anchor", "negative"}
            and item.get("movie_id") == movie_id
            and item.get("anchor") == anchor
            and item.get("negative") == negative
            and semantic_valid
        )
        if not valid:
            record_errors.append(
                {"triplet_index": index, "movie_id": movie_id}
            )

    validation = {
        "json_valid": json_valid and isinstance(checked, list),
        "required_fields_present": all(
            isinstance(item, dict)
            and set(item) == {"movie_id", "anchor", "negative"}
            for item in checked
        ),
        "all_movie_ids_present": all(
            isinstance(item, dict)
            and item.get("movie_id") not in (None, "")
            for item in checked
        ),
        "anchor_and_negative_labels_valid": not record_errors,
        "triplet_count_matches_profile_count_times_k": (
            len(checked) == len(profiles) * args.k
        ),
        "input_movie_id_duplicate_count": duplicate_movie_id_count,
    }

    report = {
        "input_profile_count": len(profiles),
        "output_triplet_count": len(checked),
        "k": args.k,
        "seed": args.seed,
        "label_pool_size": len(label_pool),
        "unique_true_label_count": len(true_labels),
        "unique_negative_label_count": len(negative_labels),
        "duplicate_movie_id_count": duplicate_movie_id_count,
        "json_valid": validation["json_valid"],
        "validation": validation,
        "validation_error_count": len(record_errors),
        "validation_error_examples": record_errors[:100],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    checks_passed = (
        validation["json_valid"]
        and validation["required_fields_present"]
        and validation["all_movie_ids_present"]
        and validation["anchor_and_negative_labels_valid"]
        and validation["triplet_count_matches_profile_count_times_k"]
        and validation["input_movie_id_duplicate_count"] == 0
    )
    if not checks_passed:
        raise RuntimeError(f"Triplet validation failed: {validation}")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
