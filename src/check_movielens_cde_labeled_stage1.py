"""Audit the first 20 MovieLens CDE labeled-profile batches without mutation."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data/profile_candidate/movielens_cde_labeled_batches"
OUTPUT = ROOT / "logs/movielens_cde_labeled_stage1_check_report.json"
EXPECTED_BATCHES = 20
INPUT_MOVIES_PER_BATCH = 500

GENRE = {
    "action", "comedy", "crime", "drama", "horror", "romance", "sci-fi",
    "thriller", "animation", "documentary", "war",
}
THEME = {"history", "politics", "coming of age", "family"}
STYLE = {"film noir", "neo-noir", "satire", "surreal", "road movie"}


def semantic_key(label: str) -> str:
    value = re.sub(r"\s+", " ", label.strip().casefold()).replace("_", " ")
    aliases = {
        "film-noir": "film noir",
        "science fiction": "sci-fi",
        "science-fiction": "sci-fi",
        "scifi": "sci-fi",
        "neo noir": "neo-noir",
    }
    return aliases.get(value, value)


def main() -> None:
    paths = [
        INPUT_DIR / f"batch_{index:04d}_cde_labeled.json"
        for index in range(1, EXPECTED_BATCHES + 1)
    ]
    missing = [path.name for path in paths if not path.exists()]
    json_errors: list[dict] = []
    schema_errors: list[dict] = []
    records: list[tuple[int, int, dict]] = []
    batch_output_counts: dict[str, int] = {}

    for batch_number, path in enumerate(paths, 1):
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as stream:
                batch = json.load(stream)
            if not isinstance(batch, list):
                raise ValueError("Top-level JSON value is not an array.")
        except (OSError, json.JSONDecodeError, ValueError) as error:
            json_errors.append({"file": path.name, "error": str(error)})
            continue
        batch_output_counts[path.name] = len(batch)
        for position, record in enumerate(batch):
            records.append((batch_number, position, record))
            valid = (
                isinstance(record, dict)
                and list(record.keys()) == ["source", "content", "label", "metadata"]
                and record.get("source") == "movielens"
                and isinstance(record.get("content"), str)
                and bool(record.get("content"))
                and isinstance(record.get("label"), str)
                and isinstance(record.get("metadata"), dict)
                and list(record["metadata"].keys()) == ["movie_id"]
                and record["metadata"].get("movie_id") not in (None, "")
            )
            if not valid:
                schema_errors.append({
                    "file": path.name,
                    "record_index": position,
                    "movie_id": (
                        record.get("metadata", {}).get("movie_id")
                        if isinstance(record, dict)
                        and isinstance(record.get("metadata"), dict)
                        else None
                    ),
                })

    labels = [
        record.get("label", "")
        for _, _, record in records
        if isinstance(record, dict) and isinstance(record.get("label"), str)
    ]
    label_frequency = Counter(labels)
    empty_label_count = sum(not label.strip() for label in labels)
    case_groups: dict[str, set[str]] = defaultdict(set)
    semantic_groups: dict[str, set[str]] = defaultdict(set)
    for label in labels:
        case_groups[label.casefold()].add(label)
        semantic_groups[semantic_key(label)].add(label)
    case_duplicates = {
        key: sorted(values)
        for key, values in case_groups.items()
        if len(values) > 1
    }
    semantic_duplicates = {
        key: sorted(values)
        for key, values in semantic_groups.items()
        if len(values) > 1
    }

    movie_entries: list[tuple[int, int, str]] = []
    for batch_number, position, record in records:
        if (
            isinstance(record, dict)
            and isinstance(record.get("metadata"), dict)
            and record["metadata"].get("movie_id") not in (None, "")
        ):
            movie_entries.append(
                (batch_number, position, str(record["metadata"]["movie_id"]))
            )
    movie_ids = [entry[2] for entry in movie_entries]
    movie_id_frequency = Counter(movie_ids)
    duplicate_movie_ids = sorted(
        movie_id for movie_id, count in movie_id_frequency.items() if count > 1
    )
    locations: dict[str, set[int]] = defaultdict(set)
    for batch_number, _, movie_id in movie_entries:
        locations[movie_id].add(batch_number)
    cross_batch_overlap = sorted(
        movie_id for movie_id, batches in locations.items() if len(batches) > 1
    )

    order_anomalies: list[dict] = []
    previous_numeric_id: int | None = None
    for batch_number, position, movie_id in movie_entries:
        if movie_id.isdigit():
            numeric_id = int(movie_id)
            if previous_numeric_id is not None and numeric_id <= previous_numeric_id:
                order_anomalies.append({
                    "batch": batch_number,
                    "record_index": position,
                    "movie_id": movie_id,
                    "previous_movie_id": str(previous_numeric_id),
                })
            previous_numeric_id = numeric_id

    normalized_frequency = Counter(
        semantic_key(label) for label in labels if label.strip()
    )
    category_counts = {
        "genre": sum(count for label, count in normalized_frequency.items() if label in GENRE),
        "theme": sum(count for label, count in normalized_frequency.items() if label in THEME),
        "style": sum(count for label, count in normalized_frequency.items() if label in STYLE),
    }
    category_label_counts = {
        "genre": {label: normalized_frequency[label] for label in sorted(GENRE)},
        "theme": {label: normalized_frequency[label] for label in sorted(THEME)},
        "style": {label: normalized_frequency[label] for label in sorted(STYLE)},
    }

    total_profiles = len(records)
    total_input_movies = EXPECTED_BATCHES * INPUT_MOVIES_PER_BATCH
    deletion_ratio = (
        (total_input_movies - total_profiles) / total_input_movies
        if total_input_movies else 0.0
    )
    data_size_status = "sufficient" if total_profiles >= 3000 else "insufficient"
    schema_all_passed = not missing and not json_errors and not schema_errors
    label_count_reasonable = 2 <= len(normalized_frequency) <= 500
    ready = (
        data_size_status == "sufficient"
        and schema_all_passed
        and empty_label_count == 0
        and not duplicate_movie_ids
        and label_count_reasonable
    )
    recommended_next_step = (
        "label_pool_merge" if ready else "continue_sampling"
    )

    report = {
        "data_scale": {
            "batch_count": len(batch_output_counts),
            "expected_batch_count": EXPECTED_BATCHES,
            "total_input_movie_count": total_input_movies,
            "total_output_cde_profile_count": total_profiles,
            "average_output_per_batch": (
                total_profiles / len(batch_output_counts)
                if batch_output_counts else 0.0
            ),
            "deleted_count": total_input_movies - total_profiles,
            "deletion_ratio": deletion_ratio,
            "data_size_status": data_size_status,
            "batch_output_counts": batch_output_counts,
        },
        "schema_validation": {
            "json_valid": not json_errors,
            "schema_all_passed": schema_all_passed,
            "missing_batches": missing,
            "json_errors": json_errors,
            "schema_error_count": len(schema_errors),
            "schema_error_examples": schema_errors[:100],
        },
        "label_quality": {
            "unique_label_count": len(label_frequency),
            "unique_semantic_label_count": len(normalized_frequency),
            "empty_label_count": empty_label_count,
            "case_duplicate_group_count": len(case_duplicates),
            "case_duplicate_groups": case_duplicates,
            "semantic_duplicate_group_count": len(semantic_duplicates),
            "semantic_duplicate_groups": semantic_duplicates,
            "label_frequency_distribution": dict(
                sorted(label_frequency.items(), key=lambda item: (-item[1], item[0]))
            ),
            "top_50_labels": [
                {"label": label, "count": count}
                for label, count in label_frequency.most_common(50)
            ],
        },
        "label_category_statistics": {
            "category_counts": category_counts,
            "label_counts": category_label_counts,
        },
        "movie_id_validation": {
            "movie_id_count": len(movie_ids),
            "duplicate_movie_id_count": len(duplicate_movie_ids),
            "duplicate_movie_ids": duplicate_movie_ids,
            "cross_batch_overlap_count": len(cross_batch_overlap),
            "cross_batch_overlap_movie_ids": cross_batch_overlap,
            "order_anomaly_count": len(order_anomalies),
            "order_anomaly_examples": order_anomalies[:100],
        },
        "cde_training_scale_estimate": {
            "negative_sampling_k": 5,
            "positive_count": total_profiles,
            "estimated_triplets": total_profiles * 5,
        },
        "final_assessment": {
            "data_size_status": data_size_status,
            "label_count_reasonable": label_count_reasonable,
            "ready_for_labeled_profile_merge": ready,
            "recommended_next_step": recommended_next_step,
            "reason": (
                "CDE profile count, schema, labels, and movie IDs pass merge prerequisites."
                if ready
                else "One or more size, schema, label, or movie-ID checks require attention."
            ),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with OUTPUT.open("r", encoding="utf-8") as stream:
        json.load(stream)
    print(json.dumps({
        "report": str(OUTPUT),
        "batch_count": len(batch_output_counts),
        "total_input_movies": total_input_movies,
        "total_profiles": total_profiles,
        "unique_labels": len(label_frequency),
        "data_size_status": data_size_status,
        "estimated_triplets": total_profiles * 5,
        "recommended_next_step": recommended_next_step,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
