"""Merge the first 20 MovieLens CDE labeled batches without transformation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data/profile_candidate/movielens_cde_labeled_batches"
OUTPUT = ROOT / "data/profile/movielens_cde_labeled_profile.json"
REPORT = ROOT / "logs/movielens_cde_labeled_profile_merge_report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    paths = [
        INPUT_DIR / f"batch_{index:04d}_cde_labeled.json"
        for index in range(1, 21)
    ]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing input batches: {missing}")

    hashes_before = {path.name: sha256(path) for path in paths}
    merged: list[dict] = []
    batch_counts: dict[str, int] = {}
    movie_id_batches: dict[str, set[str]] = defaultdict(set)

    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            batch = json.load(stream)
        if not isinstance(batch, list):
            raise ValueError(f"{path.name} is not a JSON array.")
        batch_counts[path.name] = len(batch)
        for record in batch:
            movie_id = str(record["metadata"]["movie_id"])
            movie_id_batches[movie_id].add(path.name)
            merged.append(record)

    input_record_count = sum(batch_counts.values())
    input_movie_ids = [
        str(record["metadata"]["movie_id"]) for record in merged
    ]
    input_id_counter = Counter(input_movie_ids)
    cross_batch_ids = sorted(
        movie_id
        for movie_id, batches in movie_id_batches.items()
        if len(batches) > 1
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as stream:
        json.dump(merged, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    json_valid = True
    try:
        with OUTPUT.open("r", encoding="utf-8") as stream:
            checked = json.load(stream)
    except (OSError, json.JSONDecodeError):
        checked = []
        json_valid = False

    output_movie_ids = [
        str(record["metadata"]["movie_id"]) for record in checked
    ]
    output_id_counter = Counter(output_movie_ids)
    label_counter = Counter(record.get("label") for record in checked)
    hashes_after = {path.name: sha256(path) for path in paths}

    validation = {
        "json_valid": json_valid and isinstance(checked, list),
        "record_count_matches_input_sum": (
            len(checked) == input_record_count
        ),
        "movie_id_unique": all(
            count == 1 for count in output_id_counter.values()
        ),
        "movie_id_coverage_correct": output_movie_ids == input_movie_ids,
        "batch_overlap_count": len(cross_batch_ids),
        "batches_non_overlapping": not cross_batch_ids,
        "all_labels_present": all(
            isinstance(record, dict) and "label" in record
            for record in checked
        ),
        "all_labels_non_empty": all(
            isinstance(record.get("label"), str)
            and bool(record["label"].strip())
            for record in checked
        ),
        "input_batches_unchanged": hashes_before == hashes_after,
    }

    report = {
        "batch_count": len(paths),
        "batch_record_counts": batch_counts,
        "input_record_count": input_record_count,
        "output_record_count": len(checked),
        "movie_id_count": len(output_movie_ids),
        "unique_movie_id_count": len(output_id_counter),
        "duplicate_movie_id_count": sum(
            count - 1 for count in output_id_counter.values() if count > 1
        ),
        "cross_batch_overlap_movie_ids": cross_batch_ids,
        "unique_label_count": len(label_counter),
        "top_50_label_frequency": [
            {"label": label, "count": count}
            for label, count in label_counter.most_common(50)
        ],
        "sha256": {
            "output_file": sha256(OUTPUT),
            "input_files_before": hashes_before,
            "input_files_after": hashes_after,
        },
        "validation": validation,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    with REPORT.open("r", encoding="utf-8") as stream:
        json.load(stream)
    if not all(
        value is True or (key == "batch_overlap_count" and value == 0)
        for key, value in validation.items()
    ):
        raise RuntimeError(f"Merge validation failed: {validation}")

    print(json.dumps({
        "output_file": str(OUTPUT),
        "merged_record_count": len(checked),
        "validation": validation,
        "report_file": str(REPORT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
