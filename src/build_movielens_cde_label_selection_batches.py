"""Split MovieLens profile candidates into read-only label-selection batches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/profile_candidate/movielens_profile_candidate.json"
OUTPUT_DIR = ROOT / "data/profile_candidate/cde_label_selection_batches"
BATCH_SIZE = 500


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    input_hash_before = sha256(INPUT)
    with INPUT.open("r", encoding="utf-8") as stream:
        records = json.load(stream)

    if not isinstance(records, list):
        raise ValueError("Input must be a JSON array.")

    input_movie_ids: list[str] = []
    projected: list[dict] = []
    for position, record in enumerate(records):
        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"Record {position} has invalid metadata.")
        movie_id = metadata.get("movie_id")
        raw_tags = metadata.get("raw_tags")
        if movie_id in (None, ""):
            raise ValueError(f"Record {position} has no metadata.movie_id.")
        if not isinstance(raw_tags, list):
            raise ValueError(f"Record {position} has invalid metadata.raw_tags.")
        if record.get("source") != "movielens":
            raise ValueError(f"Record {position} has unexpected source.")
        if not isinstance(record.get("content"), str):
            raise ValueError(f"Record {position} has invalid content.")

        input_movie_ids.append(str(movie_id))
        projected.append(
            {
                "source": record["source"],
                "content": record["content"],
                "metadata": {
                    "movie_id": movie_id,
                    "raw_tags": raw_tags,
                },
            }
        )

    duplicate_count = len(input_movie_ids) - len(set(input_movie_ids))
    if duplicate_count:
        raise ValueError(f"Input contains {duplicate_count} duplicate movie_id values.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    batches: list[dict] = []
    output_movie_ids: list[str] = []
    json_valid = True

    for batch_number, start in enumerate(range(0, len(projected), BATCH_SIZE), 1):
        batch = projected[start : start + BATCH_SIZE]
        filename = f"batch_{batch_number:04d}.json"
        path = OUTPUT_DIR / filename
        with path.open("w", encoding="utf-8") as stream:
            json.dump(batch, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        try:
            with path.open("r", encoding="utf-8") as stream:
                checked = json.load(stream)
        except (OSError, json.JSONDecodeError):
            json_valid = False
            checked = []
        output_movie_ids.extend(
            str(item["metadata"]["movie_id"]) for item in checked
        )
        batches.append({"file": filename, "count": len(batch)})

    output_duplicates = len(output_movie_ids) - len(set(output_movie_ids))
    coverage_complete = (
        len(output_movie_ids) == len(input_movie_ids)
        and set(output_movie_ids) == set(input_movie_ids)
    )
    input_hash_after = sha256(INPUT)
    validation = {
        "movie_id_coverage_complete": coverage_complete,
        "input_movie_id_duplicate_count": duplicate_count,
        "output_movie_id_duplicate_count": output_duplicates,
        "batches_non_overlapping": output_duplicates == 0,
        "json_valid": json_valid,
        "input_file_unchanged": input_hash_before == input_hash_after,
    }

    index = {
        "batch_count": len(batches),
        "batch_size": BATCH_SIZE,
        "batches": batches,
        "total_records": len(records),
        "input_file_sha256": input_hash_before,
        "validation": validation,
    }
    index_path = OUTPUT_DIR / "index.json"
    with index_path.open("w", encoding="utf-8") as stream:
        json.dump(index, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    with index_path.open("r", encoding="utf-8") as stream:
        json.load(stream)
    if not (
        coverage_complete
        and duplicate_count == 0
        and output_duplicates == 0
        and json_valid
        and input_hash_before == input_hash_after
    ):
        raise RuntimeError(f"Batch validation failed: {validation}")

    print(json.dumps(index, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
