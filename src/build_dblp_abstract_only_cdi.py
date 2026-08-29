"""Build controlled DBLP abstract-only CDI train/test and triplet files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TRAIN_INPUT = ROOT / "data/profile_candidate/dblp_cdi_sampled_train.json"
TEST_INPUT = ROOT / "data/profile_candidate/dblp_cdi_sampled_test.json"
TRAIN_OUTPUT = ROOT / "data/profile_candidate/dblp_cdi_abstract_only_train.json"
TEST_OUTPUT = ROOT / "data/profile_candidate/dblp_cdi_abstract_only_test.json"
TRIPLET_OUTPUT = (
    ROOT / "data/triplets/cdi_dblp_abstract_only_triplets_train.json"
)
EXPECTED_TRAIN_COUNT = 36_051
EXPECTED_TEST_COUNT = 9_013
PREFIX = "The abstract of "
SEPARATOR = " is that "


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_array(path: Path) -> list[Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError(f"JSON root must be an array: {path}")
    return records


def parse_content(content: str, split_name: str, source_index: int) -> tuple[str, str]:
    if not isinstance(content, str) or not content.startswith(PREFIX):
        raise ValueError(
            f"{split_name} record {source_index} does not use the fixed template."
        )
    payload = content[len(PREFIX):]
    if SEPARATOR not in payload:
        raise ValueError(
            f"{split_name} record {source_index} has no first {SEPARATOR!r}."
        )
    title, abstract = payload.split(SEPARATOR, 1)
    title = title.strip()
    abstract = abstract.strip()
    if not title or not abstract:
        raise ValueError(
            f"{split_name} record {source_index} has an empty title or abstract."
        )
    return title, abstract


def transform_split(
    records: list[Any],
    split_name: str,
) -> tuple[list[dict[str, Any]], int]:
    transformed: list[dict[str, Any]] = []
    failures: list[str] = []
    for source_index, record in enumerate(records):
        try:
            if not isinstance(record, dict):
                raise TypeError("record is not an object")
            title, abstract = parse_content(
                record.get("content"), split_name, source_index
            )
            transformed.append(
                {
                    "source_index": source_index,
                    "title": title,
                    "abstract": abstract,
                    "content": abstract,
                }
            )
        except (TypeError, ValueError) as error:
            failures.append(f"index {source_index}: {error}")
    if failures:
        preview = "; ".join(failures[:10])
        raise RuntimeError(
            f"Failed to parse {len(failures)} {split_name} records: {preview}"
        )
    return transformed, len(failures)


def build_triplets(
    train_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "source_index": record["source_index"],
            "anchor": record["abstract"],
            "positive": record["abstract"],
            "negative": record["abstract"],
        }
        for record in train_records
    ]


def write_json_exclusive(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(records, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def validate_written_outputs(
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    triplets: list[dict[str, Any]],
) -> dict[str, bool]:
    checked_train = load_json_array(TRAIN_OUTPUT)
    checked_test = load_json_array(TEST_OUTPUT)
    checked_triplets = load_json_array(TRIPLET_OUTPUT)
    structured_keys = {"source_index", "title", "abstract", "content"}
    triplet_keys = {"source_index", "anchor", "positive", "negative"}
    return {
        "train_exactly_preserved": checked_train == train_records,
        "test_exactly_preserved": checked_test == test_records,
        "triplets_exactly_preserved": checked_triplets == triplets,
        "structured_fields_complete": all(
            isinstance(record, dict)
            and set(record) == structured_keys
            and record["content"] == record["abstract"]
            for record in checked_train + checked_test
        ),
        "triplet_fields_complete": all(
            isinstance(record, dict)
            and set(record) == triplet_keys
            and record["anchor"] == record["positive"] == record["negative"]
            for record in checked_triplets
        ),
    }


def main() -> None:
    targets = (TRAIN_OUTPUT, TEST_OUTPUT, TRIPLET_OUTPUT)
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output(s): "
            + ", ".join(str(path) for path in existing)
        )

    input_hashes = {
        "train": sha256_file(TRAIN_INPUT),
        "test": sha256_file(TEST_INPUT),
    }
    raw_train = load_json_array(TRAIN_INPUT)
    raw_test = load_json_array(TEST_INPUT)
    if len(raw_train) != EXPECTED_TRAIN_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAIN_COUNT} train records, got {len(raw_train)}."
        )
    if len(raw_test) != EXPECTED_TEST_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_COUNT} test records, got {len(raw_test)}."
        )

    train_records, train_failures = transform_split(raw_train, "train")
    test_records, test_failures = transform_split(raw_test, "test")
    triplets = build_triplets(train_records)
    if len(train_records) != EXPECTED_TRAIN_COUNT:
        raise RuntimeError("Structured train record count is invalid.")
    if len(test_records) != EXPECTED_TEST_COUNT:
        raise RuntimeError("Structured test record count is invalid.")
    if len(triplets) != EXPECTED_TRAIN_COUNT:
        raise RuntimeError("Abstract-only triplet count is invalid.")

    write_json_exclusive(TRAIN_OUTPUT, train_records)
    write_json_exclusive(TEST_OUTPUT, test_records)
    write_json_exclusive(TRIPLET_OUTPUT, triplets)

    validations = validate_written_outputs(train_records, test_records, triplets)
    input_unchanged = input_hashes == {
        "train": sha256_file(TRAIN_INPUT),
        "test": sha256_file(TEST_INPUT),
    }
    validations["input_files_unchanged"] = input_unchanged
    if not all(validations.values()):
        raise RuntimeError(f"Output validation failed: {validations}")

    report = {
        "train_parsed": len(train_records),
        "test_parsed": len(test_records),
        "triplets": len(triplets),
        "train_parse_failures": train_failures,
        "test_parse_failures": test_failures,
        "field_validation": validations,
        "sha256": {
            "train_input": input_hashes["train"],
            "test_input": input_hashes["test"],
            "train_output": sha256_file(TRAIN_OUTPUT),
            "test_output": sha256_file(TEST_OUTPUT),
            "triplet_output": sha256_file(TRIPLET_OUTPUT),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
