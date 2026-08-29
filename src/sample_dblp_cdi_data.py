"""Reservoir-sample DBLP CDI content records from a large JSON array."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data/profile_candidate/dblp_cdi_content_records.json"
OUTPUT_PATH = ROOT / "data/profile_candidate/dblp_cdi_sampled.json"
REPORT_PATH = ROOT / "logs/dblp_cdi_sampling_report.json"

# Match the 45,064 unique CDE raw MovieLens profiles. This target is based on
# the raw profile count, not the k=5 augmented CDE triplet count.
TARGET_SAMPLE_COUNT = 45064
SEED = 42
READ_CHUNK_SIZE = 1024 * 1024


def iter_json_array(
    stream: TextIO,
    *,
    chunk_size: int = READ_CHUNK_SIZE,
) -> Iterator[Any]:
    """Incrementally decode values from a top-level JSON array.

    The buffer retains at most the unparsed part of the current value, so
    memory use does not grow with the total input size. Individual objects may
    span any number of lines or read chunks.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    eof = False
    array_started = False

    def refill() -> bool:
        nonlocal buffer, position, eof
        if eof:
            return False
        buffer = buffer[position:]
        position = 0
        chunk = stream.read(chunk_size)
        if chunk:
            buffer += chunk
            return True
        eof = True
        return False

    while True:
        while position >= len(buffer) and refill():
            pass
        while position < len(buffer) and buffer[position].isspace():
            position += 1

        if not array_started:
            if position >= len(buffer):
                if eof:
                    raise ValueError("Input JSON is empty.")
                continue
            if buffer[position] != "[":
                raise ValueError("Input JSON root must be an array.")
            position += 1
            array_started = True
            continue

        while True:
            while position >= len(buffer) and refill():
                pass
            while position < len(buffer) and (
                buffer[position].isspace() or buffer[position] == ","
            ):
                position += 1
            if position < len(buffer):
                break
            if eof:
                raise ValueError("Input JSON array is not closed.")

        if buffer[position] == "]":
            position += 1
            while True:
                while position >= len(buffer) and refill():
                    pass
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer):
                    raise ValueError("Unexpected data after top-level array.")
                if eof:
                    return

        while True:
            try:
                value, end_position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as error:
                if refill():
                    continue
                raise ValueError(
                    "Invalid or truncated JSON value in input array."
                ) from error
            position = end_position
            yield value
            break


def reservoir_sample(
    path: Path,
    target_count: int,
    rng: random.Random,
) -> tuple[list[dict[str, str]], int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"CDI input file not found: {path}")

    reservoir: list[dict[str, str]] = []
    valid_count = 0
    invalid_count = 0

    with path.open("r", encoding="utf-8") as stream:
        for record in iter_json_array(stream):
            if not isinstance(record, dict):
                invalid_count += 1
                continue
            content = record.get("content")
            if not isinstance(content, str) or not content.strip():
                invalid_count += 1
                continue

            valid_count += 1
            sampled_record = {"content": content}
            if valid_count <= target_count:
                reservoir.append(sampled_record)
                continue

            replacement_number = rng.randint(1, valid_count)
            if replacement_number <= target_count:
                reservoir[replacement_number - 1] = sampled_record

    if valid_count < target_count:
        raise RuntimeError(
            "Valid CDI record count is below target sample count: "
            f"valid={valid_count}, target={target_count}."
        )
    if len(reservoir) != target_count:
        raise RuntimeError(
            "Reservoir size does not match target sample count: "
            f"actual={len(reservoir)}, target={target_count}."
        )

    rng.shuffle(reservoir)
    return reservoir, valid_count, invalid_count


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> None:
    rng = random.Random(SEED)
    reservoir, valid_count, invalid_count = reservoir_sample(
        INPUT_PATH,
        TARGET_SAMPLE_COUNT,
        rng,
    )
    actual_sampled_count = len(reservoir)
    if actual_sampled_count != TARGET_SAMPLE_COUNT:
        raise RuntimeError(
            "Actual sampled count does not equal target sample count."
        )

    write_json(OUTPUT_PATH, reservoir)
    report = {
        "total_valid_records_scanned": valid_count,
        "invalid_records_skipped": invalid_count,
        "target_sample_count": TARGET_SAMPLE_COUNT,
        "actual_sampled_count": actual_sampled_count,
        "seed": SEED,
        "input_file": str(INPUT_PATH.relative_to(ROOT)),
        "output_file": str(OUTPUT_PATH.relative_to(ROOT)),
    }
    write_json(REPORT_PATH, report)

    print(f"Total valid CDI records scanned: {valid_count}")
    print(f"Invalid records skipped: {invalid_count}")
    print(f"Target sample count: {TARGET_SAMPLE_COUNT}")
    print(f"Actual sampled count: {actual_sampled_count}")
    print(f"Random seed: {SEED}")


if __name__ == "__main__":
    main()
