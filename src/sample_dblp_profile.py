#!/usr/bin/env python3
"""Filter and uniformly sample the existing DBLP profile candidate file.

The script never reads the raw DBLP TAR and never modifies the input candidate.
It performs two streaming passes to keep memory use independent of text size.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, TextIO


DEFAULT_INPUT = Path("data/profile_candidate/dblp_profile.json")
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/dblp_profile_sampled.json"
)
DEFAULT_REPORT = Path("logs/dblp_profile_sampling_report.json")
RANDOM_SEED = 20260803
SAMPLE_SIZE = 400_000
MIN_CONTENT_LENGTH = 100
PREVIEW_COUNT = 10
PROGRESS_EVERY = 1_000_000


class JsonArrayStream:
    """Incrementally decode a top-level JSON array."""

    def __init__(self, handle: TextIO, chunk_size: int = 1024 * 1024) -> None:
        self.handle = handle
        self.chunk_size = chunk_size
        self.decoder = json.JSONDecoder()
        self.buffer = ""
        self.position = 0
        self.eof = False

    def _read_more(self) -> bool:
        chunk = self.handle.read(self.chunk_size)
        if chunk == "":
            self.eof = True
            return False
        if self.position:
            self.buffer = self.buffer[self.position :] + chunk
            self.position = 0
        else:
            self.buffer += chunk
        return True

    def _ensure_character(self) -> bool:
        while self.position >= len(self.buffer):
            if not self._read_more():
                return False
        return True

    def _skip_whitespace(self) -> None:
        while True:
            while self.position < len(self.buffer) and self.buffer[
                self.position
            ].isspace():
                self.position += 1
            if self.position < len(self.buffer) or not self._read_more():
                return

    def __iter__(self) -> Iterator[Any]:
        self._skip_whitespace()
        if not self._ensure_character() or self.buffer[self.position] != "[":
            raise ValueError("input JSON root must be an array")
        self.position += 1

        while True:
            self._skip_whitespace()
            if not self._ensure_character():
                raise ValueError("unexpected end of input JSON array")
            if self.buffer[self.position] == "]":
                return
            if self.buffer[self.position] == ",":
                self.position += 1
                self._skip_whitespace()

            while True:
                try:
                    value, end = self.decoder.raw_decode(
                        self.buffer, self.position
                    )
                except json.JSONDecodeError as error:
                    if self.eof:
                        raise ValueError(
                            f"incomplete or invalid JSON item: {error.msg}"
                        ) from error
                    if self.position:
                        self.buffer = self.buffer[self.position :]
                        self.position = 0
                    self._read_more()
                else:
                    self.position = end
                    yield value
                    if self.position > self.chunk_size:
                        self.buffer = self.buffer[self.position :]
                        self.position = 0
                    break


def iter_json_array_binary(handle: BinaryIO) -> Iterator[Any]:
    text_handle = io.TextIOWrapper(handle, encoding="utf-8")
    yield from JsonArrayStream(text_handle)


@dataclass
class Reservoir:
    """Fixed-seed reservoir sampler for report previews."""

    limit: int
    rng: random.Random
    seen: int = 0
    values: list[dict[str, str]] = field(default_factory=list)

    def add(self, value: Mapping[str, str]) -> None:
        self.seen += 1
        copied = dict(value)
        if len(self.values) < self.limit:
            self.values.append(copied)
            return
        replacement = self.rng.randrange(self.seen)
        if replacement < self.limit:
            self.values[replacement] = copied


def validate_record(record: Any, index: int) -> tuple[str, str]:
    if not isinstance(record, Mapping):
        raise TypeError(f"input record {index} must be an object")
    profile_id = record.get("profile_id")
    content = record.get("content")
    if not isinstance(profile_id, str):
        raise TypeError(
            f"input record {index}.profile_id must be a string"
        )
    if not isinstance(content, str):
        raise TypeError(
            f"input record {index}.content must be a string"
        )
    return profile_id, content


def first_pass(input_path: Path) -> tuple[int, int]:
    """Count all records and records surviving the length rule."""

    original_count = 0
    eligible_count = 0
    with input_path.open("rb") as handle:
        for original_count, record in enumerate(
            iter_json_array_binary(handle), start=1
        ):
            _, content = validate_record(record, original_count)
            if len(content) >= MIN_CONTENT_LENGTH:
                eligible_count += 1
            if original_count % PROGRESS_EVERY == 0:
                print(
                    f"first pass records: {original_count}", flush=True
                )
    return original_count, eligible_count


def write_item(
    handle: TextIO, item: Mapping[str, str], is_first: bool
) -> None:
    if not is_first:
        handle.write(",\n")
    handle.write("  ")
    json.dump(item, handle, ensure_ascii=False)


def second_pass(
    input_path: Path,
    output_path: Path,
    selected_eligible_indices: set[int],
) -> tuple[int, int, list[dict[str, str]]]:
    """Write selected eligible records in their original input order."""

    temporary_output = output_path.with_name(f".{output_path.name}.tmp")
    eligible_index = 0
    sampled_count = 0
    total_sampled_content_length = 0
    preview_sampler = Reservoir(
        PREVIEW_COUNT, random.Random(RANDOM_SEED + 1)
    )

    try:
        with input_path.open("rb") as input_handle, temporary_output.open(
            "w", encoding="utf-8"
        ) as output_handle:
            output_handle.write("[\n")
            for record_index, record in enumerate(
                iter_json_array_binary(input_handle), start=1
            ):
                profile_id, content = validate_record(
                    record, record_index
                )
                if len(content) < MIN_CONTENT_LENGTH:
                    if record_index % PROGRESS_EVERY == 0:
                        print(
                            f"second pass records: {record_index}",
                            flush=True,
                        )
                    continue

                if eligible_index in selected_eligible_indices:
                    sampled_count += 1
                    item = {
                        "profile_id": profile_id,
                        "content": content,
                    }
                    write_item(
                        output_handle,
                        item,
                        is_first=sampled_count == 1,
                    )
                    total_sampled_content_length += len(content)
                    preview_sampler.add(item)
                eligible_index += 1

                if record_index % PROGRESS_EVERY == 0:
                    print(
                        f"second pass records: {record_index}",
                        flush=True,
                    )
            output_handle.write("\n]\n")
        temporary_output.replace(output_path)
    except BaseException:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    return (
        sampled_count,
        total_sampled_content_length,
        preview_sampler.values,
    )


def sample(
    input_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    original_count, eligible_count = first_pass(input_path)
    if eligible_count < SAMPLE_SIZE:
        raise ValueError(
            f"only {eligible_count} records survive length filtering; "
            f"cannot sample {SAMPLE_SIZE}"
        )

    selected_indices = set(
        random.Random(RANDOM_SEED).sample(
            range(eligible_count), SAMPLE_SIZE
        )
    )
    sampled_count, total_length, previews = second_pass(
        input_path, output_path, selected_indices
    )
    if sampled_count != SAMPLE_SIZE:
        raise ValueError(
            f"expected {SAMPLE_SIZE} sampled records; wrote {sampled_count}"
        )

    report: dict[str, Any] = {
        "input_file": str(input_path.resolve()),
        "output_file": str(output_path.resolve()),
        "original_candidate_count": original_count,
        "minimum_content_length_characters": MIN_CONTENT_LENGTH,
        "length_filter_deleted_count": (
            original_count - eligible_count
        ),
        "eligible_after_length_filter_count": eligible_count,
        "final_sample_count": sampled_count,
        "average_sampled_content_length_characters": (
            total_length / sampled_count
        ),
        "random_seed": RANDOM_SEED,
        "sampling_method": (
            "Uniform sample without replacement from indices of all records "
            "with content length >= 100; output retains input order."
        ),
        "output_fields": ["profile_id", "content"],
        "source_field_removed": True,
        "random_10_sampled_results": previews,
        "input_modified": False,
        "raw_tar_read": False,
        "training_run": False,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report


def print_summary(report: Mapping[str, Any]) -> None:
    print(
        f"original candidate count: "
        f"{report['original_candidate_count']}"
    )
    print(
        f"length filter deleted count: "
        f"{report['length_filter_deleted_count']}"
    )
    print(f"final sample count: {report['final_sample_count']}")
    print(
        "average sampled content length (characters): "
        f"{report['average_sampled_content_length_characters']:.2f}"
    )
    print("random 10 sampled results:")
    for index, item in enumerate(
        report["random_10_sampled_results"], start=1
    ):
        print(f"[{index}] {json.dumps(item, ensure_ascii=False, indent=2)}")
    print(f"output: {report['output_file']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"DBLP candidate file not found: {args.input}")
    try:
        report = sample(args.input, args.output, args.report)
        print_summary(report)
    except (
        OSError,
        TypeError,
        UnicodeDecodeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
