#!/usr/bin/env python3
"""Convert DBLP V14 records to the candidate profile schema.

The DBLP JSON array is streamed directly from the TAR archive. Only title,
abstract, and keywords are accessed. Text is not rewritten or summarized.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, TextIO


DEFAULT_INPUT = Path("data/raw/dblp/dblp_v14.tar")
DEFAULT_MEMBER = "dblp_v14.json"
DEFAULT_OUTPUT = Path("data/profile_candidate/dblp_profile.json")
DEFAULT_REPORT = Path("logs/dblp_profile_conversion_report.json")
SOURCE_NAME = "dblp"
RANDOM_SEED = 20260803
PREVIEW_COUNT = 10
PROGRESS_EVERY = 500_000
KEYWORDS_SEPARATOR = ", "


class JsonArrayStream:
    """Incrementally decode a top-level JSON array from a text stream."""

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
            raise ValueError("DBLP JSON root must be an array")
        self.position += 1

        while True:
            self._skip_whitespace()
            if not self._ensure_character():
                raise ValueError("unexpected end of DBLP JSON array")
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
    """Fixed-seed reservoir sampler for converted preview items."""

    limit: int
    rng: random.Random
    seen: int = 0
    values: list[dict[str, str]] = field(default_factory=list)

    def add(self, value: dict[str, str]) -> None:
        self.seen += 1
        if len(self.values) < self.limit:
            self.values.append(value.copy())
            return
        replacement = self.rng.randrange(self.seen)
        if replacement < self.limit:
            self.values[replacement] = value.copy()


def is_nonempty_text(value: Any) -> bool:
    """Check emptiness without modifying the original string."""

    return isinstance(value, str) and bool(value.strip())


def serialize_keywords(value: Any, record_index: int) -> str:
    """Serialize the raw keyword list without changing values or order."""

    if not isinstance(value, list):
        raise TypeError(
            f"DBLP record {record_index}.keywords must be an array"
        )
    for keyword_index, keyword in enumerate(value):
        if not isinstance(keyword, str):
            raise TypeError(
                f"DBLP record {record_index}.keywords[{keyword_index}] "
                "must be a string"
            )
    return KEYWORDS_SEPARATOR.join(value)


def write_profile_item(
    handle: TextIO, item: Mapping[str, str], is_first: bool
) -> None:
    if not is_first:
        handle.write(",\n")
    handle.write("  ")
    json.dump(item, handle, ensure_ascii=False)


def validate_archive_member(
    archive: tarfile.TarFile, expected_member: str
) -> tarfile.TarInfo:
    file_members = [
        member for member in archive.getmembers() if member.isfile()
    ]
    member_names = [member.name for member in file_members]
    if member_names != [expected_member]:
        raise ValueError(
            f"expected exactly [{expected_member!r}] in DBLP TAR; "
            f"found {member_names!r}"
        )
    return file_members[0]


def convert(
    input_path: Path,
    member_name: str,
    output_path: Path,
    report_path: Path,
    seed: int,
    progress_every: int,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.name}.tmp")

    original_record_count = 0
    converted_profile_count = 0
    deleted_missing_title_count = 0
    deleted_missing_abstract_count = 0
    total_content_length = 0
    preview_sampler = Reservoir(PREVIEW_COUNT, random.Random(seed))

    try:
        with tarfile.open(input_path, mode="r:") as archive:
            member = validate_archive_member(archive, member_name)
            extracted = archive.extractfile(member)
            if extracted is None:
                raise OSError(
                    f"cannot open DBLP TAR member: {member_name}"
                )
            with extracted, temporary_output.open(
                "w", encoding="utf-8"
            ) as output_handle:
                output_handle.write("[\n")
                for record_index, record in enumerate(
                    iter_json_array_binary(extracted), start=1
                ):
                    original_record_count += 1
                    if not isinstance(record, Mapping):
                        raise TypeError(
                            f"DBLP record {record_index} must be an object"
                        )

                    # Access only the three approved source fields.
                    title = record.get("title")
                    abstract = record.get("abstract")
                    keywords = record.get("keywords")

                    title_valid = is_nonempty_text(title)
                    abstract_valid = is_nonempty_text(abstract)
                    if not title_valid:
                        deleted_missing_title_count += 1
                    if not abstract_valid:
                        deleted_missing_abstract_count += 1
                    if not title_valid or not abstract_valid:
                        if (
                            progress_every > 0
                            and record_index % progress_every == 0
                        ):
                            print(
                                f"processed raw records: {record_index}",
                                flush=True,
                            )
                        continue

                    keywords_text = serialize_keywords(
                        keywords, record_index
                    )
                    # Preserve title/abstract/keyword values exactly; add only
                    # the required newlines and keyword separators.
                    content = (
                        title
                        + "\n"
                        + abstract
                        + "\n"
                        + keywords_text
                    )
                    converted_profile_count += 1
                    item = {
                        "profile_id": (
                            f"profile_{converted_profile_count:08d}"
                        ),
                        "content": content,
                        "source": SOURCE_NAME,
                    }
                    write_profile_item(
                        output_handle,
                        item,
                        is_first=converted_profile_count == 1,
                    )
                    total_content_length += len(content)
                    preview_sampler.add(item)

                    if (
                        progress_every > 0
                        and record_index % progress_every == 0
                    ):
                        print(
                            f"processed raw records: {record_index}",
                            flush=True,
                        )
                output_handle.write("\n]\n")

        temporary_output.replace(output_path)
    except BaseException:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    deleted_record_count = (
        original_record_count - converted_profile_count
    )
    average_content_length = (
        total_content_length / converted_profile_count
        if converted_profile_count
        else 0.0
    )
    report: dict[str, Any] = {
        "input_archive": str(input_path.resolve()),
        "input_member": member_name,
        "output_file": str(output_path.resolve()),
        "source": SOURCE_NAME,
        "original_record_count": original_record_count,
        "converted_profile_count": converted_profile_count,
        "deleted_record_count": deleted_record_count,
        "deleted_reason_counts": {
            "missing_or_empty_title": deleted_missing_title_count,
            "missing_or_empty_abstract": deleted_missing_abstract_count,
            "note": (
                "Reason counts can overlap when one record has both an "
                "invalid title and an invalid abstract."
            ),
        },
        "average_content_length_characters": average_content_length,
        "content_rule": (
            "title + \"\\n\" + abstract + \"\\n\" + "
            "\", \".join(keywords)"
        ),
        "keywords_serialization": (
            "Raw string keywords are joined in original order with ', '."
        ),
        "random_seed": seed,
        "random_10_converted_samples": preview_sampler.values,
        "source_field_warning": (
            "The source field is for conversion-stage human inspection only."
        ),
        "text_rewritten": False,
        "raw_data_modified": False,
        "unused_fields": [
            "authors",
            "venue",
            "references",
            "n_citation",
            "indexed_abstract",
        ],
    }
    with report_path.open("w", encoding="utf-8") as report_handle:
        json.dump(report, report_handle, ensure_ascii=False, indent=2)
        report_handle.write("\n")
    return report


def print_report_summary(report: Mapping[str, Any]) -> None:
    print(f"original record count: {report['original_record_count']}")
    print(f"converted profile count: {report['converted_profile_count']}")
    print(f"deleted record count: {report['deleted_record_count']}")
    print(f"deleted reasons: {report['deleted_reason_counts']}")
    print(
        "average content length (characters): "
        f"{report['average_content_length_characters']:.2f}"
    )
    print("random 10 converted samples:")
    for index, sample in enumerate(
        report["random_10_converted_samples"], start=1
    ):
        print(f"[{index}] {json.dumps(sample, ensure_ascii=False, indent=2)}")
    print(f"output: {report['output_file']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--member", default=DEFAULT_MEMBER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--progress-every", type=int, default=PROGRESS_EVERY
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"DBLP TAR not found: {args.input}")
    if args.progress_every < 0:
        parser.error("--progress-every cannot be negative")
    try:
        report = convert(
            args.input,
            args.member,
            args.output,
            args.report,
            args.seed,
            args.progress_every,
        )
        print_report_summary(report)
    except (
        OSError,
        TypeError,
        UnicodeDecodeError,
        ValueError,
        json.JSONDecodeError,
        tarfile.TarError,
    ) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
