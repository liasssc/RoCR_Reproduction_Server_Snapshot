#!/usr/bin/env python3
"""Build DBLP profile candidates by streaming the raw TAR JSON array.

The archive is not extracted or modified. This stage performs no CDI
identification, label generation, or triplet construction.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, TextIO


DEFAULT_RAW_DIR = Path("data/raw/dblp")
DEFAULT_OUTPUT = Path(
    "data/profile_candidate/dblp_profile_candidate.json"
)
DEFAULT_REPORT = Path("logs/dblp_profile_candidate_report.json")
ARCHIVE_NAME = "dblp_v14.tar"
MEMBER_NAME = "dblp_v14.json"
PROGRESS_INTERVAL = 500_000


class JsonArrayStream:
    """Incrementally decode a top-level JSON array."""

    def __init__(self, handle: TextIO, chunk_size: int = 1024 * 1024):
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

    def _skip_delimiters(self) -> None:
        while True:
            while (
                self.position < len(self.buffer)
                and (
                    self.buffer[self.position].isspace()
                    or self.buffer[self.position] == ","
                )
            ):
                self.position += 1
            if self.position < len(self.buffer) or not self._read_more():
                return

    def __iter__(self) -> Iterator[Any]:
        while not self.buffer and self._read_more():
            pass
        while (
            self.position < len(self.buffer)
            and self.buffer[self.position].isspace()
        ):
            self.position += 1
        if (
            self.position >= len(self.buffer)
            or self.buffer[self.position] != "["
        ):
            raise ValueError("JSON root must be an array")
        self.position += 1

        while True:
            self._skip_delimiters()
            if self.position >= len(self.buffer):
                raise ValueError("unexpected end of JSON array")
            if self.buffer[self.position] == "]":
                return
            while True:
                try:
                    value, end = self.decoder.raw_decode(
                        self.buffer, self.position
                    )
                except json.JSONDecodeError as error:
                    if self.eof:
                        raise ValueError(
                            f"invalid JSON array item: {error.msg}"
                        ) from error
                    if not self._read_more() and self.eof:
                        continue
                else:
                    self.position = end
                    yield value
                    if self.position > self.chunk_size:
                        self.buffer = self.buffer[self.position :]
                        self.position = 0
                    break


def binary_json_records(handle: BinaryIO) -> Iterator[Any]:
    text = io.TextIOWrapper(handle, encoding="utf-8")
    yield from JsonArrayStream(text)


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, Mapping)):
        return len(value) == 0
    return False


def keyword_text(value: Any, record_index: int) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        if not all(
            item is None or isinstance(item, (str, int, float, bool))
            for item in value
        ):
            raise TypeError(
                f"record {record_index}.keywords contains nested values"
            )
        return ", ".join("" if item is None else str(item) for item in value)
    raise TypeError(
        f"record {record_index}.keywords must be a string or array"
    )


def optional_text(
    record: Mapping[str, Any],
    field: str,
    record_index: int,
) -> str | None:
    value = record.get(field)
    if is_missing(value):
        return None
    if not isinstance(value, str):
        raise TypeError(
            f"record {record_index}.{field} must be a string"
        )
    return value


def build_content(
    record: Mapping[str, Any],
    record_index: int,
) -> tuple[str, bool, bool, bool]:
    title = optional_text(record, "title", record_index)
    abstract = optional_text(record, "abstract", record_index)
    raw_keywords = record.get("keywords")
    keywords_missing = is_missing(raw_keywords)
    keywords = (
        None
        if keywords_missing
        else keyword_text(raw_keywords, record_index)
    )

    sections: list[str] = []
    if title is not None:
        sections.append(f"Title:\n{title}")
    if abstract is not None:
        sections.append(f"Abstract:\n{abstract}")
    if keywords is not None:
        sections.append(f"Keywords:\n{keywords}")
    return (
        "\n\n".join(sections),
        title is None,
        abstract is None,
        keywords_missing,
    )


def metadata_from_record(
    record: Mapping[str, Any],
    record_index: int,
) -> dict[str, Any]:
    venue = record.get("venue")
    if venue is None:
        venue_raw = None
    elif isinstance(venue, Mapping):
        venue_raw = venue.get("raw")
    else:
        raise TypeError(
            f"record {record_index}.venue must be an object or null"
        )
    return {
        "venue": venue_raw,
        "year": record.get("year"),
        "doc_type": record.get("doc_type"),
    }


def write_profile(
    destination: TextIO,
    profile_number: int,
    content: str,
    metadata: Mapping[str, Any],
    first_record: bool,
) -> bool:
    if not first_record:
        destination.write(",\n")
    profile = {
        "profile_id": f"dblp_{profile_number:08d}",
        "content": content,
        "source": "dblp",
        "metadata": dict(metadata),
    }
    destination.write("  ")
    json.dump(profile, destination, ensure_ascii=False)
    return False


def archive_member(archive: tarfile.TarFile) -> tarfile.TarInfo:
    members = [
        member
        for member in archive.getmembers()
        if member.isfile() and member.name == MEMBER_NAME
    ]
    if len(members) != 1:
        raise ValueError(
            f"expected one TAR member {MEMBER_NAME!r}, "
            f"found {len(members)}"
        )
    return members[0]


def build(archive_path: Path, output_path: Path) -> dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.name}.tmp")
    input_count = 0
    empty_content_count = 0
    title_missing_count = 0
    abstract_missing_count = 0
    keywords_missing_count = 0

    try:
        with (
            tarfile.open(archive_path, mode="r:") as archive,
            temporary_output.open("w", encoding="utf-8") as destination,
        ):
            extracted = archive.extractfile(archive_member(archive))
            if extracted is None:
                raise OSError(f"cannot read TAR member {MEMBER_NAME}")
            destination.write("[\n")
            first_record = True
            with extracted:
                for input_count, record in enumerate(
                    binary_json_records(extracted), start=1
                ):
                    if not isinstance(record, Mapping):
                        raise TypeError(
                            f"DBLP record {input_count} must be an object"
                        )
                    (
                        content,
                        title_missing,
                        abstract_missing,
                        keywords_missing,
                    ) = build_content(record, input_count)
                    title_missing_count += int(title_missing)
                    abstract_missing_count += int(abstract_missing)
                    keywords_missing_count += int(keywords_missing)
                    empty_content_count += int(content == "")
                    first_record = write_profile(
                        destination,
                        input_count,
                        content,
                        metadata_from_record(record, input_count),
                        first_record,
                    )
                    if input_count % PROGRESS_INTERVAL == 0:
                        print(f"processed DBLP records: {input_count}")
            destination.write("\n]\n")
        temporary_output.replace(output_path)
    except BaseException:
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    return {
        "input_paper_count": input_count,
        "output_profile_count": input_count,
        "empty_content_count": empty_content_count,
        "title_missing_count": title_missing_count,
        "abstract_missing_count": abstract_missing_count,
        "keywords_missing_count": keywords_missing_count,
    }


def validate_output(path: Path, expected_count: int) -> dict[str, Any]:
    count = 0
    duplicate_ids = 0
    empty_content = 0
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for count, profile in enumerate(JsonArrayStream(source), start=1):
            if not isinstance(profile, Mapping):
                raise TypeError(f"profile {count} must be an object")
            if set(profile) != {
                "profile_id",
                "content",
                "source",
                "metadata",
            }:
                raise ValueError(f"profile {count} has invalid schema")
            expected_id = f"dblp_{count:08d}"
            if profile["profile_id"] != expected_id:
                raise ValueError(
                    f"profile {count} expected {expected_id}, "
                    f"got {profile['profile_id']!r}"
                )
            if profile["profile_id"] in seen_ids:
                duplicate_ids += 1
            seen_ids.add(profile["profile_id"])
            if not isinstance(profile["content"], str):
                raise TypeError(f"profile {count}.content must be a string")
            empty_content += int(profile["content"] == "")
            if profile["source"] != "dblp":
                raise ValueError(f"profile {count} has invalid source")
            metadata = profile["metadata"]
            if (
                not isinstance(metadata, Mapping)
                or set(metadata) != {"venue", "year", "doc_type"}
            ):
                raise ValueError(f"profile {count} has invalid metadata")
    if count != expected_count:
        raise ValueError(
            f"expected {expected_count} profiles, got {count}"
        )
    return {
        "json_valid": True,
        "profile_id_continuous": True,
        "duplicate_profile_id": duplicate_ids,
        "empty_content": empty_content,
        "schema_valid": True,
    }


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as destination:
            json.dump(report, destination, ensure_ascii=False, indent=2)
            destination.write("\n")
        temporary.replace(path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def run(
    raw_dir: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    archive_path = raw_dir / ARCHIVE_NAME
    if not archive_path.is_file():
        raise FileNotFoundError(f"DBLP archive not found: {archive_path}")
    raw_stat_before = archive_path.stat()
    statistics = build(archive_path, output_path)
    validation = validate_output(
        output_path, statistics["output_profile_count"]
    )
    raw_stat_after = archive_path.stat()
    raw_unchanged = (
        raw_stat_before.st_size == raw_stat_after.st_size
        and raw_stat_before.st_mtime_ns == raw_stat_after.st_mtime_ns
    )
    if not raw_unchanged:
        raise RuntimeError("DBLP raw archive changed during construction")
    if validation["empty_content"] != statistics["empty_content_count"]:
        raise ValueError("empty content validation count mismatch")

    report: dict[str, Any] = {
        **statistics,
        "json_validity_check": validation["json_valid"],
        "profile_id_continuity_check": validation[
            "profile_id_continuous"
        ],
        "validation": validation,
        "raw_archive_modified": False,
        "cdi_identification_performed": False,
        "label_generated": False,
        "triplet_generated": False,
        "excluded_metadata_fields": [
            "authors",
            "url",
            "doi",
            "isbn",
            "issn",
        ],
    }
    write_report(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run(args.raw_dir, args.output, args.report)
    print(f"input papers: {report['input_paper_count']}")
    print(f"output profiles: {report['output_profile_count']}")
    print(f"empty content: {report['empty_content_count']}")
    print("DBLP profile candidate construction completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
