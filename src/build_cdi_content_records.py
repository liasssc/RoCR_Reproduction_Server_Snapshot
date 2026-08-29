"""Stream DBLP V14 into minimal RoCR CDI content records."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/dblp/dblp_v14.json"
OUTPUT = ROOT / "data/profile_candidate/dblp_cdi_content_records.json"
REPORT = ROOT / "logs/dblp_cdi_content_records_report.json"


def iter_dblp_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield objects from DBLP's line-oriented top-level JSON array."""
    if not path.is_file():
        raise FileNotFoundError(f"DBLP V14 input does not exist: {path}")

    array_started = False
    array_closed = False
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if not array_started:
                if line != "[":
                    raise ValueError(
                        "DBLP V14 must start with a top-level JSON array."
                    )
                array_started = True
                continue

            if line == "]":
                array_closed = True
                break

            closes_array = line.endswith("}]")
            if closes_array:
                line = line[:-1].rstrip()
                array_closed = True
            if line.endswith(","):
                line = line[:-1].rstrip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid DBLP JSON object on line {line_number}: {error}"
                ) from error
            if not isinstance(record, dict):
                raise TypeError(
                    f"DBLP record on line {line_number} is not an object."
                )
            yield record

            if closes_array:
                break

    if not array_started:
        raise ValueError("DBLP V14 input is empty.")
    if not array_closed:
        raise ValueError("DBLP V14 top-level JSON array is not closed.")


def write_json_record(
    stream: TextIO,
    record: dict[str, str],
    *,
    first_record: bool,
) -> None:
    if not first_record:
        stream.write(",\n")
    stream.write("  ")
    json.dump(record, stream, ensure_ascii=False)


def write_report(report: dict[str, int | str]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> None:
    statistics = {
        "total_records": 0,
        "valid_records": 0,
        "skipped_empty_title": 0,
        "skipped_empty_abstract": 0,
        "skipped_invalid_title": 0,
        "skipped_invalid_abstract": 0,
    }
    input_file_size = INPUT.stat().st_size if INPUT.is_file() else 0

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as output_stream:
        output_stream.write("[\n")
        first_record = True

        for record in iter_dblp_records(INPUT):
            statistics["total_records"] += 1
            title = record.get("title")
            abstract = record.get("abstract")

            title_invalid = not isinstance(title, str)
            abstract_invalid = not isinstance(abstract, str)
            title_empty = isinstance(title, str) and not title.strip()
            abstract_empty = isinstance(abstract, str) and not abstract.strip()

            if title_invalid:
                statistics["skipped_invalid_title"] += 1
            elif title_empty:
                statistics["skipped_empty_title"] += 1
            if abstract_invalid:
                statistics["skipped_invalid_abstract"] += 1
            elif abstract_empty:
                statistics["skipped_empty_abstract"] += 1

            if title_invalid or abstract_invalid or title_empty or abstract_empty:
                continue

            clean_title = title.strip()
            clean_abstract = abstract.strip()
            content = (
                f"The abstract of {clean_title} is that {clean_abstract}"
            )
            write_json_record(
                output_stream,
                {"content": content},
                first_record=first_record,
            )
            first_record = False
            statistics["valid_records"] += 1

        output_stream.write("\n]\n")

    report: dict[str, int | str] = {
        **statistics,
        "input_file_size_bytes": input_file_size,
        "output_file_size_bytes": OUTPUT.stat().st_size,
        "input_file": str(INPUT.relative_to(ROOT)),
        "output_file": str(OUTPUT.relative_to(ROOT)),
    }
    write_report(report)

    print(f'DBLP raw records: {statistics["total_records"]}')
    print(f'Valid CDI records: {statistics["valid_records"]}')
    print(f'Skipped empty title: {statistics["skipped_empty_title"]}')
    print(f'Skipped empty abstract: {statistics["skipped_empty_abstract"]}')
    print(f'Output size: {report["output_file_size_bytes"]}')
    print(f"Output: {OUTPUT}")
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()
