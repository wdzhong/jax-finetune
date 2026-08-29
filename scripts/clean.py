"""Create a conservatively cleaned JSONL dataset from the raw corpus."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from path_categories import categorize_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "code.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "code_clean.jsonl"

INPUT_FIELDS = {
    "repo",
    "commit",
    "path",
    "license",
    "jax_relevance",
    "source",
}
OUTPUT_FIELDS = INPUT_FIELDS | {"category"}
CATEGORIES = ("tests", "docs/examples", "source", "other")

DATA_URI_IMAGE_PATTERN = re.compile(
    r"(data:image/[A-Za-z0-9.+-]+;base64,)([A-Za-z0-9+/_-]+={0,2})",
    re.IGNORECASE,
)
DATA_REMOVED_MARKER = "<DATA_REMOVED>"


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 without loading the whole file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_embedded_image_data(source: str) -> tuple[str, int]:
    """Replace base64 image payloads while preserving each data-URI prefix."""
    return DATA_URI_IMAGE_PATTERN.subn(
        lambda match: match.group(1) + DATA_REMOVED_MARKER,
        source,
    )


def clean_dataset(input_path: Path, output_path: Path) -> dict[str, Any]:
    """Stream raw records, remove empties and exact duplicates, and write output."""
    stats: dict[str, Any] = {
        "input_records": 0,
        "output_records": 0,
        "empty_removed": 0,
        "duplicates_removed": 0,
        "payload_records_modified": 0,
        "payloads_removed": 0,
        "source_bytes_before": 0,
        "source_bytes_after": 0,
    }
    seen_source_hashes: set[str] = set()
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with input_path.open(encoding="utf-8") as input_file, temporary_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as output_file:
            for line_number, line in enumerate(input_file, start=1):
                stats["input_records"] += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"Invalid JSON on input line {line_number}: {error}"
                    ) from error

                if set(record) != INPUT_FIELDS:
                    raise RuntimeError(
                        f"Unexpected fields on input line {line_number}: "
                        f"{sorted(record)}"
                    )

                source = record["source"]
                source_data = source.encode("utf-8")
                stats["source_bytes_before"] += len(source_data)

                if not source:
                    stats["empty_removed"] += 1
                    continue

                source_hash = hashlib.sha256(source_data).hexdigest()
                if source_hash in seen_source_hashes:
                    stats["duplicates_removed"] += 1
                    continue
                seen_source_hashes.add(source_hash)

                cleaned_source, payload_count = remove_embedded_image_data(source)
                if payload_count:
                    stats["payload_records_modified"] += 1
                    stats["payloads_removed"] += payload_count

                cleaned_record = {
                    "repo": record["repo"],
                    "commit": record["commit"],
                    "path": record["path"],
                    "license": record["license"],
                    "jax_relevance": record["jax_relevance"],
                    "category": categorize_path(record["path"]),
                    "source": cleaned_source,
                }
                json.dump(
                    cleaned_record,
                    output_file,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                output_file.write("\n")

                stats["output_records"] += 1
                stats["source_bytes_after"] += len(cleaned_source.encode("utf-8"))

        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return stats


def validate_output(path: Path) -> dict[str, Any]:
    """Parse the completed output and report its schema and distribution."""
    stats: dict[str, Any] = {
        "records": 0,
        "json_failures": 0,
        "schema_failures": 0,
        "empty_sources": 0,
        "duplicate_sources": 0,
        "relevance": Counter(),
        "categories": Counter(),
    }
    seen_source_hashes: set[str] = set()

    with path.open(encoding="utf-8") as output_file:
        for line in output_file:
            stats["records"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats["json_failures"] += 1
                continue

            if set(record) != OUTPUT_FIELDS:
                stats["schema_failures"] += 1
                continue

            source_data = record["source"].encode("utf-8")
            stats["empty_sources"] += not source_data
            source_hash = hashlib.sha256(source_data).hexdigest()
            stats["duplicate_sources"] += source_hash in seen_source_hashes
            seen_source_hashes.add(source_hash)
            stats["relevance"][record["jax_relevance"]] += 1
            stats["categories"][record["category"]] += 1

    return stats


def print_report(
    clean_stats: dict[str, Any],
    validation: dict[str, Any],
    raw_hash_before: str,
    raw_hash_after: str,
) -> None:
    """Print cleaning and validation results."""
    print(f"Cleaned dataset written to: {OUTPUT_PATH}")
    print()
    print("Cleaning summary")
    print(f"  Input records:                    {clean_stats['input_records']:>12,}")
    print(f"  Output records:                   {clean_stats['output_records']:>12,}")
    print(f"  Empty files removed:              {clean_stats['empty_removed']:>12,}")
    print(f"  Exact duplicate records removed:  {clean_stats['duplicates_removed']:>12,}")
    print(
        f"  Records with data payload changes:{clean_stats['payload_records_modified']:>12,}"
    )
    print(f"  Embedded payloads removed:        {clean_stats['payloads_removed']:>12,}")
    print(f"  Source bytes before:              {clean_stats['source_bytes_before']:>12,}")
    print(f"  Source bytes after:               {clean_stats['source_bytes_after']:>12,}")
    print(f"  Raw JSONL file bytes:             {INPUT_PATH.stat().st_size:>12,}")
    print(f"  Clean JSONL file bytes:           {OUTPUT_PATH.stat().st_size:>12,}")

    print()
    print("Output distributions")
    print(f"  Direct:                           {validation['relevance']['direct']:>12,}")
    print(f"  Ecosystem:                        {validation['relevance']['ecosystem']:>12,}")
    for category in CATEGORIES:
        print(f"  {category:33}{validation['categories'][category]:>12,}")

    print()
    print("Output validation")
    print(f"  Records parsed:                   {validation['records']:>12,}")
    print(f"  JSON parse failures:              {validation['json_failures']:>12,}")
    print(f"  Schema failures:                  {validation['schema_failures']:>12,}")
    print(f"  Empty sources remaining:          {validation['empty_sources']:>12,}")
    print(f"  Duplicate sources remaining:      {validation['duplicate_sources']:>12,}")

    print()
    print("Raw dataset integrity")
    print(f"  SHA-256 before: {raw_hash_before}")
    print(f"  SHA-256 after:  {raw_hash_after}")
    print(f"  Unchanged:      {'yes' if raw_hash_before == raw_hash_after else 'NO'}")


def main() -> int:
    """Clean and validate the raw dataset without modifying it."""
    try:
        raw_hash_before = sha256_file(INPUT_PATH)
        clean_stats = clean_dataset(INPUT_PATH, OUTPUT_PATH)
        validation = validate_output(OUTPUT_PATH)
        raw_hash_after = sha256_file(INPUT_PATH)
    except (OSError, RuntimeError, TypeError) as error:
        print(f"Error: {error}")
        return 1

    print_report(clean_stats, validation, raw_hash_before, raw_hash_after)
    return 0 if raw_hash_before == raw_hash_after else 1


if __name__ == "__main__":
    raise SystemExit(main())
