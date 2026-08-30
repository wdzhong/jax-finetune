"""Measure the cleaned corpus with the Qwen2.5-Coder tokenizer."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "code_clean.jsonl"
TOKENIZER_NAME = "Qwen/Qwen2.5-Coder-1.5B"

EXPECTED_FIELDS = {
    "repo",
    "commit",
    "path",
    "license",
    "jax_relevance",
    "category",
    "source",
}
RELEVANCE_VALUES = ("direct", "ecosystem")
CATEGORY_VALUES = ("source", "tests", "docs/examples", "other")
TOKEN_BUCKETS = (
    (1_024, "<= 1,024"),
    (2_048, "> 1,024 and <= 2,048"),
    (4_096, "> 2,048 and <= 4,096"),
    (8_192, "> 4,096 and <= 8,192"),
    (16_384, "> 8,192 and <= 16,384"),
    (32_768, "> 16,384 and <= 32,768"),
    (None, "> 32,768"),
)


def count_source_lines(source: str) -> int:
    """Count physical source lines, treating an empty source as zero lines."""
    if not source:
        return 0
    return source.count("\n") + (not source.endswith("\n"))


def token_bucket(token_count: int) -> str:
    """Return the configured size bucket for one file's token count."""
    for upper_bound, label in TOKEN_BUCKETS:
        if upper_bound is None or token_count <= upper_bound:
            return label
    raise AssertionError("The final token bucket must be unbounded.")


def analyze_dataset(path: Path, tokenizer: Any) -> dict[str, Any]:
    """Tokenize every source without special tokens, truncation, or mutation."""
    token_counts: list[int] = []
    total_source_bytes = 0
    total_source_lines = 0
    buckets: dict[str, Counter[str]] = {
        label: Counter() for _, label in TOKEN_BUCKETS
    }
    relevance: dict[str, Counter[str]] = {
        value: Counter() for value in RELEVANCE_VALUES
    }
    categories: dict[str, Counter[str]] = {
        value: Counter() for value in CATEGORY_VALUES
    }
    largest_files: list[dict[str, Any]] = []

    with path.open(encoding="utf-8") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"Invalid JSON on dataset line {line_number}: {error}"
                ) from error

            if set(record) != EXPECTED_FIELDS:
                raise RuntimeError(
                    f"Unexpected fields on dataset line {line_number}: "
                    f"{sorted(record)}"
                )

            if record["jax_relevance"] not in relevance:
                raise RuntimeError(
                    f"Unexpected jax_relevance on dataset line {line_number}: "
                    f"{record['jax_relevance']!r}"
                )
            if record["category"] not in categories:
                raise RuntimeError(
                    f"Unexpected category on dataset line {line_number}: "
                    f"{record['category']!r}"
                )

            source = record["source"]
            source_bytes = len(source.encode("utf-8"))
            source_lines = count_source_lines(source)
            input_ids = tokenizer.encode(
                source,
                add_special_tokens=False,
                truncation=False,
            )
            token_count = len(input_ids)
            bucket = token_bucket(token_count)

            token_counts.append(token_count)
            total_source_bytes += source_bytes
            total_source_lines += source_lines
            buckets[bucket]["files"] += 1
            buckets[bucket]["tokens"] += token_count
            relevance[record["jax_relevance"]]["files"] += 1
            relevance[record["jax_relevance"]]["tokens"] += token_count
            categories[record["category"]]["files"] += 1
            categories[record["category"]]["tokens"] += token_count
            largest_files.append(
                {
                    "repo": record["repo"],
                    "path": record["path"],
                    "category": record["category"],
                    "jax_relevance": record["jax_relevance"],
                    "source_bytes": source_bytes,
                    "tokens": token_count,
                }
            )

    if not token_counts:
        raise RuntimeError("The dataset contains no records.")

    total_tokens = sum(token_counts)
    return {
        "files": len(token_counts),
        "total_tokens": total_tokens,
        "mean_tokens": statistics.fmean(token_counts),
        "median_tokens": statistics.median(token_counts),
        "min_tokens": min(token_counts),
        "max_tokens": max(token_counts),
        "total_source_bytes": total_source_bytes,
        "total_source_lines": total_source_lines,
        "bytes_per_token": total_source_bytes / total_tokens,
        "tokens_per_source_line": total_tokens / total_source_lines,
        "buckets": buckets,
        "relevance": relevance,
        "categories": categories,
        "largest_files": sorted(
            largest_files,
            key=lambda item: (
                item["tokens"],
                item["source_bytes"],
                item["repo"],
                item["path"],
            ),
            reverse=True,
        )[:20],
    }


def print_tokenizer_info(tokenizer: Any) -> None:
    """Report tokenizer settings relevant to this measurement."""
    print("Tokenizer")
    print(f"  Requested tokenizer:      {TOKENIZER_NAME}")
    print(f"  Loaded class:             {tokenizer.__class__.__name__}")
    print(f"  Name or path:             {tokenizer.name_or_path}")
    print(f"  Fast tokenizer:           {tokenizer.is_fast}")
    print(f"  Vocabulary size:          {tokenizer.vocab_size:,}")
    print(f"  Vocabulary plus additions:{len(tokenizer):>12,}")
    print(f"  model_max_length:         {tokenizer.model_max_length:,}")
    print(f"  Padding side:             {tokenizer.padding_side}")
    print(f"  Truncation side:          {tokenizer.truncation_side}")
    print(
        "  Special tokens map:      "
        + json.dumps(tokenizer.special_tokens_map, ensure_ascii=False, sort_keys=True)
    )
    for token_name in ("bos", "eos", "pad", "unk"):
        token = getattr(tokenizer, f"{token_name}_token")
        token_id = getattr(tokenizer, f"{token_name}_token_id")
        print(f"  {token_name.upper():3} token/id:           {token!r} / {token_id!r}")
    print("  Measurement special tokens: disabled")
    print("  Measurement truncation:     disabled")


def print_report(stats: dict[str, Any]) -> None:
    """Print token statistics in a human-readable format."""
    print()
    print(f"Token analysis: {DATASET_PATH}")
    print()
    print("Overall")
    print(f"  Files:                   {stats['files']:>15,}")
    print(f"  Total tokens:            {stats['total_tokens']:>15,}")
    print(f"  Mean tokens/file:        {stats['mean_tokens']:>15,.2f}")
    print(f"  Median tokens/file:      {stats['median_tokens']:>15,.2f}")
    print(f"  Minimum tokens/file:     {stats['min_tokens']:>15,}")
    print(f"  Maximum tokens/file:     {stats['max_tokens']:>15,}")
    print(f"  Total UTF-8 source bytes:{stats['total_source_bytes']:>15,}")
    print(f"  Total source lines:      {stats['total_source_lines']:>15,}")
    print(f"  Corpus bytes/token:      {stats['bytes_per_token']:>15,.4f}")
    print(f"  Tokens/source-line:      {stats['tokens_per_source_line']:>15,.4f}")

    print()
    print("File-size buckets")
    print(f"  {'Token range':25} {'Files':>8} {'Percent':>10} {'Corpus tokens':>16}")
    for _, label in TOKEN_BUCKETS:
        bucket = stats["buckets"][label]
        percentage = 100 * bucket["files"] / stats["files"]
        print(
            f"  {label:25} {bucket['files']:>8,} "
            f"{percentage:>9.2f}% {bucket['tokens']:>16,}"
        )

    print()
    print("Tokens by JAX relevance")
    print(f"  {'Relevance':16} {'Files':>8} {'Tokens':>16}")
    for value in RELEVANCE_VALUES:
        group = stats["relevance"][value]
        print(f"  {value:16} {group['files']:>8,} {group['tokens']:>16,}")

    print()
    print("Tokens by path category")
    print(f"  {'Category':16} {'Files':>8} {'Tokens':>16}")
    for value in CATEGORY_VALUES:
        group = stats["categories"][value]
        print(f"  {value:16} {group['files']:>8,} {group['tokens']:>16,}")

    print()
    print("20 files with the largest token counts")
    print(
        f"  {'Tokens':>10} {'Bytes':>10} {'Category':14} "
        f"{'Relevance':10} Repository / path"
    )
    for file_stats in stats["largest_files"]:
        print(
            f"  {file_stats['tokens']:>10,} {file_stats['source_bytes']:>10,} "
            f"{file_stats['category']:14} {file_stats['jax_relevance']:10} "
            f"{file_stats['repo']} / {file_stats['path']}"
        )

    print()
    print("Tokenizer warning note")
    print("  Warnings are not suppressed.")
    print(
        "  A sequence-length warning means a source exceeds the tokenizer's "
        "configured model_max_length."
    )
    print(
        "  Its count is still complete because truncation=False; the warning "
        "does not mean this script truncated it."
    )


def main() -> int:
    """Load only the tokenizer, analyze the cleaned corpus, and print results."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("Missing dependency: transformers")
        print("Install it in the active environment with:")
        print("  python -m pip install transformers")
        print("Then rerun:")
        print("  python scripts/analyze_tokens.py")
        return 1

    try:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        stats = analyze_dataset(DATASET_PATH, tokenizer)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Error: {error}")
        return 1

    print_tokenizer_info(tokenizer)
    print_report(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
