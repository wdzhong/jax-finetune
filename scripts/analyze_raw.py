"""Report descriptive statistics for the raw Python-source dataset."""

from __future__ import annotations

import hashlib
import heapq
import io
import json
import statistics
import tokenize
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "code.jsonl"

EXPECTED_FIELDS = {
    "repo",
    "commit",
    "path",
    "license",
    "jax_relevance",
    "source",
}

TEST_DIRECTORIES = {"test", "tests"}
DOCS_EXAMPLE_DIRECTORIES = {
    "doc",
    "docs",
    "example",
    "examples",
    "notebook",
    "notebooks",
}
OTHER_TOP_LEVEL_DIRECTORIES = {
    ".github",
    "benchmark",
    "benchmarks",
    "ci",
    "script",
    "scripts",
    "tool",
    "tools",
}
LONG_LINE_THRESHOLDS = (1_000, 10_000, 100_000)
NEAR_DUPLICATE_MIN_BYTES = 1_000
NEAR_DUPLICATE_MIN_LINES = 50
SHINGLE_SIZE = 5
IGNORED_TOKEN_TYPES = {
    tokenize.ENCODING,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.COMMENT,
    tokenize.ENDMARKER,
}


def count_source_lines(source: str) -> int:
    """Count physical source lines, treating an empty source as zero lines."""
    if not source:
        return 0
    return source.count("\n") + (not source.endswith("\n"))


def categorize_path(path: str) -> str:
    """Assign one mutually exclusive category using explicit path rules."""
    parts = PurePosixPath(path).parts
    lowered_parts = tuple(part.lower() for part in parts)
    filename = lowered_parts[-1]
    directories = set(lowered_parts[:-1])

    if (
        directories & TEST_DIRECTORIES
        or filename.startswith("test_")
        or filename.endswith("_test.py")
    ):
        return "tests"

    if directories & DOCS_EXAMPLE_DIRECTORIES:
        return "docs/examples"

    if len(parts) == 1 or lowered_parts[0] in OTHER_TOP_LEVEL_DIRECTORIES:
        return "other"

    return "source"


def summarize_duplicates(
    source_hash_groups: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize exact matches among non-empty source files."""
    duplicate_groups = []

    for source_hash, hash_group in source_hash_groups.items():
        files = hash_group["files"]
        if len(files) < 2:
            continue

        copies = len(files)
        source_bytes = hash_group["source_bytes"]
        repositories = sorted({repo for repo, _ in files})
        scope = "within repository" if len(repositories) == 1 else "across repositories"
        duplicate_groups.append(
            {
                "sha256": source_hash,
                "copies": copies,
                "source_bytes": source_bytes,
                "repositories": repositories,
                "paths": sorted(files),
                "scope": scope,
                "redundant_files": copies - 1,
                "redundant_bytes": (copies - 1) * source_bytes,
            }
        )

    duplicate_groups.sort(
        key=lambda group: (
            group["redundant_bytes"],
            group["copies"],
            group["source_bytes"],
            group["sha256"],
        ),
        reverse=True,
    )

    by_scope: dict[str, Counter[str]] = defaultdict(Counter)
    for group in duplicate_groups:
        scope_stats = by_scope[group["scope"]]
        scope_stats["groups"] += 1
        scope_stats["files"] += group["copies"]
        scope_stats["redundant_files"] += group["redundant_files"]
        scope_stats["redundant_bytes"] += group["redundant_bytes"]

    return {
        "unique_nonempty_hashes": len(source_hash_groups),
        "files_in_duplicate_groups": sum(
            group["copies"] for group in duplicate_groups
        ),
        "duplicate_groups": len(duplicate_groups),
        "redundant_files": sum(
            group["redundant_files"] for group in duplicate_groups
        ),
        "redundant_bytes": sum(
            group["redundant_bytes"] for group in duplicate_groups
        ),
        "by_scope": by_scope,
        "largest_groups": duplicate_groups[:20],
    }


def make_token_shingles(source_data: bytes) -> set[tuple[str, ...]]:
    """Build exact 5-token shingles after removing layout and comment tokens."""
    token_strings = [
        token.string
        for token in tokenize.tokenize(io.BytesIO(source_data).readline)
        if token.type not in IGNORED_TOKEN_TYPES
    ]
    return {
        tuple(token_strings[index : index + SHINGLE_SIZE])
        for index in range(len(token_strings) - SHINGLE_SIZE + 1)
    }


def analyze_near_duplicates(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare every non-identical candidate pair using shingle Jaccard similarity."""
    similarity_bands = Counter()
    highest_pairs: list[tuple[float, int, dict[str, Any]]] = []
    comparisons = 0
    exact_pairs_skipped = 0
    pair_number = 0

    for left_index, left in enumerate(candidates):
        for right_index in range(left_index + 1, len(candidates)):
            right = candidates[right_index]
            if left["sha256"] == right["sha256"]:
                exact_pairs_skipped += 1
                continue

            comparisons += 1
            left_shingles = left["shingles"]
            right_shingles = right["shingles"]
            intersection_size = len(left_shingles & right_shingles)
            union_size = len(left_shingles) + len(right_shingles) - intersection_size
            similarity = intersection_size / union_size if union_size else 0.0

            if similarity >= 0.90:
                similarity_bands[">= 0.90"] += 1
            elif similarity >= 0.80:
                similarity_bands[">= 0.80 and < 0.90"] += 1
            elif similarity >= 0.70:
                similarity_bands[">= 0.70 and < 0.80"] += 1

            pair = {
                "similarity": similarity,
                "left": left,
                "right": right,
                "same_repository": left["repo"] == right["repo"],
            }
            heap_entry = (similarity, pair_number, pair)
            pair_number += 1
            if len(highest_pairs) < 30:
                heapq.heappush(highest_pairs, heap_entry)
            elif heap_entry > highest_pairs[0]:
                heapq.heapreplace(highest_pairs, heap_entry)

    return {
        "candidate_files_analyzed": len(candidates),
        "comparisons": comparisons,
        "exact_pairs_skipped": exact_pairs_skipped,
        "similarity_bands": similarity_bands,
        "highest_pairs": [
            entry[2] for entry in sorted(highest_pairs, reverse=True)
        ],
    }


def analyze_dataset(path: Path) -> dict[str, Any]:
    """Stream a JSONL dataset and accumulate descriptive statistics."""
    file_sizes: list[int] = []
    total_lines = 0
    empty_files = 0
    per_repo: dict[str, Counter[str]] = defaultdict(Counter)
    categories: dict[str, Counter[str]] = defaultdict(Counter)
    long_lines = {threshold: 0 for threshold in LONG_LINE_THRESHOLDS}
    files_with_long_lines = {threshold: 0 for threshold in LONG_LINE_THRESHOLDS}
    largest_files: list[tuple[int, str, str, str]] = []
    source_hash_groups: dict[str, dict[str, Any]] = {}
    near_duplicate_candidates: list[dict[str, Any]] = []
    near_duplicate_eligible_files = 0
    near_duplicate_token_errors: list[tuple[str, str, str]] = []
    candidates_without_shingles = 0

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

            source = record["source"]
            source_data = source.encode("utf-8")
            source_bytes = len(source_data)
            source_lines = count_source_lines(source)
            relevance = record["jax_relevance"]
            category = categorize_path(record["path"])

            file_sizes.append(source_bytes)
            total_lines += source_lines
            empty_files += source == ""

            repo_stats = per_repo[record["repo"]]
            repo_stats["files"] += 1
            repo_stats["bytes"] += source_bytes
            repo_stats["lines"] += source_lines
            repo_stats[relevance] += 1

            categories[category]["files"] += 1
            categories[category]["bytes"] += source_bytes

            file_thresholds_seen: set[int] = set()
            for source_line in source.splitlines():
                line_length = len(source_line)
                for threshold in LONG_LINE_THRESHOLDS:
                    if line_length > threshold:
                        long_lines[threshold] += 1
                        file_thresholds_seen.add(threshold)

            for threshold in file_thresholds_seen:
                files_with_long_lines[threshold] += 1

            largest_files.append(
                (source_bytes, record["repo"], record["path"], relevance)
            )

            if source:
                source_hash = hashlib.sha256(source_data).hexdigest()
                hash_group = source_hash_groups.setdefault(
                    source_hash,
                    {"source_bytes": source_bytes, "files": []},
                )
                hash_group["files"].append((record["repo"], record["path"]))

                if (
                    source_bytes >= NEAR_DUPLICATE_MIN_BYTES
                    and source_lines >= NEAR_DUPLICATE_MIN_LINES
                ):
                    near_duplicate_eligible_files += 1
                    try:
                        shingles = make_token_shingles(source_data)
                    except (IndentationError, SyntaxError, tokenize.TokenError) as error:
                        near_duplicate_token_errors.append(
                            (record["repo"], record["path"], str(error))
                        )
                    else:
                        candidates_without_shingles += not shingles
                        near_duplicate_candidates.append(
                            {
                                "repo": record["repo"],
                                "path": record["path"],
                                "source_bytes": source_bytes,
                                "source_lines": source_lines,
                                "jax_relevance": relevance,
                                "path_category": category,
                                "sha256": source_hash,
                                "shingles": shingles,
                            }
                        )

    if not file_sizes:
        raise RuntimeError("The dataset contains no records.")

    near_duplicates = analyze_near_duplicates(near_duplicate_candidates)
    near_duplicates["eligible_files"] = near_duplicate_eligible_files
    near_duplicates["token_errors"] = near_duplicate_token_errors
    near_duplicates["files_without_shingles"] = candidates_without_shingles

    return {
        "files": len(file_sizes),
        "total_bytes": sum(file_sizes),
        "total_lines": total_lines,
        "empty_files": empty_files,
        "mean_bytes": statistics.fmean(file_sizes),
        "median_bytes": statistics.median(file_sizes),
        "min_bytes": min(file_sizes),
        "max_bytes": max(file_sizes),
        "per_repo": per_repo,
        "categories": categories,
        "long_lines": long_lines,
        "files_with_long_lines": files_with_long_lines,
        "largest_files": sorted(largest_files, reverse=True)[:20],
        "duplicates": summarize_duplicates(source_hash_groups),
        "near_duplicates": near_duplicates,
    }


def print_report(stats: dict[str, Any], path: Path) -> None:
    """Print the analysis in a compact, human-readable form."""
    print(f"Raw dataset analysis: {path}")
    print()
    print("Overall")
    print(f"  Files:             {stats['files']:,}")
    print(f"  Total source bytes:{stats['total_bytes']:>15,}")
    print(f"  Total source lines:{stats['total_lines']:>15,}")
    print(f"  Empty files:       {stats['empty_files']:>15,}")
    print(f"  Mean file size:    {stats['mean_bytes']:>14,.2f} bytes")
    print(f"  Median file size:  {stats['median_bytes']:>14,.2f} bytes")
    print(f"  Minimum file size: {stats['min_bytes']:>15,} bytes")
    print(f"  Maximum file size: {stats['max_bytes']:>15,} bytes")

    print()
    print("Per repository")
    print(
        f"  {'Repository':36} {'Files':>7} {'Bytes':>13} {'Lines':>11} "
        f"{'Direct':>8} {'Ecosystem':>10}"
    )
    for repo, repo_stats in stats["per_repo"].items():
        print(
            f"  {repo:36} {repo_stats['files']:>7,} "
            f"{repo_stats['bytes']:>13,} {repo_stats['lines']:>11,} "
            f"{repo_stats['direct']:>8,} {repo_stats['ecosystem']:>10,}"
        )

    print()
    print("Path category rules (first matching rule wins)")
    print("  tests: any directory named test/tests, or test_*.py/*_test.py")
    print(
        "  docs/examples: any directory named doc/docs, example/examples, "
        "or notebook/notebooks"
    )
    print(
        "  other: a root-level file, or a path rooted at .github, "
        "benchmark(s), ci, script(s), or tool(s)"
    )
    print("  source: every remaining candidate Python path")

    print()
    print("Path categories")
    print(f"  {'Category':16} {'Files':>9} {'Source bytes':>15}")
    for category in ("tests", "docs/examples", "source", "other"):
        category_stats = stats["categories"][category]
        print(
            f"  {category:16} {category_stats['files']:>9,} "
            f"{category_stats['bytes']:>15,}"
        )

    print()
    print("Unusually long individual lines")
    print(f"  {'Threshold':>12} {'Lines':>12} {'Files':>10}")
    for threshold in LONG_LINE_THRESHOLDS:
        print(
            f"  > {threshold:>8,} {stats['long_lines'][threshold]:>12,} "
            f"{stats['files_with_long_lines'][threshold]:>10,}"
        )

    print()
    print("20 largest files")
    print(f"  {'Bytes':>10}  {'Relevance':10}  Repository / path")
    for source_bytes, repo, relative_path, relevance in stats["largest_files"]:
        print(f"  {source_bytes:>10,}  {relevance:10}  {repo} / {relative_path}")

    duplicates = stats["duplicates"]
    print()
    print("Exact duplicates (non-empty sources only)")
    print("  Hash input: exact source.encode('utf-8') bytes; no normalization")
    print(f"  Empty files excluded:             {stats['empty_files']:>10,}")
    print(
        f"  Unique non-empty source hashes:   "
        f"{duplicates['unique_nonempty_hashes']:>10,}"
    )
    print(
        f"  Files in duplicate groups:        "
        f"{duplicates['files_in_duplicate_groups']:>10,}"
    )
    print(f"  Duplicate groups:                 {duplicates['duplicate_groups']:>10,}")
    print(f"  Redundant file count:             {duplicates['redundant_files']:>10,}")
    print(f"  Redundant source bytes:           {duplicates['redundant_bytes']:>10,}")

    print()
    print("Duplicate groups by scope")
    print(
        f"  {'Scope':21} {'Groups':>8} {'Files':>8} "
        f"{'Redundant files':>16} {'Redundant bytes':>17}"
    )
    for scope in ("within repository", "across repositories"):
        scope_stats = duplicates["by_scope"][scope]
        print(
            f"  {scope:21} {scope_stats['groups']:>8,} "
            f"{scope_stats['files']:>8,} {scope_stats['redundant_files']:>16,} "
            f"{scope_stats['redundant_bytes']:>17,}"
        )

    print()
    print("20 largest exact-duplicate groups (ranked by redundant source bytes)")
    for number, group in enumerate(duplicates["largest_groups"], start=1):
        print(
            f"  {number}. copies={group['copies']:,}, "
            f"source_bytes={group['source_bytes']:,}, "
            f"redundant_bytes={group['redundant_bytes']:,}, "
            f"scope={group['scope']}"
        )
        print(f"     SHA-256: {group['sha256']}")
        print(f"     Repositories: {', '.join(group['repositories'])}")
        print("     Paths:")
        for repo, relative_path in group["paths"]:
            print(f"       {repo} / {relative_path}")

    near_duplicates = stats["near_duplicates"]
    print()
    print("Exploratory near duplicates")
    print(
        "  Candidates: non-empty, at least "
        f"{NEAR_DUPLICATE_MIN_BYTES:,} UTF-8 bytes and "
        f"{NEAR_DUPLICATE_MIN_LINES:,} source lines"
    )
    print(
        "  Representation: sets of 5-token shingles; layout tokens and "
        "comments ignored"
    )
    print("  Exact duplicate pairs are skipped; no source normalization is applied")
    print(f"  Eligible files:                    {near_duplicates['eligible_files']:>10,}")
    print(
        f"  Candidate files analyzed:          "
        f"{near_duplicates['candidate_files_analyzed']:>10,}"
    )
    print(
        f"  Tokenization failures:             "
        f"{len(near_duplicates['token_errors']):>10,}"
    )
    print(
        f"  Files with no 5-token shingles:    "
        f"{near_duplicates['files_without_shingles']:>10,}"
    )
    print(f"  Pairwise comparisons performed:    {near_duplicates['comparisons']:>10,}")
    print(
        f"  Exact-duplicate pairs skipped:     "
        f"{near_duplicates['exact_pairs_skipped']:>10,}"
    )

    print()
    print("Near-duplicate similarity bands")
    for band in (">= 0.90", ">= 0.80 and < 0.90", ">= 0.70 and < 0.80"):
        print(f"  {band:22} {near_duplicates['similarity_bands'][band]:>10,} pairs")

    if near_duplicates["token_errors"]:
        print()
        print("Tokenization failures")
        for repo, relative_path, error in near_duplicates["token_errors"]:
            print(f"  {repo} / {relative_path}: {error}")

    print()
    print("30 highest-similarity non-identical pairs")
    for number, pair in enumerate(near_duplicates["highest_pairs"], start=1):
        left = pair["left"]
        right = pair["right"]
        print(
            f"  {number}. similarity={pair['similarity']:.6f}, "
            f"same_repository={'yes' if pair['same_repository'] else 'no'}"
        )
        print(
            f"     A: {left['repo']} / {left['path']} "
            f"({left['source_bytes']:,} bytes, {left['source_lines']:,} lines, "
            f"{left['jax_relevance']}, {left['path_category']})"
        )
        print(
            f"     B: {right['repo']} / {right['path']} "
            f"({right['source_bytes']:,} bytes, {right['source_lines']:,} lines, "
            f"{right['jax_relevance']}, {right['path_category']})"
        )

    print()
    print("Near-duplicate analysis limitations")
    print("  Files below either size threshold are not examined.")
    print("  Token strings are exact, so identifier or literal changes reduce similarity.")
    print("  Comments and layout are ignored, and shingle sets discard repetition counts.")
    print("  Similar pairs are reported independently; they are not clustered.")
    print("  Pairwise comparison is quadratic and will not scale to a much larger corpus.")


def main() -> int:
    """Analyze the raw dataset without modifying it."""
    try:
        stats = analyze_dataset(DATASET_PATH)
    except (OSError, RuntimeError) as error:
        print(f"Error: {error}")
        return 1

    print_report(stats, DATASET_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
