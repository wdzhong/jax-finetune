"""Shared path-classification rules for corpus scripts."""

from pathlib import PurePosixPath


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
