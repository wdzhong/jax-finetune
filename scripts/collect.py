"""Clone the repositories selected in data/repos.json."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPOS_FILE = PROJECT_ROOT / "data" / "repos.json"
REPOS_DIR = PROJECT_ROOT / "repos"
RAW_DATASET_FILE = PROJECT_ROOT / "data" / "raw" / "code.jsonl"
LICENSE_FILENAMES = (
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "COPYING",
    "COPYING.txt",
    "NOTICE",
)
APACHE_2_0_MARKERS = (
    "Apache License",
    "Version 2.0, January 2004",
)
EXCLUDED_SOURCE_DIRECTORIES = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "build",
    "dist",
}


def load_repositories(path: Path) -> list[Any]:
    """Load the repository entries from a JSON manifest."""
    try:
        with path.open(encoding="utf-8") as file:
            repositories = json.load(file)
    except FileNotFoundError as error:
        raise RuntimeError(f"Repository manifest not found: {path}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"Repository manifest is not valid JSON: {path} "
            f"(line {error.lineno}, column {error.colno})"
        ) from error
    except OSError as error:
        raise RuntimeError(f"Could not read repository manifest: {error}") from error

    if not isinstance(repositories, list):
        raise RuntimeError("Repository manifest must contain a JSON array.")

    return repositories


def clone_repository(repo: str, url: str, destination: Path) -> bool:
    """Clone one repository, returning whether the clone succeeded."""
    if destination.is_dir():
        print(f"[skip]  {repo}: {destination} already exists")
        return True

    if destination.exists():
        print(
            f"[error] {repo}: destination exists but is not a directory: "
            f"{destination}",
            file=sys.stderr,
        )
        return False

    print(f"[clone] {repo}")
    print(f"        {url} -> {destination}")

    try:
        subprocess.run(
            ["git", "clone", url, str(destination)],
            check=True,
        )
    except FileNotFoundError:
        print(
            "[error] Git was not found. Install Git and ensure 'git' is on PATH.",
            file=sys.stderr,
        )
        return False
    except subprocess.CalledProcessError as error:
        print(
            f"[error] Git clone failed for {repo} with exit code "
            f"{error.returncode}.",
            file=sys.stderr,
        )
        return False

    print(f"[done]  {repo}")
    return True


def get_head_commit(repo: str, repository_dir: Path) -> str | None:
    """Return the repository's full HEAD commit SHA."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_dir,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print(
            "[error] Git was not found. Install Git and ensure 'git' is on PATH.",
            file=sys.stderr,
        )
        return None
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip() if error.stderr else "unknown Git error"
        print(f"[error] Could not read HEAD for {repo}: {details}", file=sys.stderr)
        return None

    commit = result.stdout.strip()
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        print(f"[error] Git returned an invalid commit SHA for {repo}: {commit}", file=sys.stderr)
        return None

    print(f"[commit] {repo}: {commit}")
    return commit


def find_license_files(repository_dir: Path) -> list[str]:
    """Return recognized license filenames found at the repository root."""
    return [
        filename
        for filename in LICENSE_FILENAMES
        if (repository_dir / filename).is_file()
    ]


def detect_license(repository_dir: Path, license_files: list[str]) -> str | None:
    """Detect Apache 2.0 when every recorded license file clearly matches."""
    if not license_files:
        return None

    for filename in license_files:
        try:
            text = (repository_dir / filename).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            print(f"[warning] Could not read {filename}: {error}", file=sys.stderr)
            return None

        if not all(marker in text for marker in APACHE_2_0_MARKERS):
            return None

    return "Apache-2.0"


def iter_python_files(repository_dir: Path):
    """Yield Python files while pruning known non-source directories."""
    for root, directories, filenames in os.walk(repository_dir):
        directories[:] = sorted(
            directory
            for directory in directories
            if directory.lower() not in EXCLUDED_SOURCE_DIRECTORIES
        )
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                yield Path(root) / filename


def classify_python_file(path: Path) -> tuple[str, str | None]:
    """Classify a Python file from its parsed import statements."""
    try:
        with tokenize.open(path) as file:
            tree = ast.parse(file.read(), filename=str(path))
    except (OSError, SyntaxError, ValueError) as error:
        return "ecosystem", str(error)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
                alias.name == "jax" or alias.name.startswith("jax.")
                for alias in node.names
            ):
            return "direct", None

        if isinstance(node, ast.ImportFrom) and node.level == 0:
            module = node.module or ""
            if module == "jax" or module.startswith("jax."):
                return "direct", None

    return "ecosystem", None


def write_repositories(path: Path, repositories: list[Any]) -> None:
    """Write the updated repository manifest with stable formatting."""
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(repositories, file, indent=2)
        file.write("\n")


def write_raw_dataset(path: Path, repositories: list[Any]) -> None:
    """Write one raw JSONL record for every candidate Python file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".jsonl.tmp")

    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            for entry in repositories:
                if entry.get("include") is not True:
                    continue

                repo = entry["repo"]
                repository_dir = REPOS_DIR / repo.replace("/", "__")
                python_files = sorted(
                    iter_python_files(repository_dir),
                    key=lambda file: file.relative_to(repository_dir).as_posix(),
                )

                for source_path in python_files:
                    relative_path = source_path.relative_to(repository_dir).as_posix()
                    try:
                        source = source_path.read_bytes().decode("utf-8")
                    except (OSError, UnicodeDecodeError) as error:
                        raise RuntimeError(
                            f"Could not read {repo}/{relative_path} as UTF-8: {error}"
                        ) from error

                    jax_relevance, parse_error = classify_python_file(source_path)
                    if parse_error is not None:
                        print(
                            f"[warning] {repo}/{relative_path}: could not parse; "
                            "classified as ecosystem",
                            file=sys.stderr,
                        )

                    record = {
                        "repo": repo,
                        "commit": entry["commit"],
                        "path": relative_path,
                        "license": entry["license_detected"],
                        "jax_relevance": jax_relevance,
                        "source": source,
                    }
                    output.write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                    )
                    output.write("\n")

        temporary_path.replace(path)
    except (OSError, RuntimeError):
        temporary_path.unlink(missing_ok=True)
        raise


def validate_raw_dataset(path: Path) -> dict[str, int | bool]:
    """Parse the JSONL output and validate its record schema."""
    expected_fields = {
        "repo",
        "commit",
        "path",
        "license",
        "jax_relevance",
        "source",
    }
    records = 0
    direct = 0
    ecosystem = 0
    empty_source = 0
    all_lines_parse = True
    all_fields_exact = True

    with path.open(encoding="utf-8") as dataset:
        for line in dataset:
            records += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                all_lines_parse = False
                continue

            all_fields_exact &= set(record) == expected_fields
            direct += record.get("jax_relevance") == "direct"
            ecosystem += record.get("jax_relevance") == "ecosystem"
            empty_source += record.get("source") == ""

    return {
        "records": records,
        "direct": direct,
        "ecosystem": ecosystem,
        "empty_source": empty_source,
        "bytes": path.stat().st_size,
        "all_lines_parse": all_lines_parse,
        "all_fields_exact": all_fields_exact,
    }


def main() -> int:
    """Collect repository metadata and raw Python source records."""
    try:
        repositories = load_repositories(REPOS_FILE)
        REPOS_DIR.mkdir(parents=True, exist_ok=True)
    except (RuntimeError, OSError) as error:
        print(f"[error] {error}", file=sys.stderr)
        return 1

    failures = 0

    for position, entry in enumerate(repositories, start=1):
        if not isinstance(entry, dict):
            print(
                f"[error] Manifest entry {position} must be a JSON object.",
                file=sys.stderr,
            )
            failures += 1
            continue

        repo = entry.get("repo")

        if entry.get("include") is not True:
            print(f"[skip]  {repo or f'entry {position}'}: include is not true")
            continue

        url = entry.get("url")
        if not isinstance(repo, str) or len(repo.split("/")) != 2:
            print(
                f"[error] Entry {position} has an invalid 'repo'; expected owner/name.",
                file=sys.stderr,
            )
            failures += 1
            continue

        if not isinstance(url, str) or not url:
            print(
                f"[error] {repo} has a missing or invalid 'url'.",
                file=sys.stderr,
            )
            failures += 1
            continue

        owner, name = repo.split("/")
        destination = REPOS_DIR / f"{owner}__{name}"
        if not clone_repository(repo, url, destination):
            failures += 1
            continue

        commit = get_head_commit(repo, destination)
        if commit is None:
            failures += 1
            continue

        entry["commit"] = commit
        license_files = find_license_files(destination)
        entry["license_files"] = license_files
        entry["license_detected"] = detect_license(destination, license_files)

        if license_files:
            print(f"[license] {repo}: {', '.join(license_files)}")
        else:
            print(f"[license] {repo}: no root license file found")
        print(f"[detected] {repo}: {entry['license_detected'] or 'unknown'}")

    if failures:
        print(f"Collection finished with {failures} error(s).", file=sys.stderr)
        return 1

    try:
        write_repositories(REPOS_FILE, repositories)
    except OSError as error:
        print(f"[error] Could not write repository manifest: {error}", file=sys.stderr)
        return 1

    print(f"[write] Updated repository metadata in {REPOS_FILE}")

    try:
        write_raw_dataset(RAW_DATASET_FILE, repositories)
        validation = validate_raw_dataset(RAW_DATASET_FILE)
    except (OSError, RuntimeError) as error:
        print(f"[error] Could not write raw dataset: {error}", file=sys.stderr)
        return 1

    print(f"[write] Wrote raw Python source to {RAW_DATASET_FILE}")
    print(
        "[validate] "
        + ", ".join(f"{name}={value}" for name, value in validation.items())
    )
    print("Collection finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
