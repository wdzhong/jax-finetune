"""Clone the repositories selected in data/repos.json."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPOS_FILE = PROJECT_ROOT / "data" / "repos.json"
REPOS_DIR = PROJECT_ROOT / "repos"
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


def write_repositories(path: Path, repositories: list[Any]) -> None:
    """Write the updated repository manifest with stable formatting."""
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(repositories, file, indent=2)
        file.write("\n")


def main() -> int:
    """Clone enabled repositories and record commit and license metadata."""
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
    print("Collection finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
