"""Manual exact-source release checks; this command never publishes or changes GitHub."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReleaseRequest:
    version: str
    tag: str
    target_sha: str
    head_sha: str
    main_sha: str
    package_version: str
    notes: str


def validate_request(request: ReleaseRequest) -> str:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", request.version):
        raise ValueError("Version must be numeric major.minor.patch.")
    if request.tag != "v" + request.version:
        raise ValueError("Tag must be vVERSION.")
    if not re.fullmatch(r"[0-9a-f]{40}", request.target_sha):
        raise ValueError("target_sha must be a full lowercase commit SHA.")
    if any(value != request.target_sha for value in (request.head_sha, request.main_sha)):
        raise ValueError("target_sha must equal the current reviewed main and checked-out commit.")
    if request.package_version != request.version:
        raise ValueError("Requested version does not match pyproject.toml.")
    if not request.notes.strip():
        raise ValueError("Reviewed release notes are missing or empty.")
    return request.target_sha


def validate_publication(
    target_sha: str, current_main: str, existing_tag: str | None, release_exists: bool
) -> None:
    if current_main != target_sha:
        raise ValueError("Main changed after verification; review and verify the new SHA.")
    if release_exists:
        raise ValueError("Release already exists; published evidence is never replaced.")
    if existing_tag and existing_tag != target_sha:
        raise ValueError("Existing tag points elsewhere; refusing to move it.")


def git_value(root: Path, ref: str) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", ref], cwd=root, text=True, timeout=10
    ).strip()


def require_clean_source(root: Path) -> None:
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root, text=True, timeout=10
    ).strip()
    if status:
        raise ValueError("Source checkout has uncommitted changes or untracked files.")


def parse_api_response(returncode: int, output: str, error: str) -> dict | None:
    """Only an actual HTTP404 means absent; transport/auth failures fail closed."""
    normalized = output.replace("\r\n", "\n")
    header, separator, body = normalized.partition("\n\n")
    status = re.match(r"HTTP/\S+\s+(\d{3})", header)
    if not status or not separator:
        raise ValueError("GitHub query did not return an HTTP status and JSON body")
    if status[1] == "404":
        return None
    if returncode or status[1] != "200":
        raise ValueError(f"GitHub query failed (HTTP{status[1]}): {error.strip()}")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("GitHub query returned an unexpected object")
    return value


def github_object(repository: str, suffix: str) -> dict | None:
    result = subprocess.run(
        ["gh", "api", "--include", f"repos/{repository}/{suffix}"],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    return parse_api_response(result.returncode, result.stdout, result.stderr)


def tag_commit(repository: str, reference: dict) -> str:
    """Resolve a tag reference to its commit without changing any GitHub object."""
    value = reference.get("object")
    seen: set[str] = set()
    for _ in range(10):
        if not isinstance(value, dict):
            raise ValueError("Tag reference has no Git object.")
        sha, kind = value.get("sha"), value.get("type")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("Tag object must have a full lowercase SHA.")
        if kind == "commit":
            return sha
        if kind != "tag":
            raise ValueError("Tag must ultimately point to a commit.")
        if sha in seen:
            raise ValueError("Annotated tag objects form a cycle.")
        seen.add(sha)
        resolved = github_object(repository, "git/tags/" + sha)
        if resolved is None:
            raise ValueError("Annotated tag object is missing.")
        value = resolved.get("object")
    raise ValueError("Annotated tag chain exceeds ten objects.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("request", "publish"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--version", help="Exact reviewed package version")
    parser.add_argument("--tag", help="Exact tag vVERSION")
    parser.add_argument("--target-sha", help="Full reviewed main commit SHA")
    parser.add_argument(
        "--repository", help="GitHub owner/repository for the read-only publication check"
    )
    args = parser.parse_args()
    try:
        version = args.version or os.environ.get("VERSION", "")
        tag = args.tag or os.environ.get("TAG", "")
        target = args.target_sha or os.environ.get("TARGET_SHA", "")
        if not version or not tag or not target:
            raise ValueError(
                "Supply --version, --tag and --target-sha (or VERSION, TAG, TARGET_SHA)."
            )
        if args.phase == "request":
            # Run this manual source check on Python 3.11+ for TOML support.
            if sys.version_info < (3, 11):
                raise ValueError("The manual source check requires Python3.11+ for TOML support.")
            import tomllib

            root = args.root.resolve()
            require_clean_source(root)
            if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
                raise ValueError("Version must be numeric major.minor.patch.")
            notes_path = root / "docs" / ("release_" + version + ".md")
            notes = notes_path.read_text(encoding="utf-8") if notes_path.is_file() else ""
            request = ReleaseRequest(
                version,
                tag,
                target,
                git_value(root, "HEAD"),
                git_value(root, "refs/remotes/origin/main"),
                tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
                    "version"
                ],
                notes,
            )
            validated = validate_request(request)
            print(f"Reviewed source {validated}, package version, tag and notes match.")
        else:
            repository = args.repository or os.environ.get("GH_REPO", "")
            if not repository:
                raise ValueError("Supply --repository (or GH_REPO) for the read-only GitHub check.")
            if not re.fullmatch(r"[0-9a-f]{40}", target):
                raise ValueError("target_sha must be a full lowercase commit SHA.")
            if tag != "v" + version:
                raise ValueError("Tag must be vVERSION.")
            current = github_object(repository, "git/ref/heads/main")
            if current is None:
                raise ValueError("Main ref is missing.")
            release = github_object(repository, "releases/tags/" + tag)
            existing = github_object(repository, "git/ref/tags/" + tag)
            validate_publication(
                target,
                current["object"]["sha"],
                tag_commit(repository, existing) if existing else None,
                release is not None,
            )
            print("Publication check passed; no tag or release was created or changed.")
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        parser.exit(2, f"release: {error}\n")


if __name__ == "__main__":
    main()
