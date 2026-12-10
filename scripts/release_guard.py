"""Release refusal rules used by the real publication workflow, without network writes."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReleaseRequest:
    version: str
    tag: str
    target_sha: str
    head_sha: str
    main_sha: str
    workflow_ref: str
    workflow_sha: str
    package_version: str
    notes: str


def validate_request(request: ReleaseRequest) -> str:
    if request.workflow_ref != "refs/heads/main":
        raise ValueError("Dispatch the reviewed release workflow from main.")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", request.version):
        raise ValueError("Version must be numeric major.minor.patch.")
    if request.tag != "v" + request.version:
        raise ValueError("Tag must be vVERSION.")
    if not re.fullmatch(r"[0-9a-f]{40}", request.target_sha):
        raise ValueError("target_sha must be a full lowercase commit SHA.")
    if any(
        value != request.target_sha
        for value in (request.head_sha, request.main_sha, request.workflow_sha)
    ):
        raise ValueError("target_sha must equal the current reviewed main and workflow commit.")
    if request.package_version != request.version:
        raise ValueError("Requested version does not match pyproject.toml.")
    if not request.notes.strip():
        raise ValueError("Reviewed release notes are missing or empty.")
    return request.target_sha


def validate_publication(
    target_sha: str, current_main: str, existing_tag: str | None, release_exists: bool
) -> None:
    if current_main != target_sha:
        raise ValueError("Main changed after verification; review and dispatch the new SHA.")
    if release_exists:
        raise ValueError("Release already exists; published evidence is never replaced.")
    if existing_tag and existing_tag != target_sha:
        raise ValueError("Existing tag points elsewhere; refusing to move it.")


def git_value(root: Path, ref: str) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", ref], cwd=root, text=True, timeout=10
    ).strip()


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("request", "publish"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        if args.phase == "request":
            # The release workflow deliberately selects Python 3.11 for TOML support.
            import tomllib

            root = args.root.resolve()
            version, tag, target = (os.environ[key] for key in ("VERSION", "TAG", "TARGET_SHA"))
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
                os.environ["WORKFLOW_REF"],
                os.environ["WORKFLOW_SHA"],
                tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
                    "version"
                ],
                notes,
            )
            validated = validate_request(request)
            output = os.environ.get("GITHUB_OUTPUT")
            if output:
                with Path(output).open("a", encoding="utf-8") as handle:
                    handle.write("target_sha=" + validated + "\n")
            print("Reviewed source, package version, tag and notes match.")
        else:
            repository = os.environ["GH_REPO"]
            target, tag = os.environ["TARGET_SHA"], os.environ["TAG"]
            if not re.fullmatch(r"[0-9a-f]{40}", target):
                raise ValueError("target_sha must be a full lowercase commit SHA.")
            if tag != "v" + os.environ["VERSION"]:
                raise ValueError("Tag must be vVERSION.")
            current = github_object(repository, "git/ref/heads/main")
            if current is None:
                raise ValueError("Main ref is missing.")
            release = github_object(repository, "releases/tags/" + tag)
            existing = github_object(repository, "git/ref/tags/" + tag)
            validate_publication(
                target,
                current["object"]["sha"],
                existing["object"]["sha"] if existing else None,
                release is not None,
            )
            if os.environ.get("GITHUB_OUTPUT"):
                with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as handle:
                    handle.write("create_tag=" + str(existing is None).lower() + "\n")
            print("Publication source is still current and no evidence will be replaced.")
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        parser.exit(2, f"release: {error}\n")


if __name__ == "__main__":
    main()
