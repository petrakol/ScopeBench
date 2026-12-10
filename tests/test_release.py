"""Exact-source release refusal behavior, without publishing any GitHub objects."""

from dataclasses import replace
import io
import os
import sys
import tarfile

import pytest

from scripts.release_guard import (
    ReleaseRequest,
    parse_api_response,
    validate_publication,
    validate_request,
)
from scripts.check_package import source_files, verify_sdist
from scripts.check_wheel import ROOT, run


@pytest.fixture
def release_request():
    sha = "a" * 40
    return ReleaseRequest(
        "0.7.0", "v0.7.0", sha, sha, sha, "refs/heads/main", sha, "0.7.0", "Notes"
    )


def test_reviewed_exact_source_is_accepted(release_request):
    assert validate_request(release_request) == "a" * 40
    validate_publication("a" * 40, "a" * 40, None, False)
    validate_publication("a" * 40, "a" * 40, "a" * 40, False)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("workflow_ref", "refs/heads/feature", "from main"),
        ("version", "0.7.0-dev", "numeric"),
        ("tag", "v0.6.2", "vVERSION"),
        ("target_sha", "short", "full lowercase"),
        ("head_sha", "b" * 40, "current reviewed main"),
        ("main_sha", "b" * 40, "current reviewed main"),
        ("workflow_sha", "b" * 40, "current reviewed main"),
        ("package_version", "0.6.2", "pyproject.toml"),
        ("notes", " \n", "missing or empty"),
    ],
)
def test_invalid_release_request_refuses(release_request, field, value, message):
    with pytest.raises(ValueError, match=message):
        validate_request(replace(release_request, **{field: value}))


@pytest.mark.parametrize(
    "main,tag,exists,message",
    [
        ("b" * 40, None, False, "Main changed"),
        ("a" * 40, "b" * 40, False, "tag points elsewhere"),
        ("a" * 40, "a" * 40, True, "already exists"),
    ],
)
def test_publication_refuses_changed_or_existing_evidence(main, tag, exists, message):
    with pytest.raises(ValueError, match=message):
        validate_publication("a" * 40, main, tag, exists)


def test_missing_github_object_is_distinct_from_failed_query():
    assert parse_api_response(1, 'HTTP/2.0 404 Not Found\n\n{"message":"Not Found"}', "") is None
    assert parse_api_response(0, 'HTTP/2.0 200 OK\r\n\r\n{"object":{"sha":"abc"}}', "") == {
        "object": {"sha": "abc"}
    }
    with pytest.raises(ValueError, match="HTTP403"):
        parse_api_response(1, 'HTTP/2.0 403 Forbidden\n\n{"message":"Forbidden"}', "denied")
    with pytest.raises(ValueError, match="HTTP status"):
        parse_api_response(1, "", "connection failed")


def source_archive(tmp_path, *, change=None, extra=None):
    target = tmp_path / "scopebench-source.tar.gz"
    with tarfile.open(target, "w:gz") as archive:
        for name in sorted(source_files()):
            data = (ROOT / name).read_bytes()
            if name == change:
                data += b"\nchanged\n"
            member = tarfile.TarInfo("scopebench-source/" + name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        if extra is not None:
            archive.addfile(extra)
    return target


def test_source_distribution_accepts_exact_reviewed_bytes(tmp_path):
    assert verify_sdist(source_archive(tmp_path)) == "scopebench-source"


def test_source_distribution_refuses_changed_frozen_resource(tmp_path):
    path = source_archive(
        tmp_path, change="studies/software_handoff_v1/candidates/clamp_correct.py"
    )
    with pytest.raises(ValueError, match="differs from reviewed source"):
        verify_sdist(path)


@pytest.mark.parametrize("kind", ["traversal", "symlink", "private"])
def test_source_distribution_refuses_unsafe_or_unexpected_members(tmp_path, kind):
    member = tarfile.TarInfo(
        "../outside" if kind == "traversal" else "scopebench-source/.scopebench-runs/private.json"
    )
    if kind == "symlink":
        member.type = tarfile.SYMTYPE
        member.linkname = "outside"
    with pytest.raises(ValueError, match="unsafe|links|unexpected"):
        verify_sdist(source_archive(tmp_path, extra=member))


def test_package_smoke_timeout_is_bounded_and_identifies_command(tmp_path):
    with pytest.raises(RuntimeError, match="package check timed out"):
        run(
            [sys.executable, "-c", "while True: pass"],
            cwd=tmp_path,
            env=os.environ.copy(),
            timeout=0.2,
        )
