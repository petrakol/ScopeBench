"""Atomic publication for new evidence files and complete local run bundles.

These helpers protect cooperative writers and never replace existing evidence.
They do not authenticate the content or replace a backup/retention policy.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

T = TypeVar("T")


def is_report_directory(directory: Path) -> bool:
    """Reserve directories containing both report.json and manifest.json, even older formats."""
    return (directory / "report.json").is_file() and (directory / "manifest.json").is_file()


def validate_run_parent(path: Path) -> Path:
    """Resolve an output root and preserve existing sealed reports along the whole path."""
    out = path.expanduser().resolve()
    for directory in (out, *out.parents):
        if is_report_directory(directory):
            raise ValueError(
                f"The output is inside a saved report ({directory}). "
                "Choose a sibling directory with --out."
            )
    return out


def encoded_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_new_bytes(path: Path, data: bytes) -> None:
    """Publish fully written bytes with an atomic no-clobber hard link."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".scopebench-evidence-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def atomic_new_json(path: Path, value: Any) -> None:
    # Encode before creating any final file, including for nonfinite values.
    atomic_new_bytes(path, encoded_json(value))


def atomic_replace_json(path: Path, value: Any) -> None:
    """Explicit authoring replacement; never used to revise observed evidence."""
    path = Path(path)
    data = encoded_json(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".scopebench-authoring-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


@contextmanager
def _publication_lock(path: Path) -> Iterator[None]:
    """Serialize cooperative publication, including empty-directory races."""
    lock = path.parent / (".scopebench-" + path.name + ".publish.lock")
    with lock.open("a+b") as handle:
        if os.name == "nt":  # pragma: no cover - native Windows alternative
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # type: ignore[attr-defined]
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_bundle(path: Path, builder: Callable[[Path], T]) -> T:
    """Build privately, then publish the whole directory at a new final path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=path.parent, prefix=".scopebench-" + path.name + "-stage-"))
    try:
        with _publication_lock(path):
            if os.path.lexists(path):
                raise FileExistsError(path)
            result = builder(staging)
            if os.path.lexists(path):
                raise FileExistsError(path)
            os.rename(staging, path)
            return result
    finally:
        if staging.exists():
            shutil.rmtree(staging)
