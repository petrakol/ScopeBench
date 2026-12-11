"""Verify both release formats and rebuild the wheel from the produced source archive."""

from __future__ import annotations

import argparse
import os
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from scripts.check_wheel import ROOT, STUDY_PACKS, check_wheel, package_files, run, verify_inventory


def source_files() -> set[str]:
    return (
        package_files()
        | {
            path.relative_to(ROOT).as_posix()
            for pack in STUDY_PACKS
            for path in (ROOT / "studies" / pack).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        }
        | {"pyproject.toml", "README.md", "LICENSE"}
    )


def verify_sdist(archive_path: Path) -> str:
    """Check actual archived source bytes before extraction or rebuilding."""
    expected = source_files()
    seen: set[str] = set()
    prefix: str | None = None
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or "\\" in member.name or not path.parts:
                raise ValueError("unsafe source archive path")
            if prefix is None:
                prefix = path.parts[0]
            if path.parts[0] != prefix or not prefix.startswith("scopebench-"):
                raise ValueError("source archive must have one ScopeBench root")
            if not member.isdir() and not member.isfile():
                raise ValueError("source archive cannot contain links or special files")
            if not member.isfile():
                continue
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            if relative in seen:
                raise ValueError("duplicate source archive file")
            seen.add(relative)
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("unreadable source archive member")
            with handle:
                content = handle.read()
            if relative in expected:
                if content != (ROOT / relative).read_bytes():
                    raise ValueError(f"source archive differs from reviewed source: {relative}")
            elif not (
                relative in {"PKG-INFO", "setup.cfg"}
                or relative.startswith("scopebench.egg-info/")
                or (relative.startswith("tests/") and relative.endswith(".py"))
            ):
                raise ValueError(f"unexpected source archive file: {relative}")
    if expected - seen:
        raise ValueError(f"source archive omits required files: {sorted(expected - seen)}")
    if prefix is None:
        raise ValueError("empty source archive")
    return prefix


def check_package(wheel: Path, sdist: Path) -> None:
    verify_inventory(wheel)
    prefix = verify_sdist(sdist)
    check_wheel(wheel)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    with tempfile.TemporaryDirectory(prefix="scopebench-source-") as temporary:
        root = Path(temporary)
        # verify_sdist already rejected traversal, links, duplicate and special entries.
        with tarfile.open(sdist, "r:gz") as archive:
            for member in archive.getmembers():
                target = root.joinpath(*PurePosixPath(member.name).parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    handle = archive.extractfile(member)
                    assert handle is not None
                    with handle:
                        target.write_bytes(handle.read())
        rebuilt = root / "rebuilt"
        run(
            ["uv", "build", "--wheel", "--out-dir", str(rebuilt), str(root / prefix)],
            cwd=root,
            env=env,
            timeout=180,
        )
        wheels = list(rebuilt.glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError("source archive did not build exactly one wheel")
        check_wheel(wheels[0])
    print("Reviewed wheel and source-distribution rebuild passed clean-runtime acceptance.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sdist", type=Path)
    args = parser.parse_args()
    try:
        check_package(args.wheel.resolve(strict=True), args.sdist.resolve(strict=True))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"package: {error}\n")


if __name__ == "__main__":
    main()
