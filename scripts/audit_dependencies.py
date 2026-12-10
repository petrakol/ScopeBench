"""Audit the locked runtime graph for this interpreter in an isolated temporary file."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="scopebench-audit-") as temporary:
        requirements = Path(temporary) / "runtime.txt"
        subprocess.run(
            [
                "uv",
                "export",
                "--quiet",
                "--locked",
                "--no-dev",
                "--no-emit-project",
                "--format",
                "requirements.txt",
                "--output-file",
                str(requirements),
            ],
            check=True,
            cwd=root,
            timeout=60,
        )
        print(
            json.dumps(
                {"python": platform.python_version(), "platform": platform.system()},
                sort_keys=True,
            ),
            flush=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--require-hashes",
                "--disable-pip",
                "-r",
                str(requirements),
            ],
            check=True,
            cwd=root,
            timeout=240,
        )


if __name__ == "__main__":
    main()
