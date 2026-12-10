"""Write checksums and a small source/validation receipt for exact release artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-sha", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.target_sha):
        parser.error("target-sha must be the full reviewed source SHA")
    root = Path(__file__).resolve().parents[1]
    checksums = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.artifacts
    }
    if len(checksums) != len(args.artifacts):
        parser.error("artifact basenames must be unique")
    source_freeze = root / "studies/software_handoff_v1/freeze_manifest.json"
    receipt = {
        "schema_version": "scopebench.release_receipt.v1",
        "source_sha": args.target_sha,
        "package_version": args.version,
        "artifacts": checksums,
        "study_freeze_sha256": hashlib.sha256(source_freeze.read_bytes()).hexdigest(),
        "build_environment": {"python": platform.python_version(), "platform": platform.system()},
        "validation": {
            "workflow_run": (
                f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/"
                f"{os.environ['GITHUB_RUN_ID']}"
                if os.environ.get("GITHUB_REPOSITORY") and os.environ.get("GITHUB_RUN_ID")
                else None
            ),
            "required_workflow_checks": [
                "make check TEST_ARGS=",
                "make demo",
                "make audit",
                "make package-check",
            ],
            "interpreters": ["3.10.22", "3.11.18"],
            "human_evidence": "Development instrument; software validation is not a human study.",
            "receipt_boundary": "The workflow gate and linked run provide execution evidence; this unsigned receipt alone does not authenticate it.",
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / "validation-receipt.json"
    with target.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    checksums[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    with (args.out_dir / "SHA256SUMS").open("x", encoding="utf-8") as handle:
        handle.write("".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items())))


if __name__ == "__main__":
    main()
