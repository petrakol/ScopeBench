"""Write checksums and a small source/validation receipt for exact release artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

if __package__:
    from .check_wheel import ROOT, STUDY_PACKS, frozen_study_inventory
else:
    from check_wheel import ROOT, STUDY_PACKS, frozen_study_inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-sha", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--verification-reference", help="Optional reference to actual manual check results"
    )
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.target_sha):
        parser.error("target-sha must be the full reviewed source SHA")
    checksums = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.artifacts
    }
    if len(checksums) != len(args.artifacts):
        parser.error("artifact basenames must be unique")
    frozen = frozen_study_inventory(ROOT)
    receipt = {
        "schema_version": "scopebench.release_receipt.v2",
        "source_sha": args.target_sha,
        "package_version": args.version,
        "artifacts": checksums,
        "study_freeze_manifests": {
            name: frozen[name + "/freeze_manifest.json"] for name in STUDY_PACKS
        },
        "receipt_environment": {"python": platform.python_version(), "platform": platform.system()},
        "validation": {
            "verification_reference": args.verification_reference,
            "required_checks": [
                "make check TEST_ARGS=",
                "make demo",
                "make audit",
                "make package-check",
            ],
            "required_interpreters": ["3.10.22", "3.11.18"],
            "human_evidence": "Development instrument; software validation is not a human study.",
            "receipt_boundary": "This unsigned receipt lists required manual checks and a supplied reference; it does not establish that checks ran or passed.",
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
