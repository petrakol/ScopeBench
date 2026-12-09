"""Validate/freeze a prospective plan or verify a frozen consistency manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scopebench.research_plan import freeze_plan, verify_plan_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--plan", type=Path, required=True)
    freeze.add_argument("--study-dir", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    freeze.add_argument("--source-commit")
    verify = sub.add_parser("verify")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--study-dir", type=Path, required=True)
    verify.add_argument("--config-id")
    verify.add_argument("--mode", choices=("scripted", "offline", "replay", "live"))
    verify.add_argument("--actual-run", type=Path, help="JSON object of actual run fields to bind.")
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            result = freeze_plan(
                args.plan, args.study_dir, args.out, source_commit=args.source_commit
            )
            summary = {"status": result["status"], "output": str(args.out)}
        else:
            result = verify_plan_manifest(
                args.manifest,
                args.study_dir,
                expected_config_id=args.config_id,
                expected_mode=args.mode,
                expected_run=json.loads(args.actual_run.read_text()) if args.actual_run else None,
            )
            summary = {key: result[key] for key in ("status", "manifest_sha256", "plan_sha256")}
    except (OSError, ValueError, KeyError, TypeError) as error:
        detail = (
            "; ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                for item in error.errors(include_input=False, include_url=False)
            )
            if isinstance(error, ValidationError)
            else str(error)
        )
        parser.exit(2, f"Plan validation failed: {detail}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
