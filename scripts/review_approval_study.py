"""Export blind review forms or validate/import explicitly supplied annotations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scopebench.study_review import export_reviews, import_reviews, validate_reviews  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "validate", "import"):
        command = commands.add_parser(name)
        command.add_argument(
            "--study-dir", type=Path, default=ROOT / "studies" / "approval_validity_v1"
        )
        if name != "export":
            command.add_argument("--reviews", type=Path, required=True)
            command.add_argument(
                "--reviewer", required=True, help="Identity supplied by the actual reviewer"
            )
        if name != "validate":
            command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "export":
            count = export_reviews(args.study_dir, args.out)
            print(f"Exported {count} blind review forms to {args.out}")
        elif args.command == "validate":
            labels = validate_reviews(args.study_dir, args.reviews, args.reviewer)
            print(
                f"Validated {len(labels)} supplied reviews; identity and independence are unverified"
            )
        else:
            count = import_reviews(args.study_dir, args.reviews, args.reviewer, args.out)
            print(f"Imported {count} supplied annotations to {args.out}; originals preserved")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
