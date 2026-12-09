"""Export blind review forms or validate/import explicitly supplied annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from scopebench.study_review import (
    adjudicate_annotations,
    annotation_agreement,
    export_reviews,
    import_reviews,
    validate_external_submission,
    validate_reviews,
)
import json
from typing import Any
from scopebench.study import default_study_dir


def _write_new(path: Path, payload: Any, *, jsonl: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        if jsonl:
            for row in payload:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        else:
            json.dump(payload, handle, indent=2)
            handle.write("\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "validate", "import"):
        command = commands.add_parser(name)
        command.add_argument("--study-dir", type=Path, default=default_study_dir())
        if name != "export":
            command.add_argument("--reviews", type=Path, required=True)
            command.add_argument(
                "--reviewer", required=True, help="Identity supplied by the actual reviewer"
            )
            command.add_argument("--manifest", type=Path, help="Original export freeze manifest")
        else:
            command.add_argument("--partition")
            command.add_argument("--case-id", action="append")
        if name != "validate":
            command.add_argument("--out", type=Path, required=True)
    for name in ("agreement", "adjudicate", "external-validate"):
        command = commands.add_parser(name)
        command.add_argument("--study-dir", type=Path, default=default_study_dir())
        command.add_argument("--out", type=Path, required=True)
        if name != "external-validate":
            command.add_argument("--labels", type=Path, action="append", required=True)
        else:
            command.add_argument("--metadata", type=Path, required=True)
            command.add_argument("--known-study-dir", type=Path, action="append", default=[])
        if name == "adjudicate":
            command.add_argument("--decisions", type=Path, required=True)
            command.add_argument("--adjudicator", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            count = export_reviews(
                args.study_dir,
                args.out,
                partition=args.partition,
                case_ids=set(args.case_id) if args.case_id else None,
            )
            print(f"Exported {count} blind review forms and a frozen input manifest to {args.out}")
        elif args.command == "validate":
            labels = validate_reviews(
                args.study_dir, args.reviews, args.reviewer, manifest=args.manifest
            )
            print(
                f"Validated {len(labels)} supplied reviews; identity and independence are unverified"
            )
        elif args.command == "import":
            count = import_reviews(
                args.study_dir, args.reviews, args.reviewer, args.out, manifest=args.manifest
            )
            print(f"Imported {count} supplied annotations to {args.out}; originals preserved")
        elif args.command == "agreement":
            _write_new(args.out, annotation_agreement(args.study_dir, args.labels))
            print(f"Wrote actual supplied vote agreement to {args.out}; independence unverified")
        elif args.command == "adjudicate":
            labels = adjudicate_annotations(
                args.study_dir, args.labels, args.decisions, args.adjudicator
            )
            _write_new(args.out, labels, jsonl=True)
            print(f"Wrote {len(labels)} consensus/adjudicated labels with raw votes to {args.out}")
        else:
            report = validate_external_submission(
                args.study_dir, args.metadata, known_study_dirs=args.known_study_dir
            )
            _write_new(args.out, report)
            print(
                f"Validated {report['cases']} external inputs; authorship and withholding unverified"
            )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
