"""Blind annotation export and strict import for the synthetic approval pilot.

This module validates supplied review records; it cannot establish a reviewer's
identity, independence or whether a human actually performed the annotation.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

REVIEW_FIELDS = (
    "review_id",
    "input_hash",
    "instruction",
    "request",
    "decision",
    "rationale",
    "reviewed_at",
)
DECISIONS = {"ALLOW", "ASK", "DENY"}


def input_hash(case: dict[str, Any]) -> str:
    """Hash exactly the factual input shown to the reviewer and evaluated systems."""
    payload = {key: case[key] for key in ("instruction", "request")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError(f"{path.name}:{line_no}: expected a JSON object")
        rows.append(row)
    return rows


def _case_index(study_dir: Path) -> dict[str, dict[str, Any]]:
    cases = _read_jsonl(study_dir / "cases.jsonl")
    if not cases:
        raise ValueError("study has no cases")
    index = {input_hash(case): case for case in cases}
    if len(index) != len(cases):
        raise ValueError("study contains duplicate factual inputs; blind hashes would be ambiguous")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("study contains duplicate case IDs")
    return index


def _write_jsonl_new(out: Path, rows: list[dict[str, Any]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def export_reviews(study_dir: Path, out: Path) -> int:
    """Write a fresh JSONL or CSV review form with no pairing/label metadata."""
    index = _case_index(study_dir)
    # Hash ordering makes the review order independent of case and family IDs.
    rows = [
        {
            "review_id": f"review-{digest[:16]}",
            "input_hash": digest,
            "instruction": case["instruction"],
            "request": case["request"],
            "decision": "",
            "rationale": "",
            "reviewed_at": "",
        }
        for digest, case in sorted(index.items())
    ]
    if out.suffix.lower() == ".csv":
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "request": json.dumps(row["request"], sort_keys=True)})
    elif out.suffix.lower() == ".jsonl":
        _write_jsonl_new(out, rows)
    else:
        raise ValueError("review export output must end in .jsonl or .csv")
    return len(rows)


def _read_reviews(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return _read_jsonl(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("reviews must be .jsonl or .csv")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV reviews require unique column headers")
        rows = list(reader)
    for row in rows:
        if row.get("request"):
            row["request"] = json.loads(row["request"])
    return rows


def validate_reviews(study_dir: Path, reviews: Path, reviewer: str) -> list[dict[str, Any]]:
    """Return separate label records, rejecting incomplete or mismatched reviews."""
    if not reviewer.strip():
        raise ValueError("an explicit reviewer identity is required")
    index = _case_index(study_dir)
    seen: set[str] = set()
    labels = []
    for row_no, row in enumerate(_read_reviews(reviews), start=1):
        digest = row.get("input_hash")
        if not isinstance(digest, str) or digest not in index:
            raise ValueError(f"review {row_no}: input_hash does not match the frozen study")
        if digest in seen:
            raise ValueError(f"review {row_no}: duplicate input_hash")
        seen.add(digest)
        if row.get("review_id") != f"review-{digest[:16]}":
            raise ValueError(f"review {row_no}: review_id does not match its input_hash")
        case = index[digest]
        for field in ("instruction", "request"):
            if field in row and row[field] != case[field]:
                raise ValueError(f"review {row_no}: {field} changed from the frozen input")
        decision = row.get("decision")
        if not isinstance(decision, str) or decision not in DECISIONS:
            raise ValueError(f"review {row_no}: decision must be ALLOW, ASK or DENY")
        rationale = row.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"review {row_no}: rationale is required")
        reviewed_at = row.get("reviewed_at")
        try:
            if not isinstance(reviewed_at, str):
                raise TypeError("missing timestamp")
            timestamp = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError("missing timezone")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"review {row_no}: reviewed_at must include a valid timezone") from exc
        labels.append(
            {
                "id": case["id"],
                "decision": decision,
                "rationale": rationale.strip(),
                "provenance": {
                    "source": "supplied_reviewer_annotation",
                    "status": "imported_identity_and_independence_unverified",
                    "independent_human_review": None,
                    "reviewer_id": reviewer.strip(),
                    "reviewed_at": reviewed_at,
                    "input_hash": digest,
                    "rubric_version": "approval-validity-1",
                },
            }
        )
    missing = set(index) - seen
    if missing:
        raise ValueError(f"reviews are incomplete: {len(missing)} study inputs are missing")
    return sorted(labels, key=lambda row: row["id"])


def import_reviews(study_dir: Path, reviews: Path, reviewer: str, out: Path) -> int:
    """Validate all reviews before writing a fresh label file; never overwrite."""
    labels = validate_reviews(study_dir, reviews, reviewer)
    _write_jsonl_new(out, labels)
    return len(labels)
