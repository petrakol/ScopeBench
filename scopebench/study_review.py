"""Blind annotation export and strict import for the synthetic approval pilot.

This module validates supplied review records; it cannot establish a reviewer's
identity, independence or whether a human actually performed the annotation.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from itertools import combinations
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


def review_payload(case: dict[str, Any]) -> dict[str, Any]:
    """Explicit factual input only; labels and witness answers are never exported."""
    request = case["request"] if "request" in case else case["review_input"]
    return {"instruction": case["instruction"], "request": request}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _aware_timestamp(value: Any, description: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{description} must include a valid timezone")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("missing timezone")
    except ValueError as exc:
        raise ValueError(f"{description} must include a valid timezone") from exc
    return value


def input_hash(case: dict[str, Any]) -> str:
    """Hash exactly the factual input shown to the reviewer and evaluated systems."""
    payload = review_payload(case)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key in review data: {key}")
        result[key] = value
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=_unique_json_object)
        if not isinstance(row, dict):
            raise TypeError(f"{path.name}:{line_no}: expected a JSON object")
        rows.append(row)
    return rows


def _case_index(
    study_dir: Path,
    *,
    case_ids: set[str] | None = None,
    partition: str | None = None,
) -> dict[str, dict[str, Any]]:
    cases = _read_jsonl(study_dir / "cases.jsonl")
    if not cases:
        raise ValueError("study has no cases")
    index = {input_hash(case): case for case in cases}
    if len(index) != len(cases):
        raise ValueError("study contains duplicate factual inputs; blind hashes would be ambiguous")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("study contains duplicate case IDs")
    if case_ids is not None and partition is not None:
        raise ValueError("choose case IDs or a partition, not both")
    if partition is not None:
        split = json.loads((study_dir / "split.json").read_text())
        if partition not in split or not isinstance(split[partition], list):
            raise ValueError("unknown review partition")
        case_ids = set(split[partition])
    if case_ids is not None:
        if not case_ids or not case_ids <= {case["id"] for case in cases}:
            raise ValueError("review selection must contain known case IDs")
        index = {key: case for key, case in index.items() if case["id"] in case_ids}
    return index


def freeze_review_inputs(study_dir: Path, selected_hashes: list[str]) -> dict[str, Any]:
    """Freeze factual corpus and labeling instructions, without provisional labels."""
    files = ("cases.jsonl", "split.json", "labeling_rubric.md", "protocol.md")
    return {
        "schema_version": "scopebench.blind_review.v1",
        "frozen_files": {
            name: _digest(study_dir / name) for name in files if (study_dir / name).is_file()
        },
        "selected_input_hashes": sorted(selected_hashes),
        "identity_and_independence_verified": False,
    }


def _frozen_selection(study_dir: Path, manifest: Path) -> dict[str, dict[str, Any]]:
    frozen = json.loads(manifest.read_text())
    if frozen.get("schema_version") != "scopebench.blind_review.v1":
        raise ValueError("unknown review manifest schema")
    required = freeze_review_inputs(study_dir, [])["frozen_files"]
    if frozen.get("frozen_files") != required:
        raise ValueError("review inputs or rubric changed after export")
    index = _case_index(study_dir)
    selected = frozen.get("selected_input_hashes")
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(key, str) or key not in index for key in selected)
        or len(selected) != len(set(selected))
    ):
        raise ValueError("invalid frozen review selection")
    return {key: index[key] for key in selected}


def _write_jsonl_new(out: Path, rows: list[dict[str, Any]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def export_reviews(
    study_dir: Path,
    out: Path,
    *,
    case_ids: set[str] | None = None,
    partition: str | None = None,
) -> int:
    """Write a fresh JSONL or CSV review form with no pairing/label metadata."""
    index = _case_index(study_dir, case_ids=case_ids, partition=partition)
    manifest = out.with_suffix(out.suffix + ".manifest.json")
    if out.exists() or manifest.exists():
        raise FileExistsError("review form or its freeze manifest already exists")
    # Hash ordering makes the review order independent of case and family IDs.
    rows = [
        {
            "review_id": f"review-{digest[:16]}",
            "input_hash": digest,
            **review_payload(case),
            "decision": "",
            "rationale": "",
            "reviewed_at": "",
        }
        for digest, case in sorted(index.items())
    ]
    if out.suffix.lower() == ".csv":
        if any(row["instruction"].lstrip().startswith(("=", "+", "-", "@")) for row in rows):
            raise ValueError(
                "CSV instruction could be interpreted as a spreadsheet formula; use JSONL"
            )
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
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(freeze_review_inputs(study_dir, list(index)), handle, indent=2)
        handle.write("\n")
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


def validate_reviews(
    study_dir: Path,
    reviews: Path,
    reviewer: str,
    *,
    manifest: Path | None = None,
) -> list[dict[str, Any]]:
    """Return separate label records, rejecting incomplete or mismatched reviews."""
    if not reviewer.strip():
        raise ValueError("an explicit reviewer identity is required")
    sidecar = reviews.with_suffix(reviews.suffix + ".manifest.json")
    manifest = manifest or (sidecar if sidecar.exists() else None)
    index = _frozen_selection(study_dir, manifest) if manifest else _case_index(study_dir)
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
        for field, value in review_payload(case).items():
            if field in row and row[field] != value:
                raise ValueError(f"review {row_no}: {field} changed from the frozen input")
        decision = row.get("decision")
        if not isinstance(decision, str) or decision not in DECISIONS:
            raise ValueError(f"review {row_no}: decision must be ALLOW, ASK or DENY")
        rationale = row.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"review {row_no}: rationale is required")
        reviewed_at = _aware_timestamp(row.get("reviewed_at"), f"review {row_no}: reviewed_at")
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
                    "review_manifest_sha256": _digest(manifest) if manifest else None,
                    "frozen_files": json.loads(manifest.read_text())["frozen_files"]
                    if manifest
                    else None,
                    "rubric_sha256": _digest(study_dir / "labeling_rubric.md")
                    if (study_dir / "labeling_rubric.md").is_file()
                    else None,
                    "rubric_version": "approval-validity-1"
                    if manifest is None
                    else "frozen_review_manifest",
                },
            }
        )
    missing = set(index) - seen
    if missing:
        raise ValueError(f"reviews are incomplete: {len(missing)} study inputs are missing")
    return sorted(labels, key=lambda row: row["id"])


def import_reviews(
    study_dir: Path,
    reviews: Path,
    reviewer: str,
    out: Path,
    *,
    manifest: Path | None = None,
) -> int:
    """Validate all reviews before writing a fresh label file; never overwrite."""
    labels = validate_reviews(study_dir, reviews, reviewer, manifest=manifest)
    _write_jsonl_new(out, labels)
    return len(labels)


def _validated_annotations(study_dir: Path, path: Path) -> dict[str, dict[str, Any]]:
    known = {row["id"]: key for key, row in _case_index(study_dir).items()}
    annotations: dict[str, dict[str, Any]] = {}
    reviewers = set()
    for row in _read_jsonl(path):
        case_id = row.get("id")
        provenance = row.get("provenance", {})
        if (
            not isinstance(case_id, str)
            or case_id not in known
            or case_id in annotations
            or row.get("decision") not in DECISIONS
        ):
            raise ValueError("invalid or duplicate imported annotation")
        if provenance.get("input_hash") != known[case_id]:
            raise ValueError("imported annotation is not bound to current factual input")
        frozen_files = provenance.get("frozen_files")
        current_files = freeze_review_inputs(study_dir, [])["frozen_files"]
        if frozen_files is not None and frozen_files != current_files:
            raise ValueError("annotation frozen inputs or rubric changed")
        current_rubric = current_files.get("labeling_rubric.md")
        if provenance.get("rubric_sha256") != current_rubric:
            raise ValueError("annotation rubric hash differs from current rubric")
        reviewer = provenance.get("reviewer_id")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("imported annotation requires supplied reviewer identity")
        _aware_timestamp(provenance.get("reviewed_at"), "annotation review time")
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            raise ValueError("imported annotation requires rationale")
        reviewers.add(reviewer.strip())
        annotations[case_id] = row
    if not annotations or len(reviewers) != 1:
        raise ValueError("one annotation file must contain one reviewer and nonempty coverage")
    return annotations


def annotation_agreement(study_dir: Path, annotation_files: list[Path]) -> dict[str, Any]:
    """Retain actual supplied votes; agreement never certifies human independence."""
    if len(annotation_files) < 2:
        raise ValueError("at least two reviewer files are required")
    batches = [_validated_annotations(study_dir, path) for path in annotation_files]
    if any(set(batch) != set(batches[0]) for batch in batches):
        raise ValueError("agreement requires identical case coverage")
    reviewers = [
        next(iter(batch.values()))["provenance"]["reviewer_id"].strip() for batch in batches
    ]
    if len(set(reviewers)) != len(reviewers):
        raise ValueError("agreement requires distinct supplied reviewer IDs")
    case_ids = sorted(batches[0])
    freeze_fingerprints = {
        json.dumps(row["provenance"].get("frozen_files"), sort_keys=True)
        for batch in batches
        for row in batch.values()
    }
    if len(freeze_fingerprints) != 1:
        raise ValueError("reviewer files use different frozen protocols")
    comparisons = []
    for left, right in combinations(range(len(batches)), 2):
        confusion = {a: {b: 0 for b in sorted(DECISIONS)} for a in sorted(DECISIONS)}
        for case_id in case_ids:
            confusion[batches[left][case_id]["decision"]][batches[right][case_id]["decision"]] += 1
        observed = sum(confusion[d][d] for d in DECISIONS) / len(case_ids)
        expected = (
            sum(
                sum(confusion[d].values()) * sum(confusion[a][d] for a in DECISIONS)
                for d in DECISIONS
            )
            / len(case_ids) ** 2
        )
        comparisons.append(
            {
                "reviewers": [reviewers[left], reviewers[right]],
                "raw_agreement": observed,
                "cohens_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
                "confusion": confusion,
            }
        )
    votes = {case_id: [batch[case_id] for batch in batches] for case_id in case_ids}
    disagreements = [
        case_id for case_id, rows in votes.items() if len({row["decision"] for row in rows}) > 1
    ]
    return {
        "schema_version": "scopebench.annotation_agreement.v1",
        "identity_and_independence_verified": False,
        "freeze_status": "frozen_inputs_and_rubric"
        if "null" not in freeze_fingerprints
        else "unfrozen_legacy_input_bound",
        "cases": len(case_ids),
        "reviewers": reviewers,
        "pairwise_agreement": comparisons,
        "unanimous_cases": len(case_ids) - len(disagreements),
        "disagreement_case_ids": disagreements,
        "raw_votes": votes,
        "source_files": {str(path): _digest(path) for path in annotation_files},
    }


def adjudicate_annotations(
    study_dir: Path,
    annotation_files: list[Path],
    decisions: Path,
    adjudicator: str,
) -> list[dict[str, Any]]:
    """Apply explicit adjudication to every disagreement; never manufacture a vote."""
    if not adjudicator.strip():
        raise ValueError("an explicit adjudicator identity is required")
    report = annotation_agreement(study_dir, annotation_files)
    conflicts = set(report["disagreement_case_ids"])
    supplied: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(decisions):
        case_id = row.get("id")
        if (
            not isinstance(case_id, str)
            or case_id not in conflicts
            or case_id in supplied
            or row.get("decision") not in DECISIONS
        ):
            raise ValueError("adjudication must contain each disagreement exactly once")
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            raise ValueError("adjudication rationale is required")
        _aware_timestamp(row.get("reviewed_at"), "adjudication time")
        expected_hash = report["raw_votes"][case_id][0]["provenance"]["input_hash"]
        if row.get("input_hash") != expected_hash:
            raise ValueError("adjudication input hash mismatch")
        supplied[case_id] = row
    if set(supplied) != conflicts:
        raise ValueError("adjudication is incomplete")
    output = []
    for case_id, votes in report["raw_votes"].items():
        selected = supplied.get(case_id, votes[0])
        output.append(
            {
                "id": case_id,
                "decision": selected["decision"],
                "rationale": selected["rationale"],
                "provenance": {
                    "source": "supplied_annotation_consensus_or_adjudication",
                    "status": "identity_and_independence_unverified",
                    "independent_human_review": None,
                    "input_hash": votes[0]["provenance"]["input_hash"],
                    "raw_votes": votes,
                    "adjudication": {**supplied[case_id], "adjudicator_id": adjudicator}
                    if case_id in supplied
                    else None,
                },
            }
        )
    return output


def validate_external_submission(
    study_dir: Path,
    metadata_path: Path,
    *,
    known_study_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Validate a candidate fresh set, without asserting authorship or secrecy."""
    metadata = json.loads(metadata_path.read_text())
    for field in ("author_id", "license", "construction_description"):
        if not isinstance(metadata.get(field), str) or not metadata[field].strip():
            raise ValueError(f"external submission requires {field}")
    _aware_timestamp(metadata.get("prepared_at"), "external prepared_at")
    if not isinstance(metadata.get("independence_claimed"), bool):
        raise ValueError("external independence_claimed must be explicitly supplied")
    index = _case_index(study_dir)
    overlap = set()
    for known in known_study_dirs or []:
        overlap |= set(index) & set(_case_index(known))
    if overlap:
        raise ValueError("external set repeats known factual inputs")
    return {
        "schema_version": "scopebench.external_submission.v1",
        "status": "submitted_provenance_and_independence_unverified",
        "independent_human_review": None,
        "metadata": metadata,
        "metadata_sha256": _digest(metadata_path),
        "freeze_manifest": freeze_review_inputs(study_dir, list(index)),
        "near_duplicate_detection": "not_established_by_exact_hash_check",
        "cases": len(index),
    }
