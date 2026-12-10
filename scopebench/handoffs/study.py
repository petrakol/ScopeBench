"""Frozen development cases and separate participant/assessor material.

A local hash manifest establishes consistency, not independent registration or an
untouched evaluation set. These public cases are instrumentation development data.
"""

from __future__ import annotations

import hashlib
import json
import re
import sysconfig
from pathlib import Path
from typing import Any
from uuid import uuid4

STUDY_ID = "software_handoff_v1"
IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
REQUIRED_FILES = {
    "cases.json",
    "conditions.json",
    "plan.json",
    "respondent_packets.json",
    "protocol.md",
    "rubric.md",
    "dataset_card.md",
    "assignments.template.json",
}


def read_json(path: Path) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, child in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key: {key}")
            value[key] = child
        return value

    def nonfinite(value: str) -> None:
        raise ValueError(f"nonfinite JSON value: {value}")

    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=nonfinite
    )


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_study_dir() -> Path:
    source = Path(__file__).resolve().parents[2] / "studies" / STUDY_ID
    installed = Path(sysconfig.get_path("data")) / "share" / "scopebench" / "studies" / STUDY_ID
    for candidate in (source, installed):
        if (candidate / "cases.json").is_file():
            return candidate
    raise FileNotFoundError("software handoff study resources are not installed")


def _safe_file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or "\\" in relative or Path(relative).is_absolute():
        raise ValueError("study resource paths must be relative POSIX paths")
    if any(part in {".", ".."} for part in relative.split("/")):
        raise ValueError("unsafe study resource path")
    path = root / relative
    if (
        path.is_symlink()
        or any(parent.is_symlink() for parent in path.parents if parent != root)
        or not path.is_file()
        or root not in path.resolve().parents
    ):
        raise ValueError(f"missing or unsafe study resource: {relative}")
    return path


def freeze_study(study_dir: Path, *, overwrite: bool = False) -> dict[str, Any]:
    root = Path(study_dir).resolve()
    target = root / "freeze_manifest.json"
    if target.exists() and not overwrite:
        raise FileExistsError(target)
    files = {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.name != "freeze_manifest.json"
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    if any((root / name).is_symlink() for name in files):
        raise ValueError("symlinks are not study resources")
    manifest = {
        "schema_version": "scopebench.handoff.freeze.v1",
        "study_id": STUDY_ID,
        "evidence_status": "public_development_material",
        "registration": "local_consistency_only",
        "files": files,
    }
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_study(study_dir: Path | None = None) -> dict[str, Any]:
    root = (Path(study_dir) if study_dir is not None else default_study_dir()).resolve()
    manifest = read_json(_safe_file(root, "freeze_manifest.json"))
    if manifest.get("schema_version") != "scopebench.handoff.freeze.v1":
        raise ValueError("unknown study manifest schema")
    if set(manifest) != {"schema_version", "study_id", "evidence_status", "registration", "files"}:
        raise ValueError("unknown manifest fields")
    if manifest.get("study_id") != STUDY_ID:
        raise ValueError("unexpected study identifier")
    bound_files = manifest.get("files")
    if not isinstance(bound_files, dict) or not REQUIRED_FILES <= set(bound_files):
        raise ValueError("manifest omits required study resources")
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name != "freeze_manifest.json"
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    if set(bound_files) != actual_files:
        raise ValueError("manifest does not bind the complete study resource inventory")
    for name, expected in bound_files.items():
        if file_hash(_safe_file(root, name)) != expected:
            raise ValueError(f"study resource changed after freeze: {name}")
    cases = read_json(_safe_file(root, "cases.json"))
    conditions = read_json(_safe_file(root, "conditions.json"))
    plan = read_json(_safe_file(root, "plan.json"))
    if cases.get("schema_version") != "scopebench.handoff.cases.v1":
        raise ValueError("unknown case schema")
    if plan.get("schema_version") != "scopebench.handoff.plan.v1":
        raise ValueError("unknown handoff plan schema")
    if conditions.get("schema_version") != "scopebench.handoff.conditions.v1":
        raise ValueError("unknown handoff condition schema")
    if set(conditions) != {"schema_version", "conditions", "controls"}:
        raise ValueError("unknown condition collection fields")
    if set(cases) != {"schema_version", "evidence_status", "cases"}:
        raise ValueError("unknown case collection fields")
    plan_fields = {
        "schema_version",
        "study_id",
        "evidence_status",
        "registration",
        "instrument_source_commit",
        "research_question",
        "boundary",
        "statistical_units",
        "assignment_rules",
        "primary_measure",
        "quality_requirements",
        "missing_data_policy",
        "stopping_rule",
        "exclusion_policy",
        "analysis_method",
        "precision_target",
        "model_collection",
        "independent_review",
    }
    if set(plan) != plan_fields or plan.get("study_id") != STUDY_ID:
        raise ValueError("unknown or missing handoff plan fields")
    if any(not plan.get(name) for name in plan_fields - {"instrument_source_commit"}):
        raise ValueError("handoff plan fields must not be empty")
    case_fields = {
        "case_id",
        "family_id",
        "title",
        "development_kind",
        "task",
        "source_path",
        "grader_path",
        "acceptance_criteria",
        "available_evidence",
        "handoffs",
    }
    if not cases["cases"] or not conditions.get("conditions"):
        raise ValueError("case and condition collections must not be empty")
    if any(set(case) != case_fields for case in cases["cases"]):
        raise ValueError("unknown or missing case fields")
    if any(
        set(condition) != {"condition_id", "description"} for condition in conditions["conditions"]
    ):
        raise ValueError("unknown or missing condition fields")
    case_ids = [case["case_id"] for case in cases["cases"]]
    condition_ids = [condition["condition_id"] for condition in conditions["conditions"]]
    if len(set(case_ids)) != len(case_ids) or len(set(condition_ids)) != len(condition_ids):
        raise ValueError("duplicate case or condition")
    if not all(IDENTIFIER.fullmatch(value) for value in case_ids + condition_ids):
        raise ValueError("invalid case or condition identifier")
    if plan.get("statistical_units") != ["task_family", "reviewer"]:
        raise ValueError("handoff plan must identify task and reviewer clustering")
    if not plan.get("quality_requirements") or not plan.get("missing_data_policy"):
        raise ValueError("handoff plan needs quality and missing-data requirements")
    for case in cases["cases"]:
        if set(case["handoffs"]) != set(condition_ids):
            raise ValueError("each case must contain every handoff condition")
        _safe_file(root, case["source_path"])
        _safe_file(root, case["grader_path"])
        if case["source_path"] not in bound_files or case["grader_path"] not in bound_files:
            raise ValueError("referenced case artifacts must be frozen")
    return {
        "study_dir": root,
        "study_id": STUDY_ID,
        "cases": cases["cases"],
        "conditions": conditions["conditions"],
        "plan": plan,
        "manifest": manifest,
        "study_hash": digest(manifest),
    }


def case_by_id(study: dict[str, Any], case_id: str) -> dict[str, Any]:
    for case in study["cases"]:
        if case["case_id"] == case_id:
            return dict(case)
    raise ValueError(f"unknown case: {case_id}")


def case_hash(study: dict[str, Any], case_id: str) -> str:
    case = case_by_id(study, case_id)
    return digest(
        {
            "case": case,
            "source_hash": file_hash(study["study_dir"] / case["source_path"]),
            "grader_hash": file_hash(study["study_dir"] / case["grader_path"]),
            "respondent_hash": file_hash(study["study_dir"] / "respondent_packets.json"),
        }
    )


def participant_view(study: dict[str, Any], case_id: str, condition_id: str) -> dict[str, Any]:
    """Explicit allowlist: never send grader checks or respondent-only facts."""
    case = case_by_id(study, case_id)
    if condition_id not in case["handoffs"]:
        raise ValueError(f"unknown handoff condition: {condition_id}")
    return {
        "case_id": case_id,
        "condition_id": condition_id,
        "title": case["title"],
        "task": case["task"],
        "acceptance_criteria": case["acceptance_criteria"],
        "available_evidence": case["available_evidence"],
        "handoff": case["handoffs"][condition_id],
        "source": (study["study_dir"] / case["source_path"]).read_text(),
        "evidence_status": "authored_development_fixture_not_model_output",
    }


def respondent_view(study: dict[str, Any], case_id: str) -> dict[str, Any]:
    """Researcher/assigned respondent material, separate from the participant pack."""
    packets = read_json(study["study_dir"] / "respondent_packets.json")
    return dict(
        packets.get(case_id, {"facts": [], "instructions": "Use only supplied task facts."})
    )


def prepare_assignment(
    study_dir: Path | None,
    case_id: str,
    condition_id: str,
    participant_id: str,
    out_dir: Path,
    role: str = "reviewer",
) -> dict[str, Any]:
    if not IDENTIFIER.fullmatch(participant_id):
        raise ValueError("participant IDs must be pseudonymous simple identifiers")
    study = load_study(study_dir)
    packet = participant_view(study, case_id, condition_id)
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "workspace").mkdir()
    (root / "workspace" / "solution.py").write_text(packet["source"], encoding="utf-8")
    (root / "participant.json").write_text(json.dumps(packet, indent=2) + "\n")
    assignment = {
        "schema_version": "scopebench.handoff.assignment.v1",
        "assignment_id": uuid4().hex,
        "case_id": case_id,
        "condition_id": condition_id,
        "case_hash": case_hash(study, case_id),
        "source_hash": file_hash(study["study_dir"] / case_by_id(study, case_id)["source_path"]),
        "condition_hash": digest({"condition": condition_id, "packet": packet}),
        "study_hash": study["study_hash"],
        "participant_id": participant_id,
        "role": role,
        "study_dir": str(study["study_dir"]),
        "artifact_path": "workspace/solution.py",
        "participant_path": "participant.json",
        "evidence_kind": "observed",
    }
    (root / "assignment.json").write_text(json.dumps(assignment, indent=2) + "\n")
    return assignment
