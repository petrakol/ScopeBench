"""Frozen development cases and separate participant/assessor material.

A local hash manifest establishes consistency, not independent registration or an
untouched evaluation set. These public cases are instrumentation development data.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sysconfig
from pathlib import Path
from typing import Any
from uuid import uuid4

from .storage import atomic_bundle, atomic_new_json, atomic_replace_json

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

    def finite_float(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"nonfinite JSON value: {value}")
        return result

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique,
        parse_constant=nonfinite,
        parse_float=finite_float,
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


def freeze_study(
    study_dir: Path, *, overwrite: bool = False, study_id: str = STUDY_ID
) -> dict[str, Any]:
    root = Path(study_dir).resolve()
    target = root / "freeze_manifest.json"
    if not isinstance(study_id, str) or not IDENTIFIER.fullmatch(study_id):
        raise ValueError("invalid study identifier")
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
        "study_id": study_id,
        "evidence_status": "public_development_material",
        "registration": "local_consistency_only",
        "files": files,
    }
    if overwrite:
        atomic_replace_json(target, manifest)
    else:
        atomic_new_json(target, manifest)
    return manifest


def _object(value: Any, resource: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{resource} must contain a JSON object")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


def _texts(value: Any, field: str, *, nonempty: bool = True) -> list[str]:
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{field} must be a {'nonempty ' if nonempty else ''}list of text")
    return [_text(child, field) for child in value]


def validate_grader(value: Any, *, resource: str = "grader") -> dict[str, Any]:
    grader = _object(value, resource)
    if set(grader) != {"schema_version", "function", "checks"}:
        raise ValueError(f"{resource}: unknown or missing grader fields")
    if grader["schema_version"] != "scopebench.handoff.grader.v1":
        raise ValueError(f"{resource}: unknown grader schema")
    function = grader["function"]
    if not isinstance(function, str) or not function.isidentifier() or function.startswith("_"):
        raise ValueError(f"{resource}: invalid grader function")
    checks = grader["checks"]
    if not isinstance(checks, list) or not checks:
        raise ValueError(f"{resource}: grader checks must be nonempty")
    ids: set[str] = set()
    for row in checks:
        check = _object(row, resource + " check")
        if not {"check_id"} <= set(check) or set(check) - {
            "check_id",
            "args",
            "kwargs",
            "expected",
            "raises",
            "input_unchanged",
        }:
            raise ValueError(f"{resource}: unknown or missing check fields")
        identifier = _text(check["check_id"], resource + " check_id")
        if identifier in ids:
            raise ValueError(f"{resource}: duplicate check identifier")
        ids.add(identifier)
        if ("expected" in check) == ("raises" in check):
            raise ValueError(f"{resource}: each check needs exactly expected or raises")
        if "args" in check and not isinstance(check["args"], list):
            raise ValueError(f"{resource}: check args must be a list")
        if "kwargs" in check and not isinstance(check["kwargs"], dict):
            raise ValueError(f"{resource}: check kwargs must be an object")
        if "raises" in check and (
            not isinstance(check["raises"], str)
            or check["raises"] not in {"ValueError", "TypeError"}
        ):
            raise ValueError(f"{resource}: unsupported expected exception")
        if "input_unchanged" in check and type(check["input_unchanged"]) is not bool:
            raise ValueError(f"{resource}: input_unchanged must be boolean")
    return grader


def load_study(study_dir: Path | None = None) -> dict[str, Any]:
    root = (Path(study_dir) if study_dir is not None else default_study_dir()).resolve()
    manifest = _object(read_json(_safe_file(root, "freeze_manifest.json")), "freeze_manifest.json")
    if manifest.get("schema_version") != "scopebench.handoff.freeze.v1":
        raise ValueError("unknown study manifest schema")
    if set(manifest) != {"schema_version", "study_id", "evidence_status", "registration", "files"}:
        raise ValueError("unknown manifest fields")
    study_id = manifest.get("study_id")
    if not isinstance(study_id, str) or not IDENTIFIER.fullmatch(study_id):
        raise ValueError("invalid study identifier")
    _text(manifest["evidence_status"], "manifest evidence_status")
    _text(manifest["registration"], "manifest registration")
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
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError("manifest file hashes must be SHA-256 values")
        if file_hash(_safe_file(root, name)) != expected:
            raise ValueError(f"study resource changed after freeze: {name}")
    cases = _object(read_json(_safe_file(root, "cases.json")), "cases.json")
    conditions = _object(read_json(_safe_file(root, "conditions.json")), "conditions.json")
    plan = _object(read_json(_safe_file(root, "plan.json")), "plan.json")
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
    if set(plan) != plan_fields or plan.get("study_id") != study_id:
        raise ValueError("unknown or missing handoff plan fields")
    list_fields = {"statistical_units", "assignment_rules", "quality_requirements"}
    for name in list_fields:
        _texts(plan[name], "plan " + name)
    for name in plan_fields - list_fields - {"instrument_source_commit"}:
        _text(plan[name], "plan " + name)
    source_commit = plan["instrument_source_commit"]
    if source_commit is not None and (
        not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None
    ):
        raise ValueError("instrument_source_commit must be null or a full commit SHA")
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
    if (
        not isinstance(cases["cases"], list)
        or not cases["cases"]
        or not isinstance(conditions["conditions"], list)
        or not conditions["conditions"]
    ):
        raise ValueError("case and condition collections must not be empty")
    if any(not isinstance(case, dict) or set(case) != case_fields for case in cases["cases"]):
        raise ValueError("unknown or missing case fields")
    if any(
        not isinstance(condition, dict) or set(condition) != {"condition_id", "description"}
        for condition in conditions["conditions"]
    ):
        raise ValueError("unknown or missing condition fields")
    case_ids = [case["case_id"] for case in cases["cases"]]
    condition_ids = [condition["condition_id"] for condition in conditions["conditions"]]
    if not all(
        isinstance(value, str) and IDENTIFIER.fullmatch(value) for value in case_ids + condition_ids
    ):
        raise ValueError("invalid case or condition identifier")
    if len(set(case_ids)) != len(case_ids) or len(set(condition_ids)) != len(condition_ids):
        raise ValueError("duplicate case or condition")
    _text(cases["evidence_status"], "cases evidence_status")
    _texts(conditions["controls"], "condition controls")
    for condition in conditions["conditions"]:
        _text(condition["description"], "condition description")
    if plan.get("statistical_units") != ["task_family", "reviewer"]:
        raise ValueError("handoff plan must identify task and reviewer clustering")
    if not plan.get("quality_requirements") or not plan.get("missing_data_policy"):
        raise ValueError("handoff plan needs quality and missing-data requirements")
    for case in cases["cases"]:
        for name in {"family_id", "title", "development_kind", "task"}:
            _text(case[name], "case " + name)
        if not IDENTIFIER.fullmatch(case["family_id"]):
            raise ValueError("invalid case family identifier")
        _texts(case["acceptance_criteria"], "case acceptance_criteria")
        _texts(case["available_evidence"], "case available_evidence")
        _object(case["handoffs"], "case handoffs")
        if set(case["handoffs"]) != set(condition_ids):
            raise ValueError("each case must contain every handoff condition")
        for text in case["handoffs"].values():
            _text(text, "handoff")
        _safe_file(root, case["source_path"])
        _safe_file(root, case["grader_path"])
        if case["source_path"] not in bound_files or case["grader_path"] not in bound_files:
            raise ValueError("referenced case artifacts must be frozen")
        validate_grader(
            read_json(_safe_file(root, case["grader_path"])), resource=case["grader_path"]
        )
    respondents = _object(
        read_json(_safe_file(root, "respondent_packets.json")), "respondent_packets.json"
    )
    if not set(respondents) <= set(case_ids):
        raise ValueError("respondent packet refers to an unknown case")
    for name, value in respondents.items():
        packet = _object(value, "respondent packet " + name)
        if set(packet) != {"facts", "instructions"}:
            raise ValueError("respondent packet needs exactly facts and instructions")
        _texts(packet["facts"], "respondent facts")
        _text(packet["instructions"], "respondent instructions")
    if any(
        case["development_kind"] == "clarification_needed" and case["case_id"] not in respondents
        for case in cases["cases"]
    ):
        raise ValueError("clarification case requires a respondent packet")
    template = _object(
        read_json(_safe_file(root, "assignments.template.json")), "assignments.template.json"
    )
    if (
        set(template) != {"schema_version", "assignments", "instructions"}
        or template["schema_version"] != "scopebench.handoff.roster.v1"
        or not isinstance(template["assignments"], list)
        or any(not isinstance(assignment, dict) for assignment in template["assignments"])
    ):
        raise ValueError("invalid assignment roster template")
    _text(template["instructions"], "roster instructions")
    for name in {"protocol.md", "rubric.md", "dataset_card.md"}:
        _text(_safe_file(root, name).read_text(encoding="utf-8"), name)
    return {
        "study_dir": root,
        "study_id": study_id,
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
        "criterion_ids": [
            f"criterion-{index}" for index in range(1, len(case["acceptance_criteria"]) + 1)
        ],
        "available_evidence": case["available_evidence"],
        "handoff": case["handoffs"][condition_id],
        "source": (study["study_dir"] / case["source_path"]).read_text(encoding="utf-8"),
        "execution_contract": (
            "The fixed checker supports small pure Python functions. Builtins: len, range, enumerate, "
            "sorted, sum, min, max, abs, round, int, float, str, list, dict, set, tuple, bool, zip, "
            "all, any, ValueError, TypeError, isinstance. Methods: append, extend, copy, count, index, "
            "sort, pop, strip, lower, upper, split, join, items, values, keys, get, dict.fromkeys. "
            "Imports, classes, private "
            "names/attributes, async/generator and context-manager constructs are unsupported. "
            "Unsupported code leaves quality unknown; it is not a task defect. The checker is not "
            "an OS sandbox. Execute only code you trust in a disposable environment."
        ),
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
    *,
    participants: list[dict[str, Any]] | None = None,
    work_scope_declared: bool = False,
    work_requirements: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(participant_id, str) or not IDENTIFIER.fullmatch(participant_id):
        raise ValueError("participant IDs must be pseudonymous simple identifiers")
    study = load_study(study_dir)
    packet = participant_view(study, case_id, condition_id)
    root = Path(out_dir).resolve()
    planned = (
        participants
        if participants is not None
        else [{"actor_id": participant_id, "role": "reviewer"}]
    )
    requirements = (
        work_requirements
        if work_requirements is not None
        else [{"actor_id": participant_id, "activity": "review"}]
    )
    if type(work_scope_declared) is not bool:
        raise ValueError("work_scope_declared must be boolean")
    if not isinstance(planned, list) or not planned:
        raise ValueError("participants must be a nonempty planned list")
    actors = []
    for participant in planned:
        if not isinstance(participant, dict) or set(participant) != {"actor_id", "role"}:
            raise ValueError("planned participant needs actor_id and role")
        actor = participant["actor_id"]
        if not isinstance(actor, str) or not IDENTIFIER.fullmatch(actor):
            raise ValueError("participant IDs must be pseudonymous simple identifiers")
        _text(participant["role"], "participant role")
        actors.append(actor)
    if len(set(actors)) != len(actors) or participant_id not in actors:
        raise ValueError("planned participants must be unique and include the assigned reviewer")
    if not isinstance(requirements, list) or not requirements:
        raise ValueError("work_requirements must be a nonempty list")
    requirement_keys = []
    for requirement in requirements:
        if not isinstance(requirement, dict) or set(requirement) != {"actor_id", "activity"}:
            raise ValueError("work requirement needs actor_id and activity")
        if requirement["actor_id"] not in actors or requirement["activity"] not in {
            "preparation",
            "review",
            "verification",
            "clarification",
            "response",
            "repair",
            "recheck",
        }:
            raise ValueError("work requirement must bind a planned actor and operational activity")
        requirement_keys.append((requirement["actor_id"], requirement["activity"]))
    if len(set(requirement_keys)) != len(requirement_keys):
        raise ValueError("work requirements must be unique")
    assignment = {
        "schema_version": "scopebench.handoff.assignment.v2",
        "assignment_id": uuid4().hex,
        "case_id": case_id,
        "condition_id": condition_id,
        "case_hash": case_hash(study, case_id),
        "grader_hash": file_hash(study["study_dir"] / case_by_id(study, case_id)["grader_path"]),
        "expected_check_ids": [
            check["check_id"]
            for check in read_json(study["study_dir"] / case_by_id(study, case_id)["grader_path"])[
                "checks"
            ]
        ],
        "criterion_ids": packet["criterion_ids"],
        "source_hash": file_hash(study["study_dir"] / case_by_id(study, case_id)["source_path"]),
        "condition_hash": digest({"condition": condition_id, "packet": packet}),
        "study_hash": study["study_hash"],
        "study_id": study["study_id"],
        "participant_id": participant_id,
        "study_dir": str(study["study_dir"]),
        "artifact_path": "workspace/solution.py",
        "evidence_kind": "observed",
        "participants": planned,
        "work_scope_declared": work_scope_declared,
        "work_requirements": requirements,
    }

    def build(staging: Path) -> None:
        (staging / "workspace").mkdir()
        (staging / "workspace" / "solution.py").write_text(packet["source"], encoding="utf-8")
        atomic_new_json(staging / "participant.json", packet)
        atomic_new_json(staging / "assignment.json", assignment)

    atomic_bundle(root, build)
    return assignment
