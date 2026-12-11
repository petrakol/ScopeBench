"""Inspect recording fidelity against a supplied, permissioned timing reference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, get_args
from uuid import uuid4

from .records import Activity, derive, parse_session
from .storage import atomic_bundle, atomic_new_json, validate_run_parent
from .study import IDENTIFIER, file_hash, read_json

TOLERANCES = {
    "max_absolute_timing_error_seconds",
    "max_missing_actor_stages",
    "max_recording_burden_seconds",
}
OBSERVATION_FIELDS = {
    "assignment_id",
    "actor_id",
    "activity",
    "reference_seconds",
    "recording_burden_seconds",
    "omitted_work_reason",
}


def _seconds(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite nonnegative seconds or null")
    return float(value)


def _comparison(value: float | None, tolerance: float | None, complete: bool) -> str:
    if value is None or tolerance is None or not complete:
        return "unknown"
    return "met" if value <= tolerance else "exceeded"


def diagnose_pilot(report_dir: Path, reference: Path, out: Path) -> Path:
    """Publish a new diagnostic without changing the report or reference observation."""
    from .cli import replay_report

    report_dir = report_dir.expanduser().resolve()
    report = replay_report(report_dir)
    if report["evidence_kind"] != "observed":
        raise ValueError("a timing pilot requires observed recordings")
    supplied = read_json(reference)
    fields = {
        "schema_version",
        "source_report_manifest_sha256",
        "observer_id",
        "timing_reference_description",
        "permission_reference",
        "predeclared_tolerances",
        "observations",
    }
    if (
        not isinstance(supplied, dict)
        or not fields <= set(supplied)
        or set(supplied) - fields - {"instructions"}
    ):
        raise ValueError("the timing reference has unknown or missing fields")
    if supplied["schema_version"] != "scopebench.pilot.reference.v1":
        raise ValueError("unsupported pilot timing-reference schema")
    manifest_hash = file_hash(report_dir / "manifest.json")
    if supplied["source_report_manifest_sha256"] != manifest_hash:
        raise ValueError("the timing reference must bind this exact report manifest")
    for field in ("observer_id", "timing_reference_description", "permission_reference"):
        if not isinstance(supplied[field], str) or not supplied[field].strip():
            raise ValueError(f"the timing reference needs actual {field}")
    tolerances = supplied["predeclared_tolerances"]
    if not isinstance(tolerances, dict) or set(tolerances) != TOLERANCES:
        raise ValueError("supply the three predeclared tolerances, leaving unknown values null")
    parsed_tolerances = {key: _seconds(value, key) for key, value in tolerances.items()}
    missing_limit = parsed_tolerances["max_missing_actor_stages"]
    if missing_limit is not None and not missing_limit.is_integer():
        raise ValueError("max_missing_actor_stages must be a whole count or null")
    observations = supplied["observations"]
    if not isinstance(observations, list):
        raise ValueError("timing observations must be a list")

    manifest = read_json(report_dir / "manifest.json")
    collection = manifest["collection_receipt"]
    plan = collection["plan"] if collection is not None else None
    pilot_plan = plan.get("pilot") if isinstance(plan, dict) else None
    planned_tolerances = (
        pilot_plan.get("predeclared_tolerances") if isinstance(pilot_plan, dict) else None
    )
    tolerances_bound_to_plan = planned_tolerances is not None
    if tolerances_bound_to_plan:
        if not isinstance(planned_tolerances, dict) or set(planned_tolerances) != TOLERANCES:
            raise ValueError("the sealed collection plan has invalid pilot tolerances")
        planned_values = {key: _seconds(value, key) for key, value in planned_tolerances.items()}
        if planned_values != parsed_tolerances:
            raise ValueError("reference tolerances differ from the sealed collection plan")

    assignments = read_json(report_dir / "inputs/assignments.json")
    indexed = {a["assignment_id"]: a for a in assignments}
    recorded: dict[tuple[str, str, str], float] = {}
    expected = {
        (a["assignment_id"], requirement["actor_id"], requirement["activity"])
        for a in assignments
        for requirement in a["work_requirements"]
    }
    sessions = read_json(report_dir / "inputs/sessions.json")
    timing_complete = len(sessions) == len(assignments)
    for value in sessions:
        facts = derive(parse_session(value))
        timing_complete = timing_complete and facts["timing_complete"]
        for interval in facts["intervals"]:
            if interval["activity"] != "measurement":
                key = (value["assignment_id"], interval["actor_id"], interval["activity"])
                recorded[key] = recorded.get(key, 0) + interval["duration_seconds"]
                expected.add(key)

    references: dict[tuple[str, str, str], dict] = {}
    for row in observations:
        if not isinstance(row, dict) or set(row) != OBSERVATION_FIELDS:
            raise ValueError("a reference observation has unknown or missing fields")
        if not isinstance(row["assignment_id"], str) or row["assignment_id"] not in indexed:
            raise ValueError("reference observation refers to an unassigned task")
        if not isinstance(row["actor_id"], str) or not IDENTIFIER.fullmatch(row["actor_id"]):
            raise ValueError("reference observation needs a pseudonymous actor ID")
        if not isinstance(row["activity"], str) or row["activity"] not in set(
            get_args(Activity)
        ) - {"measurement"}:
            raise ValueError("reference observation needs an operational activity")
        for field_name in ("reference_seconds", "recording_burden_seconds"):
            _seconds(row[field_name], field_name)
        if row["omitted_work_reason"] is not None and (
            not isinstance(row["omitted_work_reason"], str)
            or not row["omitted_work_reason"].strip()
        ):
            raise ValueError("an omitted-work reason must be text or null")
        identity = (row["assignment_id"], row["actor_id"], row["activity"])
        if identity in references:
            raise ValueError("duplicate actor/stage reference observation")
        references[identity] = row

    rows: list[dict[str, Any]] = []
    for key in sorted(expected | set(references)):
        reference_row = references.get(key)
        reference_seconds = reference_row["reference_seconds"] if reference_row else None
        lower_bound = recorded.get(key, 0.0)
        rows.append(
            {
                "assignment_id": key[0],
                "actor_id": key[1],
                "activity": key[2],
                "recorded_seconds_lower_bound": lower_bound,
                "reference_seconds": reference_seconds,
                "absolute_discrepancy_seconds": abs(lower_bound - reference_seconds)
                if reference_seconds is not None
                else None,
                "recording_burden_seconds": reference_row["recording_burden_seconds"]
                if reference_row
                else None,
                "omitted_work_reason": reference_row["omitted_work_reason"]
                if reference_row
                else None,
                "actor_in_recorded_roster": key[1]
                in {p["actor_id"] for p in indexed[key[0]]["participants"]},
                "has_recorded_interval": key in recorded,
            }
        )
    complete_references = bool(rows) and all(r["reference_seconds"] is not None for r in rows)
    complete_burden = bool(rows) and all(r["recording_burden_seconds"] is not None for r in rows)
    declared_scope = all(a["work_scope_declared"] for a in assignments)
    discrepancies = [r["absolute_discrepancy_seconds"] for r in rows]
    maximum = max((value for value in discrepancies if value is not None), default=None)
    omitted = sum(
        r["reference_seconds"] > 0 and not r["has_recorded_interval"]
        for r in rows
        if r["reference_seconds"] is not None
    )
    burden = sum(
        r["recording_burden_seconds"] for r in rows if r["recording_burden_seconds"] is not None
    )
    comparisons = {
        "timing": _comparison(
            maximum,
            parsed_tolerances["max_absolute_timing_error_seconds"],
            complete_references and timing_complete and declared_scope and tolerances_bound_to_plan,
        ),
        "coverage": _comparison(
            float(omitted),
            missing_limit,
            complete_references and declared_scope and tolerances_bound_to_plan,
        ),
        "burden": _comparison(
            burden,
            parsed_tolerances["max_recording_burden_seconds"],
            complete_burden and tolerances_bound_to_plan,
        ),
    }
    status = (
        "repair_required"
        if "exceeded" in comparisons.values()
        else "within_supplied_tolerances"
        if set(comparisons.values()) == {"met"}
        else "inconclusive"
    )
    result = {
        "schema_version": "scopebench.pilot.diagnostic.v1",
        "status": status,
        "source_report_manifest_sha256": manifest_hash,
        "reference_sha256": file_hash(reference),
        "observer_id": supplied["observer_id"],
        "timing_reference_description": supplied["timing_reference_description"],
        "permission_reference": supplied["permission_reference"],
        "predeclared_tolerances": tolerances,
        "tolerances_bound_to_collection_plan": tolerances_bound_to_plan,
        "comparison": comparisons,
        "all_operational_scope_declared": declared_scope,
        "all_recorded_timing_complete": timing_complete,
        "missing_reference_actor_stages": sum(r["reference_seconds"] is None for r in rows),
        "observed_omitted_actor_stages": omitted,
        "maximum_absolute_discrepancy_seconds": maximum,
        "recording_burden_seconds": burden if complete_burden else None,
        "recording_burden_seconds_lower_bound": burden,
        "observations": rows,
        "reference_independence_authenticated": False,
    }
    target = validate_run_parent(out) / f"pilot-check-{uuid4().hex}"

    def build(stage: Path) -> None:
        atomic_new_json(stage / "diagnostic.json", result)
        atomic_new_json(stage / "reference.json", supplied)
        text = (
            f"# Measurement pilot diagnostic\n\nOutcome: {status}\n\n"
            f"Timing comparison: {comparisons['timing']}\n\n"
            f"Coverage comparison: {comparisons['coverage']}\n\n"
            f"Burden comparison: {comparisons['burden']}\n\n"
            f"Missing reference actor/stages: {result['missing_reference_actor_stages']}\n\n"
            f"Observed omitted actor/stages: {omitted}\n\n"
            "Inspect diagnostic.json for each supplied reference, recorded lower bound, "
            "discrepancy and missing value. The comparison uses the supplied plan tolerances. "
            "The observer's identity, permission and independence remain declarations.\n"
        )
        (stage / "diagnostic.md").write_text(text, encoding="utf-8")

    atomic_bundle(target, build)
    return target
