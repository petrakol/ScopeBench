"""Inspect recording fidelity against a supplied, permissioned timing reference."""

from __future__ import annotations

import math
from pathlib import Path
from html import escape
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
PILOT_TEXT_FIELDS = {
    "workflow",
    "operational_endpoint",
    "normal_verification_and_repair_rule",
    "timing_reference",
    "timing_reference_permission",
    "stop_and_repair_rule",
    "practitioner_realism_review",
    "participant_information_and_consent",
    "data_access_retention_and_withdrawal",
    "source_commit",
    "pilot_size_and_reason",
    "training_and_task_exposure",
}
METRIC_DEFINITIONS = {
    "timing": "Maximum absolute timing discrepancy in seconds across assignment/actor/stage cells; no averaging.",
    "coverage": "Count of whole assignment/actor/stage cells with positive reference work and no recorded interval across this report. Partial or uncertain intervals are reported separately.",
    "burden": "Sum of recording-burden seconds across all assignment/actor/stage cells in this report; not a per-person ceiling.",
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
        raise ValueError(
            f"{field} must be finite nonnegative {'count' if field == 'max_missing_actor_stages' else 'seconds'} or null"
        )
    return float(value)


def parse_tolerances(value: Any) -> dict[str, float | None]:
    if not isinstance(value, dict) or set(value) != TOLERANCES:
        raise ValueError("supply the three predeclared tolerances, leaving unknown values null")
    parsed = {key: _seconds(item, key) for key, item in value.items()}
    count = parsed["max_missing_actor_stages"]
    if count is not None and not count.is_integer():
        raise ValueError("max_missing_actor_stages must be a whole count or null")
    return parsed


def pilot_metadata(value: Any) -> dict:
    """Validate declared method fields without supplying or authenticating decisions."""
    if not isinstance(value, dict) or set(value) - PILOT_TEXT_FIELDS - {"predeclared_tolerances"}:
        raise ValueError("pilot metadata must be an object with supported method fields")
    for key in PILOT_TEXT_FIELDS & value.keys():
        if value[key] is not None and (not isinstance(value[key], str) or not value[key].strip()):
            raise ValueError(f"pilot {key} must be nonblank text or null (unknown)")
    if "predeclared_tolerances" in value:
        parse_tolerances(value["predeclared_tolerances"])
    return value


def pilot_missing_decisions(value: dict | None) -> list[str]:
    value = pilot_metadata(value or {})
    # The optional planning notes do not change the frozen v2 plan contract.
    required = PILOT_TEXT_FIELDS - {"pilot_size_and_reason", "training_and_task_exposure"}
    missing = [key for key in sorted(required) if value.get(key) is None]
    limits = value.get("predeclared_tolerances", {})
    missing.extend(
        f"predeclared_tolerances.{key}" for key in sorted(TOLERANCES) if limits.get(key) is None
    )
    return missing


def _comparison(
    value: float | None, tolerance: float | None, complete: bool, *, bound: bool
) -> str:
    if value is None or tolerance is None or not bound:
        return "unknown"
    # Monotone known lower bounds can establish failure before all cells exist.
    if value > tolerance:
        return "exceeded"
    return "met" if complete else "unknown"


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
    correction = supplied.get("correction") if isinstance(supplied, dict) else None
    if (
        isinstance(supplied, dict)
        and supplied.get("schema_version") == "scopebench.pilot.reference.v2"
    ):
        fields.add("correction")
        if (
            not isinstance(correction, dict)
            or set(correction)
            != {"source_reference_sha256", "reason", "comparison_previously_disclosed"}
            or not isinstance(correction.get("source_reference_sha256"), str)
            or len(correction["source_reference_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in correction["source_reference_sha256"])
            or not isinstance(correction.get("reason"), str)
            or not correction["reason"].strip()
            or correction.get("comparison_previously_disclosed") is not True
        ):
            raise ValueError(
                "a corrected reference needs the original fingerprint, reason and prior-disclosure declaration"
            )
    if (
        not isinstance(supplied, dict)
        or not fields <= set(supplied)
        or set(supplied) - fields - {"instructions"}
    ):
        raise ValueError("the timing reference has unknown or missing fields")
    if supplied["schema_version"] not in {
        "scopebench.pilot.reference.v1",
        "scopebench.pilot.reference.v2",
    }:
        raise ValueError("unsupported pilot timing-reference schema")
    manifest_hash = file_hash(report_dir / "manifest.json")
    if supplied["source_report_manifest_sha256"] != manifest_hash:
        raise ValueError("the timing reference must bind this exact report manifest")
    for field in ("observer_id", "timing_reference_description", "permission_reference"):
        if not isinstance(supplied[field], str) or not supplied[field].strip():
            raise ValueError(f"the timing reference needs actual {field}")
    if not IDENTIFIER.fullmatch(supplied["observer_id"]):
        raise ValueError("the timing reference needs a valid pseudonymous observer ID")
    tolerances = supplied["predeclared_tolerances"]
    parsed_tolerances = parse_tolerances(tolerances)
    missing_limit = parsed_tolerances["max_missing_actor_stages"]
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
        planned_values = parse_tolerances(planned_tolerances)
        if planned_values != parsed_tolerances:
            raise ValueError("reference tolerances differ from the sealed collection plan")

    assignments = read_json(report_dir / "inputs/assignments.json")
    indexed = {a["assignment_id"]: a for a in assignments}
    recorded: dict[tuple[str, str, str], float] = {}
    exact_recorded: set[tuple[str, str, str]] = set()
    expected = {
        (a["assignment_id"], requirement["actor_id"], requirement["activity"])
        for a in assignments
        for requirement in a["work_requirements"]
    }
    sessions = read_json(report_dir / "inputs/sessions.json")
    timing_complete = len(sessions) == len(assignments)
    for value in sessions:
        session = parse_session(value)
        facts = derive(session)
        timing_complete = timing_complete and facts["timing_complete"]
        # A complete person/stage retains its own evidence when another stage
        # is unknown. A recovered interval is only a lower bound for that stage.
        uncertain = {
            (row["actor_id"], row["activity"]) for row in facts["intervals"] if row["recovered"]
        } | {(row["actor_id"], row["activity"]) for row in facts["active"]}
        uncertain_actors = {event.actor_id for event in session.events if event.clock_discontinuity}
        if None not in uncertain_actors:
            exact_recorded.update(
                (value["assignment_id"], row["actor_id"], row["activity"])
                for row in facts["work_coverage"]
                if row["coverage"] in {"recorded", "not_applicable"}
                and (row["actor_id"], row["activity"]) not in uncertain
                and row["actor_id"] not in uncertain_actors
            )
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
                if reference_seconds is not None and key in exact_recorded
                else None,
                "signed_discrepancy_seconds": lower_bound - reference_seconds
                if reference_seconds is not None and key in exact_recorded
                else None,
                "proven_discrepancy_seconds_lower_bound": (
                    abs(lower_bound - reference_seconds)
                    if key in exact_recorded
                    else max(0.0, lower_bound - reference_seconds)
                )
                if reference_seconds is not None
                else None,
                "recorded_actor_stage_complete": key in exact_recorded,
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
    proven_maximum = max(
        (
            r["proven_discrepancy_seconds_lower_bound"]
            for r in rows
            if r["proven_discrepancy_seconds_lower_bound"] is not None
        ),
        default=None,
    )
    partial_cells = sum(
        r["has_recorded_interval"] and not r["recorded_actor_stage_complete"] for r in rows
    )
    missing_decisions = pilot_missing_decisions(pilot_plan)
    observer_conflicts = sorted(
        {
            a["assignment_id"]
            for a in assignments
            if supplied["observer_id"]
            in {
                p["actor_id"]
                for p in a["participants"]
                if p["role"] not in {"observer", "assessor", "measurement_operator"}
            }
        }
        | {r["assignment_id"] for r in rows if r["actor_id"] == supplied["observer_id"]}
    )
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
            proven_maximum,
            parsed_tolerances["max_absolute_timing_error_seconds"],
            complete_references
            and timing_complete
            and declared_scope
            and all(r["recorded_actor_stage_complete"] for r in rows),
            bound=tolerances_bound_to_plan,
        ),
        "coverage": _comparison(
            float(omitted),
            missing_limit,
            complete_references and declared_scope,
            bound=tolerances_bound_to_plan,
        ),
        "burden": _comparison(
            burden,
            parsed_tolerances["max_recording_burden_seconds"],
            complete_burden,
            bound=tolerances_bound_to_plan,
        ),
    }
    numerical_status = (
        "repair_required"
        if "exceeded" in comparisons.values()
        else "within_supplied_tolerances"
        if set(comparisons.values()) == {"met"}
        else "inconclusive"
    )
    status = (
        "repair_required"
        if numerical_status == "repair_required" or observer_conflicts
        else "inconclusive"
        if missing_decisions or correction is not None
        else numerical_status
    )
    by_activity = []
    for activity in sorted({r["activity"] for r in rows}):
        differences = [
            r["signed_discrepancy_seconds"]
            for r in rows
            if r["activity"] == activity and r["signed_discrepancy_seconds"] is not None
        ]
        by_activity.append(
            {
                "activity": activity,
                "known_pair_count": len(differences),
                "unknown_pair_count": sum(
                    r["activity"] == activity and r["signed_discrepancy_seconds"] is None
                    for r in rows
                ),
                "mean_signed_discrepancy_seconds": sum(differences) / len(differences)
                if differences
                else None,
                "minimum_signed_discrepancy_seconds": min(differences, default=None),
                "maximum_signed_discrepancy_seconds": max(differences, default=None),
            }
        )
    result = {
        "schema_version": "scopebench.pilot.diagnostic.v2",
        "status": status,
        "numerical_status": numerical_status,
        "method_missing_decisions": missing_decisions,
        "observer_operational_conflicts": observer_conflicts,
        "method_acceptance": "requires_human_review",
        "reference_correction": correction,
        "methodological_uncertainties": [
            "Reference corrected after the comparison was disclosed. Treat it as a sensitivity check and follow the prespecified repeat rule."
        ]
        if correction is not None
        else [],
        "source_report_manifest_sha256": manifest_hash,
        "reference_sha256": file_hash(reference),
        "observer_id": supplied["observer_id"],
        "timing_reference_description": supplied["timing_reference_description"],
        "permission_reference": supplied["permission_reference"],
        "predeclared_tolerances": tolerances,
        "tolerances_bound_to_collection_plan": tolerances_bound_to_plan,
        "comparison": comparisons,
        "metric_definitions": METRIC_DEFINITIONS,
        "covered_assignment_ids": sorted(indexed),
        "covered_assignment_count": len(assignments),
        "actor_stage_cell_count": len(rows),
        "known_timing_discrepancy_cell_count": sum(
            r["absolute_discrepancy_seconds"] is not None for r in rows
        ),
        "known_reference_cell_count": sum(r["reference_seconds"] is not None for r in rows),
        "known_burden_cell_count": sum(r["recording_burden_seconds"] is not None for r in rows),
        "all_operational_scope_declared": declared_scope,
        "all_recorded_timing_complete": timing_complete,
        "missing_reference_actor_stages": sum(r["reference_seconds"] is None for r in rows),
        "observed_omitted_actor_stages": omitted,
        "maximum_absolute_discrepancy_seconds": maximum,
        "maximum_proven_discrepancy_seconds_lower_bound": proven_maximum,
        "partial_or_uncertain_recorded_actor_stages": partial_cells,
        "timing_by_activity": by_activity,
        "recording_burden_seconds": burden if complete_burden else None,
        "recording_burden_seconds_lower_bound": burden,
        "observations": rows,
        "reference_independence_authenticated": False,
    }
    target = validate_run_parent(out) / f"pilot-check-{uuid4().hex}"

    def build(stage: Path) -> None:
        atomic_new_json(stage / "diagnostic.json", result)
        atomic_new_json(stage / "reference.json", supplied)
        (stage / "diagnostic.html").write_text(render_diagnostic(result), encoding="utf-8")
        text = (
            f"# Measurement pilot diagnostic\n\nOutcome: {status}\n\n"
            f"Covered assignments: {len(assignments)}; assignment/actor/stage cells: {len(rows)}.\n\n"
            + "\n\n".join(
                f"{name.title()}: {definition}" for name, definition in METRIC_DEFINITIONS.items()
            )
            + "\n\n"
            + f"Timing comparison: {comparisons['timing']}\n\n"
            f"Coverage comparison: {comparisons['coverage']}\n\n"
            f"Burden comparison: {comparisons['burden']}\n\n"
            f"Missing reference actor/stages: {result['missing_reference_actor_stages']}\n\n"
            f"Observed omitted actor/stages: {omitted}\n\n"
            "Inspect diagnostic.json for each supplied reference, recorded lower bound, "
            "discrepancy and missing value. The comparison uses the supplied plan tolerances. "
            "Known burden and omission lower bounds above a bound threshold require repair even when other cells are unknown. "
            "Absolute and signed discrepancies use complete person/stage pairs. An incomplete recorded lower bound can prove an excess when it already exceeds the complete reference. "
            f"Partial or uncertain recorded stages: {partial_cells}. "
            f"Numerical result: {numerical_status}. Outstanding method decisions: {', '.join(missing_decisions) or 'none supplied'}. "
            f"Observer conflicts with operational assignments: {', '.join(observer_conflicts) or 'none detected'}. "
            "A favorable numerical result does not approve the method or authorize collection. "
            "Adding an assignment adds its cells to the maximum, count and total; thresholds are not rescaled. "
            "The observer's identity, permission and independence remain declarations.\n"
        )
        (stage / "diagnostic.md").write_text(text, encoding="utf-8")

    atomic_bundle(target, build)
    return target


def render_diagnostic(result: dict) -> str:
    """Readable view of the existing diagnostic; no new measurement calculations."""
    labels = {
        "repair_required": "The recorder needs repair.",
        "inconclusive": "The measurement evidence is incomplete.",
        "within_supplied_tolerances": "Within the supplied measurement limits.",
    }
    next_step = {
        "repair_required": "Inspect exceeded limits and affected stages. Follow the agreed stop and repair rule before collecting a comparison.",
        "inconclusive": "Ask the observer or facilitator for the missing evidence. If it is unavailable, preserve the gap and report an inconclusive pilot.",
        "within_supplied_tolerances": "Review observation quality, participant feedback and the planned stop rule. A method reviewer decides whether measurement is adequate for the next stage.",
    }

    def esc(value):
        return escape(str(value))

    def seconds(value):
        return "Unknown" if value is None else f"{value:g} s"

    def metric(name, value, limit, known):
        status = {"met": "Within limit", "exceeded": "Over limit", "unknown": "Unknown"}[
            result["comparison"][name]
        ]
        label = {
            "timing": "Timing accuracy",
            "coverage": "Missing stages",
            "burden": "Recording effort",
        }[name]
        return f"<article><h2>{label}</h2><strong>{esc(value)}</strong><p>Limit {esc(limit)} · {esc(status)}</p><p>{known} of {result['actor_stage_cell_count']} stage references known</p><details><summary>How this is calculated</summary><p>{esc(METRIC_DEFINITIONS[name])}</p></details></article>"

    limits = result["predeclared_tolerances"]
    timing_shown = seconds(result["maximum_absolute_discrepancy_seconds"])
    if (
        result["partial_or_uncertain_recorded_actor_stages"]
        and result["maximum_proven_discrepancy_seconds_lower_bound"] is not None
    ):
        timing_shown = "At least " + seconds(
            result["maximum_proven_discrepancy_seconds_lower_bound"]
        )
    metrics = metric(
        "timing",
        timing_shown,
        seconds(limits["max_absolute_timing_error_seconds"]),
        result["known_timing_discrepancy_cell_count"],
    )
    metrics += metric(
        "coverage",
        str(result["observed_omitted_actor_stages"]) + " whole stages without an interval",
        limits["max_missing_actor_stages"]
        if limits["max_missing_actor_stages"] is not None
        else "Unknown",
        result["known_reference_cell_count"],
    )
    burden = seconds(result["recording_burden_seconds"])
    if result["recording_burden_seconds"] is None:
        burden = "At least " + seconds(result["recording_burden_seconds_lower_bound"])
    metrics += metric(
        "burden",
        burden,
        seconds(limits["max_recording_burden_seconds"]),
        result["known_burden_cell_count"],
    )
    rows = "".join(
        f'<article class="row"><h3>{esc(row["actor_id"])} · {esc(row["activity"])}</h3>'
        f'<p class="quiet">{esc(row["assignment_id"])}</p><dl>'
        f"<div><dt>Recorded work</dt><dd>{seconds(row['recorded_seconds_lower_bound']) + ('' if row['recorded_actor_stage_complete'] else ' lower bound') if row['has_recorded_interval'] else 'No interval'}</dd></div>"
        f"<div><dt>Observer</dt><dd>{seconds(row['reference_seconds'])}</dd></div>"
        f"<div><dt>Absolute gap</dt><dd>{seconds(row['absolute_discrepancy_seconds'])}</dd></div>"
        f"<div><dt>Signed gap (recorded − observed)</dt><dd>{seconds(row['signed_discrepancy_seconds'])}</dd></div>"
        f"<div><dt>Proven gap lower bound</dt><dd>{seconds(row['proven_discrepancy_seconds_lower_bound'])}</dd></div>"
        f"<div><dt>Recording burden</dt><dd>{seconds(row['recording_burden_seconds'])}</dd></div></dl>"
        f"<p>{esc(row['omitted_work_reason'] or '')}</p></article>"
        for row in result["observations"]
    )
    stage_rows = "".join(
        f"<tr><th scope='row'>{esc(row['activity'])}</th><td>{row['known_pair_count']}</td><td>{row['unknown_pair_count']}</td><td>{seconds(row['mean_signed_discrepancy_seconds'])}</td><td>{seconds(row['minimum_signed_discrepancy_seconds'])} to {seconds(row['maximum_signed_discrepancy_seconds'])}</td></tr>"
        for row in result["timing_by_activity"]
    )
    descriptive = (
        "<section><h2>Timing by work stage</h2><p>Signed differences are recorded time minus observed time. Negative values show undercounting. These summaries are descriptive and do not replace the maximum-error limit.</p><div style='overflow-x:auto'><table><thead><tr><th>Stage</th><th>Known pairs</th><th>Unknown pairs</th><th>Mean signed gap</th><th>Signed range</th></tr></thead><tbody>"
        + stage_rows
        + "</tbody></table></div></section>"
    )
    status = result["status"]
    headline = labels[status]
    guidance = next_step[status]
    if result["observer_operational_conflicts"]:
        headline = "Choose an independent observer."
        guidance = "This observer ID also belongs to an operational participant. Preserve this comparison and repeat with a separate observer according to the agreed method."
    numerical_label = labels[result["numerical_status"]]
    method = "".join(
        f"<li>{esc(field.replace('_', ' '))}</li>" for field in result["method_missing_decisions"]
    )
    conflicts = ", ".join(result["observer_operational_conflicts"])
    correction_notice = (
        (
            "<section class='notice'><h2>Reference corrected after comparison</h2>"
            + f"<p>{esc(result['reference_correction']['reason'])}</p>"
            + "<p>The earlier evidence remains intact. These observations were changed after seeing the comparison. A favorable numerical check remains inconclusive for progression.</p></section>"
        )
        if result["reference_correction"] is not None
        else ""
    )
    method_notice = (
        f"<section><h2>Method review</h2><p>Numerical result · {esc(numerical_label)}</p>"
        + (
            f"<p>Decisions still needed</p><ul>{method}</ul>"
            if method
            else "<p>The declared method fields are filled.</p>"
        )
        + (
            f"<p>Observer ID is also an operational participant in {esc(conflicts)}. Arrange a separate observer and preserve this result.</p>"
            if conflicts
            else "<p>No observer/operational ID overlap detected.</p>"
        )
        + "<p>Actual permission, independence and suitability still need human review before proceeding.</p></section>"
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Measurement diagnostic · ScopeBench</title><style>
    *{{box-sizing:border-box}}body{{background:#f6f7f3;color:#19352b;font:16px/1.55 system-ui,sans-serif;margin:0}}main{{max-width:1060px;margin:auto;padding:28px 20px 50px}}header{{font-weight:750;border-bottom:1px solid #d5dfd4;padding-bottom:20px}}h1{{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.15;letter-spacing:-.04em}}h2,h3{{line-height:1.2}}article,section{{background:#fff;border:1px solid #d5dfd4;border-radius:12px;padding:20px;margin-top:16px}}.grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}}.grid article{{margin:0}}strong{{font-size:1.5rem}}.quiet{{color:#526a5c;font-size:.92rem}}.notice{{background:#e8f3ea;padding:16px;border-radius:10px}}a{{color:#166747;text-underline-offset:3px}}a:focus-visible,summary:focus-visible{{outline:3px solid #075acc;outline-offset:3px}}dl{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}dt{{font-size:.9rem;color:#526a5c}}dd{{margin:0;font-weight:650}}p,dd,code,h3{{overflow-wrap:anywhere}}summary{{cursor:pointer;padding:12px 0;color:#166747;font-weight:650}}@media(max-width:700px){{.grid{{grid-template-columns:1fr}}dl{{grid-template-columns:1fr 1fr}}article,section{{padding:17px}}}}
    </style></head><body><main><header>ScopeBench · Measurement pilot diagnostic</header><h1>{headline}</h1><p class="notice">{guidance}</p><p>Assignments {result["covered_assignment_count"]} · Person/stage cells {result["actor_stage_cell_count"]}. Limits apply to this whole report.</p><div class="grid">{metrics}</div>{correction_notice}{method_notice}<section><h2>Follow the discrepancy</h2>{rows}<p class="quiet">Signed and absolute gaps use complete person/stage pairs. An incomplete lower bound can still prove an excess above the reference. Partial or uncertain stages · {result["partial_or_uncertain_recorded_actor_stages"]}. Total effort can remain unknown while a separate person's discrepancy is known.</p></section>{descriptive}<section><h2>Evidence and scope</h2><p>Observer {esc(result["observer_id"])} · {esc(result["timing_reference_description"])}</p><p>Permission reference · {esc(result["permission_reference"])}</p><p>Limits bound to the collection plan · {result["tolerances_bound_to_collection_plan"]}</p><p>Missing reference stages · {result["missing_reference_actor_stages"]}</p><details><summary>Snapshot fingerprints</summary><p>Report manifest <code>{esc(result["source_report_manifest_sha256"])}</code></p><p>Reference <code>{esc(result["reference_sha256"])}</code></p></details><p class="quiet">These measurements support a review of the recorder. They cannot establish a winning handoff. Identity, permission and reference independence remain supplied declarations.</p></section></main></body></html>"""
