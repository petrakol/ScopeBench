"""All-assignment human effort and outcome accounting, without winner claims."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from scopebench.handoffs.records import Assignment, SHA, Session, derive, parse_session


class Verification(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)
    assignment_id: str
    session_id: str | None = None
    case_hash: str = Field(pattern=SHA)
    artifact_hash: str = Field(pattern=SHA)
    verified_success: bool
    material_errors: int = Field(ge=0)
    assessor_id: str = ""
    independence_declared: bool = False
    evidence_kind: str
    session_evidence_kind: str | None = None
    rationale: str | None = None
    verification_status: str = "completed"

    @model_validator(mode="after")
    def declared_method(self) -> "Verification":
        if self.evidence_kind not in {"fixture", "automated_checks", "human_assessment"}:
            raise ValueError(
                "verification must declare fixture, automated checks or human assessment"
            )
        if self.evidence_kind == "human_assessment" and (
            not self.assessor_id.strip() or not self.rationale or not self.rationale.strip()
        ):
            raise ValueError("human assessment requires a named assessor and rationale")
        if self.verification_status not in {"completed", "error"}:
            raise ValueError("verification status must be completed or error")
        if self.verification_status == "error" and (self.verified_success or self.material_errors):
            raise ValueError("verification error cannot establish success or a material task error")
        return self


def analyze(
    assignments: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
) -> dict[str, Any]:
    """Include every assigned attempt, failed-work effort and missing observation.

    File consistency and independence declarations are not authenticated identity
    or evidence that a participant actually did the work. No statistical winner
    or quality equivalence is inferred by this descriptive report.
    """
    roster = [Assignment.model_validate(a) for a in assignments]
    if not roster:
        raise ValueError("an explicit nonempty assignment roster is required")
    indexed = {a.assignment_id: a for a in roster}
    if len(indexed) != len(roster):
        raise ValueError("duplicate assignment identifier")
    exposed: set[tuple[str, str]] = set()
    condition_hashes: dict[tuple[str, str], str] = {}
    case_hashes: dict[str, str] = {}
    exposed_sources: set[tuple[str, str]] = set()
    for assignment in roster:
        key = (assignment.participant_id, assignment.case_hash)
        if key in exposed:
            raise ValueError("a participant must not see the same underlying case twice")
        exposed.add(key)
        if assignment.source_hash is not None:
            source_key = (assignment.participant_id, assignment.source_hash)
            if source_key in exposed_sources:
                raise ValueError("a participant must not see the same underlying patch twice")
            exposed_sources.add(source_key)
        condition_key = (assignment.case_id, assignment.condition_id)
        if (
            condition_key in condition_hashes
            and condition_hashes[condition_key] != assignment.condition_hash
        ):
            raise ValueError("a case/condition identifier refers to different content")
        condition_hashes[condition_key] = assignment.condition_hash
        if (
            assignment.case_id in case_hashes
            and case_hashes[assignment.case_id] != assignment.case_hash
        ):
            raise ValueError("a case identifier refers to different content")
        case_hashes[assignment.case_id] = assignment.case_hash
    kinds = {a.evidence_kind for a in roster}
    if len(kinds) != 1:
        raise ValueError("fixture and observed assignments must be analyzed separately")
    if len({a.study_hash for a in roster}) != 1:
        raise ValueError("assignments must belong to the same frozen study")
    session_index: dict[str, Session] = {}
    session_ids: set[str] = set()
    for value in sessions:
        session = parse_session(value)
        plan = indexed.get(session.assignment_id)
        if plan is None:
            raise ValueError("session is absent from the assignment roster")
        if session.assignment_id in session_index or session.session_id in session_ids:
            raise ValueError("duplicate session or multiple sessions for one assignment")
        for field in ("case_id", "condition_id", "case_hash", "condition_hash", "evidence_kind"):
            if getattr(session, field) != getattr(plan, field):
                raise ValueError(f"session and assignment disagree on {field}")
        if (
            session.reviewer_id != plan.participant_id
            or session.study_hash != plan.study_hash
            or session.source_hash != plan.source_hash
        ):
            raise ValueError("session reviewer/study binding does not match assignment")
        session_index[session.assignment_id] = session
        session_ids.add(session.session_id)
    actor_spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for session in session_index.values():
        for interval in derive(session)["intervals"]:
            actor_spans[interval["actor_id"]].append((interval["start"], interval["end"]))
    for spans in actor_spans.values():
        spans.sort()
        if any(right[0] < left[1] for left, right in zip(spans, spans[1:])):
            raise ValueError("participant work overlaps across recorded assignments")
    verification_index: dict[str, dict[str, Verification]] = {}
    for value in verifications:
        raw = dict(value)
        if "artifact_sha256" in raw:
            raise ValueError("artifact_sha256 is unsupported; supply artifact_hash")
        if "verified_success" not in raw and "accepted" in raw:
            raw["verified_success"] = raw["accepted"]
        elif "accepted" in raw and raw["accepted"] != raw.get("verified_success"):
            raise ValueError("verification acceptance flags disagree")
        checked = Verification.model_validate(raw)
        recorded_checks = verification_index.setdefault(checked.assignment_id, {})
        if checked.evidence_kind in recorded_checks:
            raise ValueError("duplicate verification method for assignment")
        bound_session = session_index.get(checked.assignment_id)
        if bound_session is None:
            raise ValueError("verification has no recorded assigned session")
        check_kind = checked.session_evidence_kind or (
            "fixture" if checked.evidence_kind == "fixture" else None
        )
        if check_kind != bound_session.evidence_kind or (
            checked.evidence_kind == "fixture" and bound_session.evidence_kind != "fixture"
        ):
            raise ValueError("verification and session evidence kinds disagree")
        if bound_session.evidence_kind == "observed" and checked.session_id is None:
            raise ValueError("observed verification must bind the session identifier")
        facts = derive(bound_session)
        if (
            checked.case_hash != bound_session.case_hash
            or checked.artifact_hash != facts["submitted_artifact_hash"]
            or (checked.session_id is not None and checked.session_id != bound_session.session_id)
        ):
            raise ValueError("verification is bound to another case, session or artifact")
        operational_actors = {
            p.actor_id for p in bound_session.participants if p.role != "assessor"
        } | {i["actor_id"] for i in facts["intervals"] if i["activity"] != "measurement"}
        if checked.independence_declared and (
            not checked.assessor_id
            or checked.assessor_id == bound_session.reviewer_id
            or checked.assessor_id in operational_actors
        ):
            raise ValueError("independence declaration needs a separate named assessor")
        if checked.verified_success and checked.material_errors:
            raise ValueError("a material error cannot be a verified success")
        recorded_checks[checked.evidence_kind] = checked
    conditions: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for assignment in roster:
        condition = conditions.setdefault(
            assignment.condition_id,
            {
                "condition_id": assignment.condition_id,
                "assigned_attempts": 0,
                "recorded_sessions": 0,
                "missing_sessions": 0,
                "verified_completions": 0,
                "independence_declared_completions": 0,
                "automatic_check_passes": 0,
                "human_assessed_completions": 0,
                "verification_errors": 0,
                "material_error_cases": 0,
                "quality_assessed_cases": 0,
                "quality_unknown_cases": 0,
                "incorrect_acceptances": 0,
                "unverified_resolved": 0,
                "unresolved": 0,
                "abandoned": 0,
                "in_progress": 0,
                "incomplete_timing_sessions": 0,
                "corrected_intervals": 0,
                "observed_operational_seconds_lower_bound": 0.0,
                "measurement_seconds_lower_bound": 0.0,
                "failed_or_unverified_work_seconds_lower_bound": 0.0,
                "by_activity_seconds": {},
                "by_role_seconds": {},
                "clarification_questions": 0,
                "unanswered_questions": 0,
                "verification_sources": {},
                "recorded_machine_cost_by_currency": {},
                "machine_usage_records": 0,
                "machine_usage_completeness": "not_established",
                "waiting_seconds": None,
                "waiting_status": "not_recorded_separately",
            },
        )
        condition["assigned_attempts"] += 1
        recorded_session = session_index.get(assignment.assignment_id)
        if recorded_session is None:
            condition["missing_sessions"] += 1
            condition["quality_unknown_cases"] += 1
            rows.append(
                {
                    "assignment_id": assignment.assignment_id,
                    "condition_id": assignment.condition_id,
                    "status": "missing",
                    "active_seconds": None,
                    "timing_complete": False,
                    "quality_assessment_complete": False,
                    "material_error_detected": None,
                    "verification_errors": 0,
                }
            )
            continue
        facts = derive(recorded_session)
        condition["recorded_sessions"] += 1
        if facts["status"] in {"unresolved", "abandoned", "in_progress"}:
            condition[facts["status"]] += 1
        condition["incomplete_timing_sessions"] += int(not facts["timing_complete"])
        roles = {p.actor_id: p.role for p in recorded_session.participants}
        active_seconds = 0.0
        by_actor: dict[str, float] = defaultdict(float)
        for interval in facts["intervals"]:
            duration = interval["end"] - interval["start"]
            activity, role = interval["activity"], roles[interval["actor_id"]]
            condition["by_activity_seconds"][activity] = (
                condition["by_activity_seconds"].get(activity, 0) + duration
            )
            condition["by_role_seconds"][role] = (
                condition["by_role_seconds"].get(role, 0) + duration
            )
            by_actor[interval["actor_id"]] += duration
            condition["corrected_intervals"] += int(interval["corrected"])
            if activity == "measurement":
                condition["measurement_seconds_lower_bound"] += duration
            else:
                active_seconds += duration
        condition["observed_operational_seconds_lower_bound"] += active_seconds
        for usage in facts["machine_usage"]:
            condition["machine_usage_records"] += 1
            if usage["cost_amount"] is not None:
                currency = usage["currency"]
                amounts = condition["recorded_machine_cost_by_currency"]
                amounts[currency] = str(
                    Decimal(amounts.get(currency, "0")) + Decimal(usage["cost_amount"])
                )
        questions = [e for e in recorded_session.events if e.event_type == "question"]
        answers = {e.reference_id for e in recorded_session.events if e.event_type == "answer"}
        condition["clarification_questions"] += len(questions)
        condition["unanswered_questions"] += sum(q.event_id not in answers for q in questions)
        checks = verification_index.get(assignment.assignment_id, {})
        automatic = checks.get("automated_checks") or checks.get("fixture")
        human = checks.get("human_assessment")
        quality_complete = bool(
            automatic
            and automatic.verification_status == "completed"
            and (
                recorded_session.evidence_kind == "fixture"
                or (human and human.verification_status == "completed")
            )
        )
        has_material_error = any(
            checked.verification_status == "completed" and checked.material_errors > 0
            for checked in checks.values()
        )
        material_error_detected = (
            True if has_material_error else False if quality_complete else None
        )
        verification_errors = sum(
            checked.verification_status == "error" for checked in checks.values()
        )
        condition["material_error_cases"] += int(has_material_error)
        condition["quality_assessed_cases"] += int(quality_complete)
        condition["quality_unknown_cases"] += int(not quality_complete)
        automatic_ok = bool(automatic and automatic.verified_success)
        human_ok = bool(human and human.verified_success)
        independently_accepted = bool(human_ok and human and human.independence_declared)
        criterion_met = independently_accepted or (
            recorded_session.evidence_kind == "fixture"
            and bool(automatic and automatic.verified_success)
        )
        success = bool(
            criterion_met
            and automatic_ok
            and not has_material_error
            and facts["status"] == "resolved"
        )
        condition["verified_completions"] += int(success)
        condition["automatic_check_passes"] += int(bool(automatic and automatic.verified_success))
        condition["human_assessed_completions"] += int(
            human_ok and automatic_ok and facts["status"] == "resolved"
        )
        condition["independence_declared_completions"] += int(
            success and human is not None and human.independence_declared
        )
        for checked in checks.values():
            source = checked.evidence_kind
            condition["verification_sources"][source] = (
                condition["verification_sources"].get(source, 0) + 1
            )
        condition["verification_errors"] += verification_errors
        if facts["status"] == "resolved" and any(
            c.verification_status == "completed" and not c.verified_success for c in checks.values()
        ):
            condition["incorrect_acceptances"] += 1
        elif facts["status"] == "resolved" and not success:
            condition["unverified_resolved"] += 1
        if not success:
            condition["failed_or_unverified_work_seconds_lower_bound"] += active_seconds
        first = recorded_session.events[0].at if recorded_session.events else None
        submitted = [e.at for e in recorded_session.events if e.event_type == "submit"]
        last = (
            submitted[-1]
            if submitted
            else (recorded_session.events[-1].at if recorded_session.events else None)
        )
        rows.append(
            {
                "assignment_id": assignment.assignment_id,
                "condition_id": assignment.condition_id,
                "session_id": recorded_session.session_id,
                "status": facts["status"],
                "active_seconds": active_seconds,
                "timing_complete": facts["timing_complete"],
                "verified_success": success,
                "quality_assessment_complete": quality_complete,
                "material_error_detected": material_error_detected,
                "verification_errors": verification_errors,
                "by_actor_seconds": dict(by_actor),
                "elapsed_seconds": last - first if first is not None and last is not None else None,
                "waiting_seconds": None,
                "waiting_status": "not_recorded_separately",
            }
        )
    for condition in conditions.values():
        complete = not (condition["missing_sessions"] or condition["incomplete_timing_sessions"])
        condition["timing_complete"] = complete
        seconds = condition["observed_operational_seconds_lower_bound"]
        condition["total_active_human_minutes"] = seconds / 60 if complete else None
        condition["observed_active_human_minutes_lower_bound"] = seconds / 60
        condition["verified_completion_rate"] = (
            condition["verified_completions"] / condition["assigned_attempts"]
        )
        condition["minutes_per_verified_outcome"] = (
            seconds / 60 / condition["verified_completions"]
            if complete and condition["verified_completions"]
            else None
        )
        condition["efficiency_score_status"] = (
            "timing_incomplete"
            if not complete
            else "no_verified_outcomes"
            if not condition["verified_completions"]
            else "descriptive_only"
        )
    return {
        "schema_version": "scopebench.handoff.report.v2",
        "evidence_kind": next(iter(kinds)),
        "assigned_attempts": len(roster),
        "conditions": list(conditions.values()),
        "attempts": rows,
        "identity_and_independence_authenticated": False,
        "winner": None,
        "interpretation": (
            "Descriptive accounting only. Fixture sessions are not human measurements. "
            "Recorded identities and assessor independence are declarations, not authentication. "
            "Observed verified completions require passing automated checks and a supplied "
            "human acceptance assessment with declared independence from operational actors; "
            "automatic check passes and ordinary human assessments are reported separately. "
            "Material-error cases count each assignment once when any completed source reports "
            "a material error, including rejected or unresolved work. Complete quality coverage "
            "requires completed automated and human records for observed sessions, or a completed "
            "fixture check for fixtures; coverage does not imply acceptance or independence. "
            "Incomplete coverage stays unknown, even when one source has already found an error. "
            "No quality equivalence, population generalization or savings claim is inferred. "
            "Condition assignment, task/reviewer sampling and a frozen analysis plan are needed "
            "for an empirical comparison. Recorded machine costs are partial supplied metadata; "
            "completeness is not established and absent costs are unknown. Waiting is not "
            "inferred by subtracting summed human work from elapsed time."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ScopeBench handoff work report",
        "",
        f"Evidence: **{report['evidence_kind']}**",
        "",
        "All assigned attempts are included; incomplete timing is never imputed as zero.",
        "",
        "| Condition | Assigned | Human minutes | Observed lower bound | Unresolved / abandoned | Missing sessions |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in report["conditions"]:
        minutes = c["total_active_human_minutes"]
        shown = f"{minutes:.2f}" if minutes is not None else "Unknown"
        condition_id = c["condition_id"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {condition_id} | {c['assigned_attempts']} | {shown} | "
            f"{c['observed_active_human_minutes_lower_bound']:.2f} | "
            f"{c['unresolved']} / {c['abandoned']} | {c['missing_sessions']} |"
        )
    lines += [
        "",
        "| Condition | Verified | Material-error cases | Assessment complete / incomplete | Wrong acceptances | Verification errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in report["conditions"]:
        condition_id = c["condition_id"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {condition_id} | {c['verified_completions']} | {c['material_error_cases']} | "
            f"{c['quality_assessed_cases']} / {c['quality_unknown_cases']} | "
            f"{c['incorrect_acceptances']} | {c['verification_errors']} |"
        )
    lines += [
        "",
        report["interpretation"],
        "",
        "No winner is inferred by this descriptive report.",
        "",
    ]
    return "\n".join(lines)
