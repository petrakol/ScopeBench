"""All-assignment human effort and outcome accounting, without winner claims."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from datetime import datetime
from typing import Any

from scopebench.handoffs.records import (
    Assignment,
    Session,
    derive,
    parse_session,
    validate_assignment_binding,
    operational_actor_ids,
)
from scopebench.handoffs.assessment_attempts import (
    AssessmentAttempt,
    TimedAssessmentAttempt,
    parse_assessment_attempt,
)
from scopebench.handoffs.outcomes import (
    Outcome,
    active_outcomes,
    parse_outcome,
    primary_outcome,
    validate_outcome_references,
)


def _quality(
    methods: dict[str, list[Outcome]], checks: dict[str, Outcome], evidence_kind: str
) -> dict[str, Any]:
    """Use one tri-state quality contract for current and retained submissions."""
    automatic = checks.get("automated_checks") or checks.get("fixture")
    human = checks.get("human_assessment")
    complete = bool(
        automatic
        and automatic.verification_status == "completed"
        and (evidence_kind == "fixture" or (human and human.verification_status == "completed"))
    )
    active = [record for records in methods.values() for record in active_outcomes(records)]
    error = any(
        record.verification_status == "completed" and record.material_errors > 0
        for record in active
    )
    disputed = "human_assessment" in methods and "human_assessment" not in checks
    missing = []
    if automatic is None:
        missing.append("automated_checks" if evidence_kind != "fixture" else "fixture")
    if evidence_kind != "fixture" and human is None and not disputed:
        missing.append("human_assessment")
    return {
        "quality_assessment_complete": complete,
        "material_error_detected": True if error else False if complete else None,
        "verification_errors": sum(record.verification_status == "error" for record in active),
        "missing_quality_methods": missing,
        "assessment_disputed": disputed,
    }


def _verified(checks: dict[str, Outcome], evidence_kind: str, status: str) -> bool:
    automatic = checks.get("automated_checks") or checks.get("fixture")
    human = checks.get("human_assessment")
    acceptance = bool(human and human.verified_success and human.independence_declared) or (
        evidence_kind == "fixture" and bool(automatic and automatic.verified_success)
    )
    return bool(
        acceptance
        and automatic
        and automatic.verified_success
        and status == "resolved"
        and not any(record.material_errors for record in checks.values())
    )


def analyze(
    assignments: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
    *,
    assessment_attempts: list[dict[str, Any]] | None = None,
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
        validate_assignment_binding(plan, session)
        session_index[session.assignment_id] = session
        session_ids.add(session.session_id)
    actor_spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for session in session_index.values():
        facts = derive(session)
        for interval in facts["intervals"]:
            actor_spans[interval["actor_id"]].append((interval["start"], interval["end"]))
        for interval in facts["active"]:
            actor_spans[interval["actor_id"]].append((interval["start"], float("inf")))
    for spans in actor_spans.values():
        spans.sort()
        if any(right[0] < left[1] for left, right in zip(spans, spans[1:])):
            raise ValueError("participant work overlaps across recorded assignments")
    verification_index: dict[tuple[str, str], dict[str, list[Outcome]]] = {}
    outcome_records: list[Outcome] = []
    record_ids: set[str] = set()
    for value in verifications:
        if "artifact_sha256" in value:
            raise ValueError("artifact_sha256 is unsupported; supply artifact_hash")
        checked = parse_outcome(value, allow_fixture=kinds == {"fixture"})
        if checked.record_id in record_ids:
            raise ValueError("duplicate verification method or outcome record identifier")
        record_ids.add(checked.record_id)
        bound_session = session_index.get(checked.assignment_id)
        if bound_session is None:
            raise ValueError("verification has no recorded assigned session")
        if checked.session_evidence_kind != bound_session.evidence_kind or (
            checked.evidence_kind == "fixture" and bound_session.evidence_kind != "fixture"
        ):
            raise ValueError("verification and session evidence kinds disagree")
        facts = derive(bound_session)
        submission_id = checked.submission_id or (
            facts["submission_id"] if checked.evidence_kind == "fixture" else None
        )
        submission = next(
            (item for item in facts["submissions"] if item["submission_id"] == submission_id), None
        )
        if (
            submission_id is None
            or submission is None
            or checked.case_hash != bound_session.case_hash
            or checked.artifact_hash != submission["artifact_hash"]
            or (checked.session_id is not None and checked.session_id != bound_session.session_id)
            or (checked.case_id is not None and checked.case_id != bound_session.case_id)
            or (checked.study_hash is not None and checked.study_hash != bound_session.study_hash)
        ):
            raise ValueError(
                "verification is bound to another case, session or artifact/submission"
            )
        plan = indexed[checked.assignment_id]
        if (
            checked.evidence_kind == "automated_checks"
            and plan.expected_check_ids is not None
            and checked.expected_check_ids != plan.expected_check_ids
        ):
            raise ValueError("verification check inventory does not match the frozen assignment")
        if (
            checked.evidence_kind == "human_assessment"
            and plan.criterion_ids is not None
            and set(row.criterion_id for row in checked.criteria) != set(plan.criterion_ids)
        ):
            raise ValueError("assessment criteria do not match the frozen assignment")
        if (
            plan.grader_hash is not None
            and checked.evidence_kind == "automated_checks"
            and checked.grader_hash != plan.grader_hash
        ):
            raise ValueError("verification grader does not match the frozen assignment")
        operational_actors = operational_actor_ids(bound_session)
        if checked.independence_declared and (
            not checked.assessor_id
            or checked.assessor_id == bound_session.reviewer_id
            or checked.assessor_id in operational_actors
        ):
            raise ValueError("independence declaration needs a separate named assessor")
        if (
            checked.evidence_kind == "human_assessment"
            and checked.assessment_seconds is not None
            and any(
                interval["actor_id"] == checked.assessor_id
                and interval["activity"] == "measurement"
                for interval in facts["active"]
            )
        ):
            raise ValueError(
                "assessment effort has both active interval and supplied-seconds sources; pause and declare one measurement basis"
            )
        verification_index.setdefault((checked.assignment_id, submission_id), {}).setdefault(
            checked.evidence_kind, []
        ).append(checked)
        outcome_records.append(checked)
    validate_outcome_references(outcome_records)
    audit_segments = [parse_assessment_attempt(value) for value in assessment_attempts or []]
    segment_ids: set[str] = set()
    attempts: dict[str, list[AssessmentAttempt]] = defaultdict(list)
    judgment_index = {record.record_id: record for record in outcome_records}
    for segment in audit_segments:
        if segment.record_id in segment_ids or segment.record_id in record_ids:
            raise ValueError("duplicate assessment attempt receipt identifier")
        segment_ids.add(segment.record_id)
        bound_session = session_index.get(segment.assignment_id)
        if bound_session is None:
            raise ValueError("assessment attempt has no recorded assigned session")
        facts = derive(bound_session)
        submitted = next(
            (row for row in facts["submissions"] if row["submission_id"] == segment.submission_id),
            None,
        )
        if (
            submitted is None
            or segment.session_id != bound_session.session_id
            or segment.case_id != bound_session.case_id
            or segment.case_hash != bound_session.case_hash
            or segment.study_hash != bound_session.study_hash
            or segment.artifact_hash != submitted["artifact_hash"]
            or segment.session_evidence_kind != bound_session.evidence_kind
        ):
            raise ValueError("assessment attempt is bound to another case, session or submission")
        if segment.independence_declared and segment.assessor_id in operational_actor_ids(
            bound_session
        ):
            raise ValueError("independence declaration needs a separate named assessor")
        plan = indexed[segment.assignment_id]
        if plan.criterion_ids is not None and not {
            row.criterion_id for row in segment.criteria
        }.issubset(plan.criterion_ids):
            raise ValueError("assessment attempt criteria do not match the frozen assignment")
        attempts[segment.attempt_id].append(segment)
    # v2 enclosures retain the actual start and last-contact UTC bounds. Two
    # concurrent assessments by the same person cannot both be summed as work.
    assessment_spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for segment in audit_segments:
        if isinstance(segment, TimedAssessmentAttempt):
            assessment_spans[segment.assessor_id].append(
                (
                    datetime.fromisoformat(segment.recorded_at).timestamp(),
                    datetime.fromisoformat(segment.interval_ended_at).timestamp(),
                )
            )
    for actor, spans in assessment_spans.items():
        spans = sorted(spans + actor_spans.get(actor, []))
        if any(right[0] < left[1] for left, right in zip(spans, spans[1:])):
            raise ValueError(
                "assessment timing overlaps work by the same assessor; preserve receipts and review the schedule"
            )
    legacy_assessors = {
        segment.assessor_id
        for segment in audit_segments
        if not isinstance(segment, TimedAssessmentAttempt)
        and len(
            {row.attempt_id for row in audit_segments if row.assessor_id == segment.assessor_id}
        )
        > 1
    }
    context_fields = (
        "assignment_id",
        "session_id",
        "submission_id",
        "case_id",
        "case_hash",
        "study_hash",
        "artifact_hash",
        "assessor_id",
        "independence_declared",
        "session_evidence_kind",
    )
    linked_judgments: set[str] = set()
    for attempt_id, segments in attempts.items():
        segments.sort(key=lambda row: row.segment_index)
        if [row.segment_index for row in segments] != list(range(1, len(segments) + 1)):
            raise ValueError("assessment attempt segments must be unique and contiguous")
        for segment in segments:
            if any(
                getattr(segment, field) != getattr(segments[0], field) for field in context_fields
            ):
                raise ValueError("assessment attempt segments changed their declared context")
            if segment.status != "completed":
                continue
            judgment = judgment_index.get(segment.judgment_record_id or "")
            if (
                segment is not segments[-1]
                or judgment is None
                or judgment.evidence_kind != "human_assessment"
                or judgment.assessment_attempt_id != attempt_id
                or judgment.record_id in linked_judgments
                or any(
                    getattr(segment, field) != getattr(judgment, field) for field in context_fields
                )
                or [row.model_dump() for row in segment.criteria]
                != [row.model_dump() for row in judgment.criteria]
            ):
                raise ValueError("completed assessment attempt must bind its exact unique judgment")
            linked_judgments.add(judgment.record_id)
    if any(
        record.assessment_attempt_id is not None and record.record_id not in linked_judgments
        for record in outcome_records
    ):
        raise ValueError("attempt-bound judgment is missing its completed assessment receipt")
    selected: dict[tuple[str, str], dict[str, Outcome]] = {}
    for key, methods in verification_index.items():
        selected[key] = {}
        for method, records in methods.items():
            primary = primary_outcome(records)
            if primary is not None:
                selected[key][method] = primary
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
                "assessment_seconds_lower_bound": 0.0,
                "assessment_time_unknown_records": 0,
                "assessment_scheduling_unverified_records": 0,
                "assessment_reported_seconds_sum": 0.0,
                "assessment_attempts": 0,
                "incomplete_assessment_attempts": 0,
                "unresolved_assessment_sets": 0,
                "prior_submission_material_error_cases": 0,
                "retained_submissions": 0,
                "operational_by_role_seconds": {},
                "measurement_by_role_seconds": {},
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
                    "case_id": assignment.case_id,
                    "participant_id": assignment.participant_id,
                    "session_id": None,
                    "submission_id": None,
                    "submissions": [],
                    "source_hash": assignment.source_hash,
                    "terminal_reason": None,
                    "work_coverage": [],
                    "coverage_scope_declared": assignment.work_scope_declared,
                    "unplanned_work": [],
                    "outcome_record_ids": [],
                    "primary_outcome_ids": [],
                    "unresolved_assessment_sets": 0,
                    "prior_submission_material_error": None,
                    "by_actor_seconds": {},
                    "elapsed_seconds": None,
                    "waiting_seconds": None,
                    "waiting_status": "not_recorded_separately",
                    "verified_success": False,
                    "observed_operational_seconds_lower_bound": None,
                    "status": "missing",
                    "active_seconds": None,
                    "timing_complete": False,
                    "quality_assessment_complete": False,
                    "material_error_detected": None,
                    "verification_errors": 0,
                    "missing_quality_methods": ["fixture"]
                    if assignment.evidence_kind == "fixture"
                    else ["automated_checks", "human_assessment"],
                    "assessment_disputed": False,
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
            duration = interval["duration_seconds"]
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
                condition["measurement_by_role_seconds"][role] = (
                    condition["measurement_by_role_seconds"].get(role, 0) + duration
                )
            else:
                active_seconds += duration
                condition["operational_by_role_seconds"][role] = (
                    condition["operational_by_role_seconds"].get(role, 0) + duration
                )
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
        checks = selected.get((assignment.assignment_id, facts["submission_id"]), {})
        all_checks = [
            record for record in outcome_records if record.assignment_id == assignment.assignment_id
        ]
        unresolved_sets = sum(
            int("human_assessment" in methods and "human_assessment" not in selected.get(key, {}))
            for key, methods in verification_index.items()
            if key[0] == assignment.assignment_id
        )
        condition["unresolved_assessment_sets"] += unresolved_sets
        condition["retained_submissions"] += len(facts["submissions"])
        prior_error = any(
            record.verification_status == "completed" and record.material_errors > 0
            for key, methods in verification_index.items()
            if key[0] == assignment.assignment_id and key[1] != facts["submission_id"]
            for records in methods.values()
            for record in active_outcomes(records)
        )
        condition["prior_submission_material_error_cases"] += int(prior_error)
        for record in all_checks:
            if (
                record.evidence_kind != "human_assessment"
                or record.assessment_attempt_id is not None
            ):
                continue
            if record.assessment_seconds is not None:
                condition["assessment_seconds_lower_bound"] += record.assessment_seconds
                condition["measurement_seconds_lower_bound"] += record.assessment_seconds
                condition["assessment_reported_seconds_sum"] += record.assessment_seconds
            else:
                # Unbound legacy judgments cannot claim that any earlier work
                # by this actor measured this particular audit.
                condition["assessment_time_unknown_records"] += 1
        bound_segments = [
            segment
            for segment in audit_segments
            if segment.assignment_id == assignment.assignment_id
        ]
        condition["assessment_attempts"] += len({segment.attempt_id for segment in bound_segments})
        condition["incomplete_assessment_attempts"] += sum(
            segments[-1].status != "completed"
            for segments in attempts.values()
            if segments[0].assignment_id == assignment.assignment_id
        )
        for segment in bound_segments:
            seconds = segment.assessment_seconds_lower_bound or 0.0
            condition["assessment_seconds_lower_bound"] += seconds
            condition["measurement_seconds_lower_bound"] += seconds
            condition["assessment_reported_seconds_sum"] += seconds
            condition["assessment_time_unknown_records"] += int(segment.time_unknown)
            condition["assessment_scheduling_unverified_records"] += int(
                segment.assessor_id in legacy_assessors
            )
        quality = _quality(
            verification_index.get((assignment.assignment_id, facts["submission_id"]), {}),
            checks,
            recorded_session.evidence_kind,
        )
        automatic = checks.get("automated_checks") or checks.get("fixture")
        human = checks.get("human_assessment")
        quality_complete = quality["quality_assessment_complete"]
        has_material_error = quality["material_error_detected"] is True
        verification_errors = quality["verification_errors"]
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
        for checked in all_checks:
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
        submission_summaries = []
        successful_ordinals = set()
        for ordinal, submitted in enumerate(facts["submissions"], 1):
            bound_checks = selected.get((assignment.assignment_id, submitted["submission_id"]), {})
            submission_quality = _quality(
                verification_index.get((assignment.assignment_id, submitted["submission_id"]), {}),
                bound_checks,
                recorded_session.evidence_kind,
            )
            submission_success = (
                _verified(bound_checks, recorded_session.evidence_kind, submitted["status"])
                and submission_quality["material_error_detected"] is False
            )
            if submission_success:
                successful_ordinals.add(ordinal)
            submission_summaries.append(
                submitted
                | {
                    "verified_success": submission_success,
                    "operational_seconds_lower_bound": sum(
                        interval["duration_seconds"]
                        for interval in facts["intervals"]
                        if interval["activity"] != "measurement"
                        and interval["submission_ordinal"] == ordinal
                    ),
                    "primary_outcome_ids": [record.record_id for record in bound_checks.values()],
                    **submission_quality,
                }
            )
        condition["failed_or_unverified_work_seconds_lower_bound"] += sum(
            interval["duration_seconds"]
            for interval in facts["intervals"]
            if interval["activity"] != "measurement"
            and interval["submission_ordinal"] not in successful_ordinals
        )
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
                "case_id": assignment.case_id,
                "participant_id": assignment.participant_id,
                "source_hash": assignment.source_hash,
                "submission_id": facts["submission_id"],
                "submissions": submission_summaries,
                "terminal_reason": facts["terminal_reason"],
                "work_coverage": facts["work_coverage"],
                "coverage_scope_declared": facts["coverage_scope_declared"],
                "unplanned_work": facts["unplanned_work"],
                "outcome_record_ids": [record.record_id for record in all_checks],
                "primary_outcome_ids": [record.record_id for record in checks.values()],
                "unresolved_assessment_sets": unresolved_sets,
                "prior_submission_material_error": prior_error,
                "observed_operational_seconds_lower_bound": active_seconds,
                "status": facts["status"],
                "active_seconds": active_seconds,
                "timing_complete": facts["timing_complete"],
                "verified_success": success,
                **quality,
                "by_actor_seconds": dict(by_actor),
                "elapsed_seconds": last - first if first is not None and last is not None else None,
                "waiting_seconds": None,
                "waiting_status": "not_recorded_separately",
            }
        )
    for condition in conditions.values():
        for actor in legacy_assessors:
            by_attempt: dict[str, float] = defaultdict(float)
            for segment in audit_segments:
                if (
                    segment.assessor_id == actor
                    and indexed[segment.assignment_id].condition_id == condition["condition_id"]
                ):
                    by_attempt[segment.attempt_id] += segment.assessment_seconds_lower_bound or 0.0
            # Without interval bounds, distinct historical attempts may overlap.
            # Keep their receipts and declared sum, using only the longest
            # attempt as a guaranteed lower bound for this assessor.
            excess = sum(by_attempt.values()) - max(by_attempt.values(), default=0.0)
            condition["assessment_seconds_lower_bound"] -= excess
            condition["measurement_seconds_lower_bound"] -= excess
            actor_measurement = sum(
                interval["duration_seconds"]
                for session in session_index.values()
                if indexed[session.assignment_id].condition_id == condition["condition_id"]
                for interval in derive(session)["intervals"]
                if interval["activity"] == "measurement" and interval["actor_id"] == actor
            )
            # Historical audit work may also duplicate an unbound measurement
            # interval for this person. Preserve both sources, count only the
            # larger guaranteed bound when their scheduling cannot be checked.
            condition["measurement_seconds_lower_bound"] -= min(
                max(by_attempt.values(), default=0.0), actor_measurement
            )
        condition["assessment_scheduling_complete"] = (
            condition["assessment_scheduling_unverified_records"] == 0
        )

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
        "schema_version": "scopebench.handoff.report.v5",
        "evidence_kind": next(iter(kinds)),
        "assigned_attempts": len(roster),
        "conditions": list(conditions.values()),
        "attempts": rows,
        "outcome_records": [record.model_dump() for record in outcome_records],
        "assessment_attempt_records": [segment.model_dump() for segment in audit_segments],
        "identity_and_independence_authenticated": False,
        "winner": None,
        "interpretation": (
            "Descriptive accounting only. Fixture sessions are not human measurements. "
            "Recorded identities and assessor independence are declarations, not authentication. "
            "Observed verified completions require passing automated checks and a supplied "
            "human acceptance assessment with declared independence from operational actors; "
            "automatic check passes and ordinary human assessments are reported separately. "
            "Material-error cases refer to the current submitted candidate; prior-submission errors "
            "and all superseded/disputed ratings remain visible separately. Only a unique explicit "
            "same-assessor correction or explicit adjudication selects a primary judgment; unresolved "
            "ratings leave coverage incomplete while a reported material error remains visible. "
            "Study-only audit attempts retain segment timing, including incomplete work. New receipts reject overlapping scheduling enclosures. Historical receipts without interval bounds retain their declared sum separately, and repeated attempts by one assessor use the longest attempt as a conservative lower bound. Their scheduling remains unverified. "
            "Unbound judgments without a supplied duration retain unknown assessment time; "
            "closed actor intervals do not establish which audit they measured. "
            "Complete labor coverage requires a declared work scope and current per-stage declarations, "
            "which are not authentication. Complete quality coverage "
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
        "| Condition | Operational role | Recorded seconds (lower bound) |",
        "|---|---|---:|",
    ]
    for c in report["conditions"]:
        for role, seconds in sorted(c["operational_by_role_seconds"].items()):
            lines.append(f"| {_cell(c['condition_id'])} | {_cell(role)} | {seconds:.2f} |")
    lines += ["", "| Condition | Work stage | Recorded seconds (lower bound) |", "|---|---|---:|"]
    for c in report["conditions"]:
        for stage, seconds in sorted(c["by_activity_seconds"].items()):
            lines.append(f"| {_cell(c['condition_id'])} | {_cell(stage)} | {seconds:.2f} |")
    lines += [
        "",
        "| Condition | Study-only seconds lower bound | Assessment records with unknown time | Failed/unverified operational seconds | Prior-submission error cases | Unresolved rating sets |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in report["conditions"]:
        lines.append(
            f"| {_cell(c['condition_id'])} | {c['measurement_seconds_lower_bound']:.2f} | {c['assessment_time_unknown_records']} | {c['failed_or_unverified_work_seconds_lower_bound']:.2f} | {c['prior_submission_material_error_cases']} | {c['unresolved_assessment_sets']} |"
        )
    for c in report["conditions"]:
        if c["assessment_scheduling_unverified_records"]:
            lines.append(
                f"Scheduling remains unverified for {_cell(c['condition_id'])} · {c['assessment_scheduling_unverified_records']} audit records. Declared segment sum {c['assessment_reported_seconds_sum']:.2f} seconds. Retained conservative assessment lower bound {c['assessment_seconds_lower_bound']:.2f} seconds."
            )
    lines += [
        "",
        "Study-only work is separate from operational effort. Missing assessment duration is unknown. Historical receipts without interval bounds can have unverified scheduling. Their declared sums are retained, and only the longest historical attempt per assessor contributes to the conservative lower bound. Unrelated earlier intervals do not cover a later audit.",
        "",
        "## Assigned-attempt trail",
        "",
        "| Assignment | Case | Reviewer | Condition | Status | Timing covered | Quality covered | Current submission | Retained submissions |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    for row in report["attempts"]:
        lines.append(
            f"| {_cell(row['assignment_id'])} | {_cell(row['case_id'])} | {_cell(row['participant_id'])} | {_cell(row['condition_id'])} | {_cell(row['status'])} | {row['timing_complete']} | {row['quality_assessment_complete']} | {_cell(row['submission_id'] or 'None')} | {len(row['submissions'])} |"
        )
    lines += [
        "",
        "## Retained submission quality",
        "",
        "| Assignment | Submission | Material error | Quality covered | Missing methods | Disputed human judgments | Checker errors |",
        "|---|---|---|---|---|---|---:|",
    ]
    for row in report["attempts"]:
        for submitted in row["submissions"]:
            detected = submitted["material_error_detected"]
            lines.append(
                f"| {_cell(row['assignment_id'])} | {_cell(submitted['submission_id'])} | "
                f"{'Unknown' if detected is None else detected} | {submitted['quality_assessment_complete']} | "
                f"{_cell(', '.join(submitted['missing_quality_methods']) or 'None')} | "
                f"{submitted['assessment_disputed']} | {submitted['verification_errors']} |"
            )
    lines += [
        "",
        "## Study-only assessment attempts",
        "",
        "Incomplete findings are retained without a verdict. Each receipt records one segment; resume gaps remain unknown.",
        "",
        "| Attempt | Segment | Submission | Assessor | Status | Seconds lower bound | Time unknown | Judgment |",
        "|---|---:|---|---|---|---:|---|---|",
    ]
    for segment in report["assessment_attempt_records"]:
        seconds = segment["assessment_seconds_lower_bound"]
        shown = "Unknown" if seconds is None else f"{seconds:.2f}"
        lines.append(
            f"| {_cell(segment['attempt_id'])} | {segment['segment_index']} | "
            f"{_cell(segment['submission_id'])} | {_cell(segment['assessor_id'])} | "
            f"{_cell(segment['status'])} | {shown} | {segment['time_unknown']} | "
            f"{_cell(segment['judgment_record_id'] or 'None')} |"
        )
    lines += [
        "",
        "## Retained outcome records",
        "",
        "Original, disputed and superseded ratings remain visible. A superseded or disputed rating is not silently selected as the current judgment.",
        "",
        "| Record | Assignment | Submission | Method | Assessor | Accepted | Material errors | Status | Supersedes / adjudicates |",
        "|---|---|---|---|---|---|---:|---|---|",
    ]
    for record in report["outcome_records"]:
        references = ([record["supersedes"]] if record["supersedes"] else []) + record[
            "adjudicates"
        ]
        lines.append(
            f"| {_cell(record['record_id'])} | {_cell(record['assignment_id'])} | {_cell(record['submission_id'] or 'Fixture')} | {_cell(record['evidence_kind'])} | {_cell(record['assessor_id'] or 'Automatic/fixture')} | {record['accepted']} | {record['material_errors']} | {_cell(record['verification_status'])} | {_cell(', '.join(references) or 'None')} |"
        )
    lines += [
        "",
        report["interpretation"],
        "",
        "No winner is inferred by this descriptive report.",
        "",
    ]
    return "\n".join(lines)


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").replace("\r", " ")
