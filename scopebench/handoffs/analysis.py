"""All-assignment human effort and outcome accounting, without winner claims."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any

from scopebench.handoffs.records import (
    Assignment,
    Session,
    derive,
    parse_session,
    validate_assignment_binding,
    operational_actor_ids,
)
from scopebench.handoffs.outcomes import Outcome, parse_outcome


def _primary(records: list[Outcome]) -> Outcome | None:
    """Select only a unique explicit successor; preserve disagreement as unknown."""
    if not records:
        return None
    indexed = {record.record_id: record for record in records}
    if len(indexed) != len(records):
        raise ValueError("duplicate outcome record identifier")
    consumed: set[str] = set()
    graph: dict[str, list[str]] = {}
    for record in records:
        references = ([record.supersedes] if record.supersedes else []) + record.adjudicates
        if record.adjudicates and len(record.adjudicates) < 2:
            raise ValueError("adjudication must reference at least two prior judgments")
        if any(reference not in indexed for reference in references):
            raise ValueError(
                "supersession/adjudication must bind the same assignment, submission and method"
            )
        graph[record.record_id] = references
        consumed.update(references)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(identifier: str) -> None:
        if identifier in visiting:
            raise ValueError("cyclic outcome supersession or adjudication")
        if identifier in visited:
            return
        visiting.add(identifier)
        for reference in graph[identifier]:
            visit(reference)
        visiting.remove(identifier)
        visited.add(identifier)

    for identifier in graph:
        visit(identifier)
    remaining = [record for record in records if record.record_id not in consumed]
    if len(remaining) > 1 and records[0].evidence_kind != "human_assessment":
        raise ValueError("duplicate verification method without explicit supersession")
    return remaining[0] if len(remaining) == 1 else None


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
                for interval in facts["intervals"]
            )
        ):
            raise ValueError(
                "assessment effort has both interval and supplied-seconds sources; choose one measurement basis"
            )
        verification_index.setdefault((checked.assignment_id, submission_id), {}).setdefault(
            checked.evidence_kind, []
        ).append(checked)
        outcome_records.append(checked)
    selected: dict[tuple[str, str], dict[str, Outcome]] = {}
    for key, methods in verification_index.items():
        selected[key] = {}
        for method, records in methods.items():
            primary = _primary(records)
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
            for key, methods in selected.items()
            if key[0] == assignment.assignment_id and key[1] != facts["submission_id"]
            for record in methods.values()
        )
        condition["prior_submission_material_error_cases"] += int(prior_error)
        for record in all_checks:
            if record.evidence_kind != "human_assessment":
                continue
            if record.assessment_seconds is not None:
                condition["assessment_seconds_lower_bound"] += record.assessment_seconds
                condition["measurement_seconds_lower_bound"] += record.assessment_seconds
            elif not any(
                interval["actor_id"] == record.assessor_id and interval["activity"] == "measurement"
                for interval in facts["intervals"]
            ):
                condition["assessment_time_unknown_records"] += 1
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
            submission_success = _verified(
                bound_checks, recorded_session.evidence_kind, submitted["status"]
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
                    "material_error_detected": any(
                        record.material_errors > 0 for record in bound_checks.values()
                    ),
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
        "schema_version": "scopebench.handoff.report.v3",
        "evidence_kind": next(iter(kinds)),
        "assigned_attempts": len(roster),
        "conditions": list(conditions.values()),
        "attempts": rows,
        "outcome_records": [record.model_dump() for record in outcome_records],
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
            "supersession/adjudication selects a primary judgment; unresolved ratings stay unknown. "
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
    lines += [
        "",
        "Study-only work is separate from operational effort. Missing assessment duration is unknown, not zero. Supplied assessment durations and timed intervals cannot both count the same assessor's work.",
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
