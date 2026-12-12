"""Measurement validity, failure accounting and provenance regressions."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from scopebench.handoffs.analysis import analyze, render_markdown
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.records import parse_session


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


ARTIFACT = sha("submitted")


def assignment(case="one", participant="p1", condition="ordinary", evidence="observed"):
    return {
        "schema_version": "scopebench.handoff.assignment.v2",
        "assignment_id": f"{case}-{participant}-{condition}",
        "case_id": case,
        "condition_id": condition,
        "participant_id": participant,
        "case_hash": sha(case),
        "condition_hash": sha(case + condition),
        "evidence_kind": evidence,
        "study_hash": sha("frozen-study"),
        "source_hash": sha(case + "-source"),
        "grader_hash": sha("grader"),
        "expected_check_ids": ["required"],
        "criterion_ids": ["required"],
        "participants": [{"actor_id": participant, "role": "reviewer"}],
        "work_scope_declared": True,
        "work_requirements": [{"actor_id": participant, "activity": "review"}],
    }


def create(tmp_path, plan, extras=None):
    # Positive fixtures declare each actual operational actor before recording.
    for participant in extras or []:
        if participant["role"] not in {"assessor", "observer", "measurement_operator"} and not any(
            requirement["actor_id"] == participant["actor_id"]
            for requirement in plan["work_requirements"]
        ):
            plan["work_requirements"].append(
                {
                    "actor_id": participant["actor_id"],
                    "activity": "preparation" if participant["role"] == "preparer" else "response",
                }
            )
    planned = [{"actor_id": plan["participant_id"], "role": "reviewer"}, *(extras or [])]
    plan["participants"] = planned
    return Recorder.create(
        tmp_path / f"{plan['assignment_id']}.json",
        plan,
        planned,
        evidence_kind=plan["evidence_kind"],
    )


def finished(tmp_path, plan, status="resolved", start=100):
    recorder = create(tmp_path, plan)
    actor = plan["participant_id"]
    recorder.start(actor, "review", at=start)
    recorder.pause(actor, at=start + 60)
    recorder.declare_coverage(
        actor, "review", "recorded", "All review work recorded", at=start + 60.5
    )
    recorder.submit(status, ARTIFACT, at=start + 61)
    return recorder


def checks(plan, session, accepted=True, independent=True):
    base = {
        "assignment_id": plan["assignment_id"],
        "session_id": session["session_id"],
        "submission_id": session["submission_id"],
        "case_id": plan["case_id"],
        "study_hash": plan["study_hash"],
        "case_hash": plan["case_hash"],
        "artifact_hash": ARTIFACT,
        "verified_success": accepted,
        "accepted": accepted,
        "material_errors": 0 if accepted else 1,
        "session_evidence_kind": plan["evidence_kind"],
    }
    return [
        base
        | {
            "schema_version": "scopebench.handoff.verification.v2",
            "record_id": "auto-" + session["submission_id"],
            "evidence_kind": "automated_checks",
            "expected_check_count": 1,
            "expected_check_ids": ["required"],
            "checks": [{"check_id": "required", "passed": accepted}],
            "grader_hash": sha("grader"),
            "verifier_hash": sha("verifier"),
            "worker_hash": sha("worker"),
            "provenance": {
                "python": "fixture",
                "implementation": "fixture",
                "scopebench": "fixture",
                "execution_mode": "authored_test_fixture",
            },
        },
        base
        | {
            "evidence_kind": "human_assessment",
            "schema_version": "scopebench.handoff.assessment.v2",
            "record_id": "human-" + session["submission_id"],
            "assessor_id": "separate-assessor",
            "independence_declared": independent,
            "rationale": "Acceptance criteria checked.",
            "criteria": [
                {
                    "criterion_id": "required",
                    "satisfied": accepted,
                    "rationale": "Fixture criterion checked",
                }
            ],
        },
    ]


def condition(report):
    return report["conditions"][0]


def test_recorder_rejects_duplicate_keys_without_rewriting_history(tmp_path):
    plan = assignment()
    recorder = create(tmp_path, plan)
    ambiguous = recorder.path.read_text().replace(
        '"assignment_id":', '"assignment_id": "different-assignment", "assignment_id":', 1
    )
    recorder.path.write_text(ambiguous)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        Recorder(recorder.path)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        recorder.start(plan["participant_id"], "review", at=100)
    assert recorder.path.read_text() == ambiguous


def test_recorder_rejects_nonobject_session_without_mutation(tmp_path):
    recorder = create(tmp_path, assignment())
    recorder.path.write_text("null")
    with pytest.raises(ValueError, match="session input must be a JSON object"):
        recorder.start("p1", "review", at=100)
    assert recorder.path.read_text() == "null"


def test_counts_all_roles_concurrent_work_preparation_and_overhead_separately(tmp_path):
    plan = assignment()
    plan["work_requirements"].append({"actor_id": "p1", "activity": "preparation"})
    rec = create(
        tmp_path,
        plan,
        [
            {"actor_id": "respondent", "role": "maintainer"},
            {"actor_id": "observer", "role": "observer"},
        ],
    )
    rec.start("p1", "preparation", at=100)
    rec.pause("p1", at=120)
    rec.start("p1", "review", at=120)
    question = rec.question("p1", "What is the expected behavior?", at=125)["interactions"][-1]
    rec.start("respondent", "response", at=130)
    rec.answer("respondent", question["event_id"], "As documented in the task.", at=140)
    rec.pause("respondent", at=160)
    rec.pause("p1", at=180)
    rec.start("observer", "measurement", at=180)
    rec.pause("observer", at=190)
    rec.declare_coverage("p1", "preparation", "recorded", "Preparation captured", at=190.1)
    rec.declare_coverage("p1", "review", "recorded", "Review captured", at=190.2)
    rec.declare_coverage("respondent", "response", "recorded", "Response captured", at=190.3)
    session = rec.submit("resolved", ARTIFACT, at=191)
    report = analyze([plan], [session], checks(plan, session))
    row = condition(report)
    assert row["observed_operational_seconds_lower_bound"] == 110
    assert row["measurement_seconds_lower_bound"] == 10
    assert row["by_role_seconds"]["maintainer"] == 30
    assert row["unanswered_questions"] == 0
    assert row["verified_completions"] == 1
    assert row["total_active_human_minutes"] == pytest.approx(110 / 60)
    assert report["attempts"][0]["elapsed_seconds"] == 91
    assert report["attempts"][0]["waiting_seconds"] is None
    assert report["winner"] is None


def test_failure_effort_stays_in_numerator_and_zero_outcomes_have_no_score(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan, status="abandoned").snapshot()
    row = condition(analyze([plan], [session], []))
    assert row["abandoned"] == 1
    assert row["failed_or_unverified_work_seconds_lower_bound"] == 60
    assert row["total_active_human_minutes"] == 1
    assert row["minutes_per_verified_outcome"] is None
    assert row["efficiency_score_status"] == "no_verified_outcomes"
    assert row["quality_assessed_cases"] == 0
    assert row["quality_unknown_cases"] == 1


def test_missing_assigned_attempt_is_not_zero_time(tmp_path):
    one, two = assignment(), assignment("two", "p2")
    session = finished(tmp_path, one).snapshot()
    report = analyze([one, two], [session], checks(one, session))
    row = condition(report)
    assert row["assigned_attempts"] == 2
    assert row["missing_sessions"] == 1
    assert row["verified_completion_rate"] == 0.5
    assert row["total_active_human_minutes"] is None
    assert row["observed_active_human_minutes_lower_bound"] == 1
    assert report["attempts"][1]["active_seconds"] is None
    assert "Unknown" in render_markdown(report)


def test_crash_recovery_does_not_count_downtime_or_claim_complete_timing(tmp_path):
    plan = assignment()
    rec = create(tmp_path, plan)
    rec.start("p1", "review", at=100)
    rec.heartbeat("p1", at=110)
    rec = Recorder(rec.path)
    rec.recover(at=900)
    rec.start("p1", "repair", at=910)
    rec.pause("p1", at=920)
    session = rec.submit("unresolved", ARTIFACT, at=921)
    assert [i["end"] - i["start"] for i in session["intervals"]] == [10, 10]
    row = condition(analyze([plan], [session], []))
    assert row["total_active_human_minutes"] is None
    assert row["observed_operational_seconds_lower_bound"] == 20
    assert row["incomplete_timing_sessions"] == 1


def test_submission_without_start_is_incomplete_not_zero_minute_success(tmp_path):
    plan = assignment()
    session = create(tmp_path, plan).submit("resolved", ARTIFACT, at=100)
    assert not session["timing_complete"]
    row = condition(analyze([plan], [session], checks(plan, session)))
    assert row["total_active_human_minutes"] is None
    assert row["minutes_per_verified_outcome"] is None


def test_measurement_only_work_cannot_establish_complete_operational_timing(tmp_path):
    plan = assignment()
    rec = create(tmp_path, plan)
    rec.start("p1", "measurement", at=100)
    with pytest.raises(ValueError, match="operational work"):
        rec.question("p1", "Please provide missing task information", at=110)
    rec.pause("p1", at=120)
    session = rec.submit("resolved", ARTIFACT, at=121)
    assert not session["timing_complete"]
    row = condition(analyze([plan], [session], checks(plan, session)))
    assert row["total_active_human_minutes"] is None
    assert row["measurement_seconds_lower_bound"] == 20


def test_same_actor_overlap_rejected_and_invalid_event_does_not_persist(tmp_path):
    rec = create(tmp_path, assignment())
    rec.start("p1", "review", at=100)
    before = rec.path.read_bytes()
    with pytest.raises(ValueError, match="inactive actor"):
        rec.start("p1", "repair", at=110)
    assert rec.path.read_bytes() == before


def test_corrections_are_retained_and_cannot_create_overlap(tmp_path):
    rec = create(tmp_path, assignment())
    first = rec.start("p1", "review", at=100)["active"][0]["interval_id"]
    rec.pause("p1", at=120)
    rec.start("p1", "repair", at=130)
    rec.pause("p1", at=150)
    rec.correct_interval(first, 101, 125, "Corrected accidental early start", at=160, actor_id="p1")
    assert len(rec.snapshot()["events"]) == 5
    assert rec.snapshot()["intervals"][0]["corrected"]
    before = rec.path.read_bytes()
    with pytest.raises(ValueError, match="overlapping"):
        rec.correct_interval(first, 101, 140, "Incorrect overlap", at=170, actor_id="p1")
    assert rec.path.read_bytes() == before


def test_same_actor_work_across_sessions_cannot_overlap(tmp_path):
    one, two = assignment(), assignment("two")
    sessions = [finished(tmp_path, one).snapshot(), finished(tmp_path, two).snapshot()]
    with pytest.raises(ValueError, match="overlaps across"):
        analyze([one, two], sessions, [])


def test_multiple_cases_same_condition_and_actor_nonoverlap_are_valid(tmp_path):
    one, two = assignment(), assignment("two")
    sessions = [
        finished(tmp_path, one).snapshot(),
        finished(tmp_path, two, start=200).snapshot(),
    ]
    row = condition(analyze([one, two], sessions, []))
    assert row["assigned_attempts"] == 2
    assert row["total_active_human_minutes"] == 2


@pytest.mark.parametrize("only", ["automated_checks", "human_assessment"])
def test_automatic_only_or_human_only_never_establishes_observed_completion(tmp_path, only):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = [c for c in checks(plan, session) if c["evidence_kind"] == only]
    row = condition(analyze([plan], [session], supplied))
    assert row["verified_completions"] == 0
    assert row["unverified_resolved"] == 1
    assert row["minutes_per_verified_outcome"] is None


def test_nonindependent_human_assessment_is_not_verified_completion(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session, independent=False)
    supplied[1]["assessor_id"] = "p1"
    row = condition(analyze([plan], [session], supplied))
    assert row["automatic_check_passes"] == 1
    assert row["human_assessed_completions"] == 1
    assert row["independence_declared_completions"] == 0
    assert row["verified_completions"] == 0


def test_reviewer_cannot_claim_independence_by_declaring_assessor_role(tmp_path):
    plan = assignment()
    plan["participants"] = [{"actor_id": "p1", "role": "assessor"}]
    rec = Recorder.create(
        tmp_path / "self-role.json", plan, [{"actor_id": "p1", "role": "assessor"}]
    )
    rec.start("p1", "measurement", at=100)
    rec.pause("p1", at=120)
    session = rec.submit("resolved", ARTIFACT, at=121)
    supplied = checks(plan, session)
    supplied[1]["assessor_id"] = "p1"
    with pytest.raises(ValueError, match="separate named assessor"):
        analyze([plan], [session], supplied)


def test_verification_error_does_not_prove_incorrect_acceptance(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session)
    supplied[0].update(
        accepted=False,
        verified_success=False,
        material_errors=0,
        verification_status="error",
        quality_determined=False,
        checks=[],
        error="Fixture timeout",
        error_kind="timeout",
    )
    row = condition(analyze([plan], [session], supplied))
    assert row["verification_errors"] == 1
    assert row["incorrect_acceptances"] == 0
    assert row["unverified_resolved"] == 1
    assert row["verified_completions"] == 0
    assert row["material_error_cases"] == 0
    assert row["quality_unknown_cases"] == 1


def test_completed_negative_check_does_establish_wrong_acceptance(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session)
    supplied[0].update(
        accepted=False,
        verified_success=False,
        material_errors=1,
        checks=[{"check_id": "required", "passed": False}],
    )
    row = condition(analyze([plan], [session], supplied))
    assert row["incorrect_acceptances"] == 1
    assert row["verified_completions"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_hash", sha("other")),
        ("artifact_hash", sha("other")),
        ("session_id", "other"),
    ],
)
def test_verification_binding_rejects_stale_or_wrong_artifacts(tmp_path, field, value):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session)
    supplied[0][field] = value
    with pytest.raises(ValueError, match="another case, session or artifact"):
        analyze([plan], [session], supplied)


def test_fixture_verification_cannot_be_used_for_observed_session(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session)[:1]
    supplied[0]["evidence_kind"] = "fixture"
    supplied[0]["schema_version"] = "scopebench.handoff.fixture_outcome.v1"
    with pytest.raises(ValueError, match="fixture mode|evidence kinds"):
        analyze([plan], [session], supplied)


def test_mixed_fixture_and_observed_roster_rejected():
    with pytest.raises(ValueError, match="analyzed separately"):
        analyze([assignment(), assignment("two", "p2", evidence="fixture")], [], [])


def test_duplicate_exposure_and_renamed_patch_exposure_rejected():
    one, two = assignment(), assignment(condition="evidence")
    with pytest.raises(ValueError, match="same underlying case"):
        analyze([one, two], [], [])
    two = assignment("renamed-case")
    one["source_hash"] = two["source_hash"] = sha("same initial code")
    with pytest.raises(ValueError, match="same underlying patch"):
        analyze([one, two], [], [])


def test_derived_fields_cannot_be_tampered_with(tmp_path):
    rec = finished(tmp_path, assignment())
    session = rec.snapshot()
    session["intervals"][0]["end"] += 50
    with pytest.raises(ValueError, match="derived session field"):
        parse_session(session)


def test_duplicate_sessions_and_duplicate_verification_methods_rejected(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    with pytest.raises(ValueError, match="duplicate session"):
        analyze([plan], [session, session], [])
    supplied = checks(plan, session)
    with pytest.raises(ValueError, match="duplicate verification method"):
        analyze([plan], [session], [supplied[0], supplied[0]])


def test_artifact_history_and_exact_supplied_machine_costs_are_separate(tmp_path):
    plan = assignment()
    rec = create(tmp_path, plan)
    rec.start("p1", "repair", at=100)
    rec.artifact("p1", sha("intermediate"), "Repair checkpoint", at=110)
    rec.usage(
        {"call_id": "call1", "tool": "model", "cost_amount": "0.10", "currency": "USD"}, at=120
    )
    rec.usage(
        {"call_id": "call2", "tool": "tests", "cost_amount": "0.20", "currency": "USD"}, at=130
    )
    rec.pause("p1", at=160)
    session = rec.submit("resolved", ARTIFACT, at=161)
    assert session["artifact_versions"][0]["artifact_hash"] == sha("intermediate")
    row = condition(analyze([plan], [session], checks(plan, session)))
    assert row["recorded_machine_cost_by_currency"] == {"USD": "0.30"}
    assert row["machine_usage_completeness"] == "not_established"
    assert row["machine_usage_records"] == 2


def test_analysis_is_deterministic_for_saved_records(tmp_path):
    plan = assignment()
    rec = finished(tmp_path, plan)
    raw = json.loads(rec.path.read_text())
    supplied = checks(plan, rec.snapshot())
    first = analyze([plan], [raw], supplied)
    second = analyze(copy.deepcopy([plan]), copy.deepcopy([raw]), copy.deepcopy(supplied))
    assert first == second
    assert render_markdown(first) == render_markdown(second)


@pytest.mark.parametrize(
    "extra,message",
    [
        ({"accepted": False}, "disagree"),
        ({"artifact_sha256": sha("another artifact")}, "unsupported"),
        ({"artifact_sha256": ARTIFACT}, "unsupported"),
    ],
)
def test_noncanonical_or_conflicting_verification_fields_rejected(tmp_path, extra, message):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session)
    supplied[0].update(extra)
    with pytest.raises(ValueError, match=message):
        analyze([plan], [session], supplied)


def test_unresolved_material_error_counts_once_across_assessment_sources(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan, status="unresolved").snapshot()
    supplied = checks(plan, session, accepted=False)
    supplied[0]["material_errors"] = 1
    supplied[1]["material_errors"] = 3
    report = analyze([plan], [session], supplied)
    row = condition(report)
    assert report["schema_version"] == "scopebench.handoff.report.v5"
    assert row["material_error_cases"] == 1
    assert row["quality_assessed_cases"] == 1
    assert row["quality_unknown_cases"] == 0
    assert row["incorrect_acceptances"] == 0
    assert row["verified_completions"] == 0
    assert row["failed_or_unverified_work_seconds_lower_bound"] == 60
    assert report["attempts"][0]["material_error_detected"] is True
    assert report["attempts"][0]["quality_assessment_complete"] is True
    markdown = render_markdown(report)
    assert "Material-error cases" in markdown
    assert "Assessment complete / incomplete" in markdown


def test_partial_error_evidence_is_visible_without_claiming_complete_assessment(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan, status="abandoned").snapshot()
    supplied = checks(plan, session, accepted=False)[:1]
    report = analyze([plan], [session], supplied)
    row = condition(report)
    assert row["material_error_cases"] == 1
    assert row["quality_assessed_cases"] == 0
    assert row["quality_unknown_cases"] == 1
    assert row["verification_errors"] == 0
    assert report["attempts"][0]["material_error_detected"] is True
    assert report["attempts"][0]["quality_assessment_complete"] is False


def test_missing_partial_and_error_only_quality_records_remain_unknown(tmp_path):
    error, partial, complete, missing = [
        assignment(case, f"p{index}")
        for index, case in enumerate(("error", "partial", "complete", "missing"))
    ]
    sessions = [finished(tmp_path, plan).snapshot() for plan in (error, partial, complete)]
    failed_check = checks(error, sessions[0])[:1]
    failed_check[0].update(
        accepted=False,
        verified_success=False,
        material_errors=0,
        verification_status="error",
        quality_determined=False,
        checks=[],
        error="Fixture timeout",
        error_kind="timeout",
    )
    supplied = failed_check + checks(partial, sessions[1])[:1] + checks(complete, sessions[2])
    report = analyze([error, partial, complete, missing], sessions, supplied)
    row = condition(report)
    assert row["quality_assessed_cases"] == 1
    assert row["quality_unknown_cases"] == 3
    assert row["quality_assessed_cases"] + row["quality_unknown_cases"] == 4
    assert row["material_error_cases"] == 0
    assert row["verification_errors"] == 1
    assert row["verified_completions"] == 1
    assert [attempt["material_error_detected"] for attempt in report["attempts"]] == [
        None,
        None,
        False,
        None,
    ]
    assert [attempt["verification_errors"] for attempt in report["attempts"]] == [1, 0, 0, 0]


def test_material_error_count_must_be_explicit_in_completed_records(tmp_path):
    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session)
    del supplied[0]["material_errors"]
    with pytest.raises(ValueError, match="material_errors"):
        analyze([plan], [session], supplied)


def test_fixture_acceptance_cannot_override_a_completed_material_error_assessment(tmp_path):
    plan = assignment(evidence="fixture")
    session = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, session)
    supplied[0]["evidence_kind"] = "fixture"
    supplied[0]["schema_version"] = "scopebench.handoff.fixture_outcome.v1"
    supplied[1].update(
        accepted=False,
        verified_success=False,
        material_errors=1,
        criteria=[
            {
                "criterion_id": "required",
                "satisfied": False,
                "rationale": "Material requirement failed",
            }
        ],
    )
    row = condition(analyze([plan], [session], supplied))
    assert row["automatic_check_passes"] == 1
    assert row["material_error_cases"] == 1
    assert row["verified_completions"] == 0
    assert row["incorrect_acceptances"] == 1


def test_expected_roles_and_explicit_zero_are_distinct_from_missing_effort(tmp_path):
    plan = assignment()
    plan["work_requirements"] += [
        {"actor_id": "preparer", "activity": "preparation"},
        {"actor_id": "owner", "activity": "response"},
    ]
    rec = create(
        tmp_path,
        plan,
        [{"actor_id": "preparer", "role": "preparer"}, {"actor_id": "owner", "role": "respondent"}],
    )
    rec.start("p1", "review", at=100)
    rec.pause("p1", at=160)
    rec.declare_coverage("p1", "review", "recorded", "Review complete", at=161)
    current = rec.submit("resolved", ARTIFACT, at=162)
    assert not current["timing_complete"]
    assert condition(analyze([plan], [current], []))["total_active_human_minutes"] is None
    rec.declare_coverage(
        "preparer",
        "preparation",
        "not_applicable",
        "Fixed common fixture supplied; no condition preparation occurred",
        at=163,
    )
    current = rec.declare_coverage(
        "owner", "response", "not_applicable", "No owner question was needed", at=164
    )
    assert current["timing_complete"]
    assert condition(analyze([plan], [current], []))["total_active_human_minutes"] == 1
    assert {row["coverage"] for row in current["work_coverage"]} == {"recorded", "not_applicable"}


def test_undeclared_scope_never_becomes_complete_from_one_review_interval(tmp_path):
    plan = assignment()
    plan["work_scope_declared"] = False
    current = finished(tmp_path, plan).snapshot()
    assert not current["timing_complete"]
    assert current["coverage_scope_declared"] is False


def test_recorded_coverage_requires_work_and_not_applicable_cannot_erase_it(tmp_path):
    rec = create(tmp_path, assignment())
    with pytest.raises(ValueError, match="actual closed interval"):
        rec.declare_coverage("p1", "review", "recorded", "No work", at=90)
    rec.start("p1", "review", at=100)
    rec.pause("p1", at=160)
    before = rec.path.read_bytes()
    with pytest.raises(ValueError, match="cannot erase"):
        rec.declare_coverage("p1", "review", "not_applicable", "Wrong declaration", at=161)
    assert rec.path.read_bytes() == before


def test_full_boundary_counts_signoff_and_separate_blind_audit(tmp_path):
    plan = assignment()
    plan["work_requirements"].append({"actor_id": "p1", "activity": "verification"})
    rec = create(tmp_path, plan, [{"actor_id": "separate-assessor", "role": "assessor"}])
    rec.start("p1", "review", at=100)
    rec.pause("p1", at=160)
    rec.declare_coverage("p1", "review", "recorded", "Review recorded", at=161)
    first = rec.submit("resolved", ARTIFACT, at=162)
    first_id = first["submission_id"]
    with pytest.raises(ValueError, match="explicit reopen"):
        rec.start("p1", "verification", at=163)
    rec.reopen("p1", "Normal operational sign-off still required", at=164)
    rec.start("p1", "verification", at=170)
    rec.pause("p1", at=200)
    rec.declare_coverage("p1", "verification", "recorded", "Normal sign-off captured", at=201)
    second = rec.submit("resolved", ARTIFACT, at=202)
    rec.start("separate-assessor", "measurement", at=210)
    current = rec.pause("separate-assessor", at=230)
    report = analyze([plan], [current], checks(plan, second))
    row = condition(report)
    assert row["observed_operational_seconds_lower_bound"] == 90
    assert row["measurement_seconds_lower_bound"] == 20
    assert row["assessment_time_unknown_records"] == 1
    assert row["total_active_human_minutes"] == 1.5
    assert report["assigned_attempts"] == 1
    assert current["submissions"][0]["submission_id"] == first_id
    assert current["submissions"][1]["previous_submission_id"] == first_id
    assert row["verified_completions"] == 1
    assert row["failed_or_unverified_work_seconds_lower_bound"] == 60
    assert "Operational role" in render_markdown(report)
    assert "Assigned-attempt trail" in render_markdown(report)


def test_prior_rejected_submission_does_not_override_repaired_final_outcome(tmp_path):
    plan = assignment()
    rec = finished(tmp_path, plan)
    first = rec.snapshot()
    prior_checks = checks(plan, first, accepted=False)
    rec.reopen("p1", "Repair a normal check failure", at=170)
    rec.start("p1", "repair", at=180)
    rec.pause("p1", at=210)
    rec.declare_coverage("p1", "repair", "recorded", "Repair complete", at=211)
    final = rec.submit("resolved", ARTIFACT, at=212)
    row = condition(analyze([plan], [final], prior_checks + checks(plan, final)))
    assert row["verified_completions"] == 1
    assert row["prior_submission_material_error_cases"] == 1
    assert row["material_error_cases"] == 0
    assert row["observed_operational_seconds_lower_bound"] == 90
    assert row["failed_or_unverified_work_seconds_lower_bound"] == 60
    old_only = condition(analyze([plan], [final], prior_checks))
    assert old_only["verified_completions"] == 0
    assert old_only["quality_unknown_cases"] == 1


def test_new_work_invalidates_prior_stage_coverage_until_redeclared(tmp_path):
    plan = assignment()
    rec = finished(tmp_path, plan)
    rec.reopen("p1", "Additional review", at=170)
    rec.start("p1", "review", at=180)
    rec.pause("p1", at=200)
    current = rec.submit("unresolved", ARTIFACT, at=201)
    assert not current["timing_complete"]
    current = rec.declare_coverage(
        "p1", "review", "recorded", "Both review intervals recorded", at=202
    )
    assert current["timing_complete"]


def test_current_identity_is_revalidated_inside_each_locked_mutation(tmp_path):
    rec = create(tmp_path, assignment())
    replacement = json.loads(rec.path.read_text())
    replacement["session_id"] = "foreign-session"
    rec.path.write_text(json.dumps(replacement))
    before = rec.path.read_bytes()
    with pytest.raises(ValueError, match="identity changed"):
        rec.start("p1", "review", at=100)
    assert rec.path.read_bytes() == before


def test_semantic_batch_is_atomic_and_retry_receipt_is_idempotent(tmp_path):
    rec = create(tmp_path, assignment())
    rec.start("p1", "review", at=100)
    before = rec.path.read_bytes()
    with pytest.raises(ValueError, match="active actor"):
        rec.append_batch(
            [
                {"event_type": "pause", "actor_id": "p1", "at": 160},
                {"event_type": "pause", "actor_id": "p1", "at": 160},
            ],
            operation_id="bad-batch",
            expected_revision=1,
        )
    assert rec.path.read_bytes() == before
    events = [
        {"event_type": "pause", "actor_id": "p1", "at": 160},
        {
            "event_type": "artifact",
            "actor_id": "p1",
            "artifact_hash": ARTIFACT,
            "text": "Captured same action",
            "at": 160,
        },
    ]
    saved = rec.append_batch(events, operation_id="pause-once", expected_revision=1)
    repeated = rec.append_batch(events, operation_id="pause-once", expected_revision=1)
    assert repeated["revision"] == saved["revision"] == 3
    assert repeated["operation_receipt"] == saved["operation_receipt"]
    before = rec.path.read_bytes()
    with pytest.raises(ValueError, match="different content"):
        rec.append_batch([{"event_type": "recover", "at": 170}], operation_id="pause-once")
    with pytest.raises(ValueError, match="stale session revision"):
        rec.start("p1", "repair", at=170, expected_revision=1)
    assert rec.path.read_bytes() == before


def test_concurrent_recorders_do_not_lose_distinct_actor_writes(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    rec = create(tmp_path, assignment(), [{"actor_id": "owner", "role": "respondent"}])
    second = Recorder(rec.path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(rec.start, "p1", "review", 100),
            pool.submit(second.start, "owner", "response", 100),
        ]
        for future in futures:
            future.result(timeout=3)
    current = rec.snapshot()
    assert len(current["events"]) == 2
    assert {active["actor_id"] for active in current["active"]} == {"p1", "owner"}
    assert len({event["event_id"] for event in current["events"]}) == 2


def test_failed_atomic_replace_preserves_previous_record_and_cleans_staging(tmp_path, monkeypatch):
    import scopebench.handoffs.recorder as module

    rec = create(tmp_path, assignment())
    before = rec.path.read_bytes()
    monkeypatch.setattr(
        module.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("injected replace failure"))
    )
    with pytest.raises(OSError, match="injected replace"):
        rec.start("p1", "review", at=100)
    assert rec.path.read_bytes() == before
    assert not list(tmp_path.glob(".handoff-*"))


@pytest.mark.parametrize("wall", [500.0, 3601000.0])
def test_wall_clock_jumps_do_not_become_active_labor(tmp_path, monkeypatch, wall):
    import scopebench.handoffs.recorder as module

    now = {"wall": 1000.0, "mono": 10.0}
    monkeypatch.setattr(module.time, "time", lambda: now["wall"])
    monkeypatch.setattr(module.time, "monotonic", lambda: now["mono"])
    rec = create(tmp_path, assignment())
    rec.start("p1", "review")
    now.update(wall=wall, mono=70.0)
    current = rec.pause("p1")
    assert current["intervals"][0]["duration_seconds"] == 60
    assert current["clock_discontinuity"]
    assert current["events"][-1]["wall_at"] == wall
    assert not current["timing_complete"]


def test_production_restart_requires_recovery_before_closing_old_timer(tmp_path):
    rec = create(tmp_path, assignment())
    rec.start("p1", "review")
    reopened = Recorder(rec.path)
    with pytest.raises(ValueError, match="changed recording clock"):
        reopened.pause("p1")
    current = reopened.recover()
    assert current["intervals"][0]["recovered"]
    assert not current["timing_complete"]


def test_live_same_person_overlap_across_assignments_is_rejected(tmp_path):
    one, two = assignment(), assignment("two")
    closed = finished(tmp_path, one).snapshot()
    rec = create(tmp_path, two)
    active = rec.start("p1", "review", at=120)
    with pytest.raises(ValueError, match="overlaps across"):
        analyze([one, two], [closed, active], [])


def test_unknown_outcome_versions_and_contradictory_evidence_are_rejected(tmp_path):
    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, current)
    supplied[0]["schema_version"] = "scopebench.handoff.verification.v999"
    with pytest.raises(ValueError, match="unsupported outcome schema"):
        analyze([plan], [current], supplied)
    supplied = checks(plan, current)
    supplied[0].update(checks=[], expected_check_count=100, quality_determined=False)
    with pytest.raises(ValueError):
        analyze([plan], [current], supplied)


def test_assessment_disagreement_stays_unknown_until_explicit_adjudication(tmp_path):
    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    auto, first = checks(plan, current)
    other = copy.deepcopy(first)
    other.update(
        record_id="other-rating",
        assessor_id="second-assessor",
        accepted=False,
        verified_success=False,
        material_errors=1,
        criteria=[
            {"criterion_id": "required", "satisfied": False, "rationale": "Disputed requirement"}
        ],
    )
    report = analyze([plan], [current], [auto, first, other])
    assert condition(report)["verified_completions"] == 0
    assert condition(report)["quality_unknown_cases"] == 1
    assert condition(report)["unresolved_assessment_sets"] == 1
    adjudication = copy.deepcopy(first)
    adjudication.update(
        record_id="adjudication",
        assessor_id="third-assessor",
        adjudicates=[first["record_id"], other["record_id"]],
        rationale="Resolved both recorded judgments against the criteria",
    )
    report = analyze([plan], [current], [auto, first, other, adjudication])
    assert condition(report)["verified_completions"] == 1
    assert len(report["outcome_records"]) == 4
    assert report["attempts"][0]["primary_outcome_ids"] == [auto["record_id"], "adjudication"]


def test_supersession_requires_same_context_and_rejects_cycles(tmp_path):
    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    auto, first = checks(plan, current)
    corrected = copy.deepcopy(first)
    corrected.update(
        record_id="corrected-rating",
        supersedes=first["record_id"],
        supersession_reason="Clerical correction",
    )
    first.update(supersedes="corrected-rating", supersession_reason="Invalid circular correction")
    with pytest.raises(ValueError, match="cyclic"):
        analyze([plan], [current], [auto, first, corrected])
    first.pop("supersedes")
    first.pop("supersession_reason")
    corrected["supersedes"] = "record-from-another-submission"
    with pytest.raises(ValueError, match="same assignment, submission"):
        analyze([plan], [current], [auto, first, corrected])


def test_supplied_assessment_seconds_are_study_overhead_and_cannot_double_count(tmp_path):
    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    supplied = checks(plan, current)
    supplied[1]["assessment_seconds"] = 20.0
    report = analyze([plan], [current], supplied)
    assert condition(report)["measurement_seconds_lower_bound"] == 20
    assert condition(report)["observed_operational_seconds_lower_bound"] == 60
    assert condition(report)["assessment_time_unknown_records"] == 0
    second_plan = assignment("two")
    rec = create(tmp_path, second_plan, [{"actor_id": "separate-assessor", "role": "assessor"}])
    rec.start("p1", "review", at=200)
    rec.pause("p1", at=260)
    current = rec.submit("resolved", ARTIFACT, at=261)
    rec.start("separate-assessor", "measurement", at=270)
    current = rec.snapshot()
    supplied = checks(second_plan, current)
    supplied[1]["assessment_seconds"] = 20.0
    with pytest.raises(ValueError, match="both active interval and supplied-seconds"):
        analyze([second_plan], [current], supplied)


def test_v1_session_and_missing_observed_study_binding_are_refused(tmp_path):
    rec = create(tmp_path, assignment())
    current = rec.snapshot()
    current["schema_version"] = "scopebench.handoff.session.v1"
    with pytest.raises(ValueError, match="recorded source"):
        parse_session(current)
    plan = assignment()
    del plan["study_hash"]
    with pytest.raises(ValueError, match="frozen study"):
        create(tmp_path, plan)


def test_declared_scope_cannot_omit_a_registered_operational_person(tmp_path):
    plan = assignment()
    with pytest.raises(ValueError, match="every operational participant"):
        Recorder.create(
            tmp_path / "omitted-role.json",
            plan,
            [{"actor_id": "p1", "role": "reviewer"}, {"actor_id": "preparer", "role": "preparer"}],
        )
    assert not (tmp_path / "omitted-role.json").exists()


def test_unplanned_operational_stage_remains_a_protocol_deviation(tmp_path):
    plan = assignment()
    rec = finished(tmp_path, plan)
    rec.reopen("p1", "Needed unplanned repair", at=170)
    rec.start("p1", "repair", at=180)
    rec.pause("p1", at=200)
    rec.declare_coverage("p1", "repair", "recorded", "Actual repair captured", at=201)
    current = rec.submit("resolved", ARTIFACT, at=202)
    assert current["unplanned_work"] == [{"actor_id": "p1", "activity": "repair"}]
    assert not current["timing_complete"]


def test_observed_assignment_requires_an_explicit_supported_version(tmp_path):
    plan = assignment()
    del plan["schema_version"]
    with pytest.raises(ValueError, match="explicit v2 schema"):
        create(tmp_path, plan)


@pytest.mark.parametrize("field", ["grader_hash", "expected_check_ids", "criterion_ids"])
def test_observed_roster_requires_complete_quality_inventory(tmp_path, field):
    plan = assignment()
    del plan[field]
    with pytest.raises(ValueError, match="inventories"):
        create(tmp_path, plan)


def test_observed_roster_cannot_omit_planned_participant_registry():
    from scopebench.handoffs.records import Assignment

    plan = assignment()
    del plan["participants"]
    with pytest.raises(ValueError, match="planned participant roster"):
        Assignment.model_validate(plan)


@pytest.mark.parametrize(
    "evidence",
    ["missing", "automatic_only", "checker_error", "material_error", "disputed", "complete"],
)
def test_current_and_retained_submission_share_tristate_quality(tmp_path, evidence):
    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    auto, human = checks(plan, current)
    supplied = []
    expected = None
    if evidence == "automatic_only":
        supplied = [auto]
    elif evidence == "checker_error":
        auto.update(
            verification_status="error",
            quality_determined=False,
            accepted=False,
            verified_success=False,
            material_errors=0,
            checks=[],
            error="worker failed",
            error_kind="worker_protocol",
        )
        supplied = [auto, human]
    elif evidence == "material_error":
        supplied = checks(plan, current, accepted=False)[:1]
        expected = True
    elif evidence == "disputed":
        rejected = checks(plan, current, accepted=False)[1]
        rejected.update(record_id="rejected-judgment", assessor_id="second-assessor")
        supplied = [auto, human, rejected]
        expected = True
    elif evidence == "complete":
        supplied = [auto, human]
        expected = False
    report = analyze([plan], [current], supplied)
    latest = report["attempts"][0]
    retained = latest["submissions"][-1]
    for key in (
        "quality_assessment_complete",
        "material_error_detected",
        "verification_errors",
        "missing_quality_methods",
        "assessment_disputed",
    ):
        assert latest[key] == retained[key]
    assert retained["material_error_detected"] is expected
    assert retained["quality_assessment_complete"] is (evidence == "complete")
    assert retained["assessment_disputed"] is (evidence == "disputed")
    assert retained["verification_errors"] == int(evidence == "checker_error")
    assert condition(report)["material_error_cases"] == int(expected is True)


def test_cross_assessor_supersession_cannot_remove_a_material_error(tmp_path):
    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    auto, rejection = checks(plan, current, accepted=False)
    replacement = checks(plan, current)[1]
    replacement.update(
        record_id="different-assessor-replacement",
        assessor_id="other-assessor",
        supersedes=rejection["record_id"],
        supersession_reason="Changed judgment",
    )
    with pytest.raises(ValueError, match="same declared assessor"):
        analyze([plan], [current], [auto, rejection, replacement])
    replacement["assessor_id"] = rejection["assessor_id"]
    report = analyze([plan], [current], [auto, rejection, replacement])
    assert len(report["outcome_records"]) == 3
    assert rejection["record_id"] not in report["attempts"][0]["primary_outcome_ids"]
    assert report["outcome_records"][1]["material_errors"] == 1


def assessment_segment(
    plan, current, *, index=1, status="incomplete", seconds=5.0, unknown=False, judgment=None
):
    return {
        "schema_version": "scopebench.handoff.assessment_attempt.v1",
        "record_id": "audit-segment-" + str(index),
        "attempt_id": "audit-attempt",
        "segment_index": index,
        "assignment_id": plan["assignment_id"],
        "session_id": current["session_id"],
        "submission_id": current["submission_id"],
        "case_id": plan["case_id"],
        "case_hash": plan["case_hash"],
        "study_hash": plan["study_hash"],
        "artifact_hash": ARTIFACT,
        "assessor_id": "separate-assessor",
        "independence_declared": True,
        "session_evidence_kind": plan["evidence_kind"],
        "status": status,
        "criteria": [
            {
                "criterion_id": "required",
                "satisfied": True if judgment else None,
                "rationale": "Retained synthetic finding",
            }
        ],
        "assessment_seconds_lower_bound": seconds,
        "time_unknown": unknown,
        "timing_source": "attempt_elapsed",
        "judgment_record_id": judgment,
        "recorded_at": "2026-12-11T00:00:00+00:00",
    }


def test_attempt_segments_count_once_with_unrelated_prior_interval_and_correction(tmp_path):
    plan = assignment()
    rec = create(tmp_path, plan, [{"actor_id": "separate-assessor", "role": "assessor"}])
    rec.start("separate-assessor", "measurement", at=10)
    rec.pause("separate-assessor", at=15)
    rec.start("p1", "review", at=100)
    rec.pause("p1", at=160)
    current = rec.submit("resolved", ARTIFACT, at=161)
    auto, human = checks(plan, current)
    human.update(
        schema_version="scopebench.handoff.assessment.v3", assessment_attempt_id="audit-attempt"
    )
    first = assessment_segment(plan, current, seconds=20.0, unknown=True)
    final = assessment_segment(
        plan, current, index=2, status="completed", seconds=15.0, judgment=human["record_id"]
    )
    human["criteria"] = copy.deepcopy(final["criteria"])
    report = analyze([plan], [current], [auto, human], assessment_attempts=[first, final])
    assert condition(report)["assessment_seconds_lower_bound"] == 35
    assert condition(report)["measurement_seconds_lower_bound"] == 40
    assert condition(report)["assessment_time_unknown_records"] == 1
    assert condition(report)["assessment_attempts"] == 1
    assert condition(report)["incomplete_assessment_attempts"] == 0
    assert condition(report)["observed_operational_seconds_lower_bound"] == 60
    corrected = copy.deepcopy(human)
    corrected.update(
        record_id="clerical-correction",
        assessment_id="clerical-correction",
        supersedes=human["record_id"],
        supersession_reason="Retained correction",
        schema_version="scopebench.handoff.assessment.v2",
        assessment_attempt_id=None,
    )
    report = analyze(
        [plan], [current], [auto, human, corrected], assessment_attempts=[first, final]
    )
    assert condition(report)["assessment_seconds_lower_bound"] == 35
    assert condition(report)["measurement_seconds_lower_bound"] == 40
    assert condition(report)["assessment_time_unknown_records"] == 2


@pytest.mark.parametrize(
    "invalid", ["duplicate", "gap", "context", "missing_judgment", "missing_receipt"]
)
def test_attempt_bound_report_rejects_ambiguous_or_missing_timing_evidence(tmp_path, invalid):
    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    auto, human = checks(plan, current)
    human.update(
        schema_version="scopebench.handoff.assessment.v3", assessment_attempt_id="audit-attempt"
    )
    final = assessment_segment(plan, current, status="completed", judgment=human["record_id"])
    human["criteria"] = copy.deepcopy(final["criteria"])
    segments = [final]
    supplied = [auto, human]
    if invalid == "duplicate":
        segments.append(copy.deepcopy(final))
    elif invalid == "gap":
        final["segment_index"] = 2
    elif invalid == "context":
        final["artifact_hash"] = sha("wrong")
    elif invalid == "missing_judgment":
        supplied = [auto]
    else:
        segments = []
    with pytest.raises(ValueError):
        analyze([plan], [current], supplied, assessment_attempts=segments)


def test_unrelated_closed_measurement_interval_never_covers_a_later_unbound_audit(tmp_path):
    plan = assignment()
    rec = create(tmp_path, plan, [{"actor_id": "separate-assessor", "role": "assessor"}])
    rec.start("separate-assessor", "measurement", at=10)
    rec.pause("separate-assessor", at=15)
    rec.start("p1", "review", at=100)
    rec.pause("p1", at=160)
    current = rec.submit("resolved", ARTIFACT, at=161)
    supplied = checks(plan, current)
    report = analyze([plan], [current], supplied)
    assert condition(report)["assessment_time_unknown_records"] == 1
    assert condition(report)["measurement_seconds_lower_bound"] == 5
    supplied[1]["assessment_seconds"] = 20.0
    report = analyze([plan], [current], supplied)
    assert condition(report)["assessment_time_unknown_records"] == 0
    assert condition(report)["assessment_seconds_lower_bound"] == 20
    assert condition(report)["measurement_seconds_lower_bound"] == 25


def test_legacy_audit_schedule_stays_unknown_with_conservative_bound_and_original_receipts(
    tmp_path,
):
    plans = [assignment("one", participant="p1"), assignment("two", participant="p2")]
    sessions = [
        finished(tmp_path, plan, start=100 + index * 100).snapshot()
        for index, plan in enumerate(plans)
    ]
    segments = []
    for index, (plan, session) in enumerate(zip(plans, sessions)):
        segment = assessment_segment(plan, session, seconds=60.0, status="cancelled")
        segment.update(record_id=f"audit{index}", attempt_id=f"attempt{index}")
        segments.append(segment)
    report = analyze(plans, sessions, [], assessment_attempts=segments)
    row = condition(report)
    assert row["assessment_reported_seconds_sum"] == 120
    assert row["assessment_seconds_lower_bound"] == 60
    assert row["measurement_seconds_lower_bound"] == 60
    assert row["assessment_scheduling_unverified_records"] == 2
    assert row["assessment_scheduling_complete"] is False
    assert [
        item["assessment_seconds_lower_bound"] for item in report["assessment_attempt_records"]
    ] == [60, 60]
    assert "Scheduling remains unverified" in render_markdown(report)


@pytest.mark.parametrize("overlap", [False, True])
def test_timed_audit_segments_require_nonoverlapping_enclosures_for_one_assessor(tmp_path, overlap):
    plans = [assignment("one", participant="p1"), assignment("two", participant="p2")]
    sessions = [
        finished(tmp_path, plan, start=100 + index * 100).snapshot()
        for index, plan in enumerate(plans)
    ]
    segments = []
    for index, (plan, session) in enumerate(zip(plans, sessions)):
        segment = assessment_segment(plan, session, seconds=60.0, status="cancelled")
        start = 0 if index == 0 or overlap else 1
        segment.update(
            schema_version="scopebench.handoff.assessment_attempt.v2",
            record_id=f"audit{index}",
            attempt_id=f"attempt{index}",
            recorded_at=f"2026-12-11T00:0{start}:00+00:00",
            interval_ended_at=f"2026-12-11T00:0{start + 1}:00+00:00",
        )
        segments.append(segment)
    if overlap:
        with pytest.raises(ValueError, match="assessment timing overlaps"):
            analyze(plans, sessions, [], assessment_attempts=segments)
    else:
        report = analyze(plans, sessions, [], assessment_attempts=segments)
        assert condition(report)["assessment_seconds_lower_bound"] == 120
        assert condition(report)["assessment_scheduling_complete"] is True
        assert (
            report["assessment_attempt_records"][0]["interval_ended_at"]
            == segments[0]["interval_ended_at"]
        )


@pytest.mark.parametrize("invalid", ["missing", "naive", "backwards", "non_utc", "short_enclosure"])
def test_timed_audit_refuses_invalid_schedule_bounds(tmp_path, invalid):
    from scopebench.handoffs.assessment_attempts import parse_assessment_attempt

    plan = assignment()
    session = finished(tmp_path, plan).snapshot()
    segment = assessment_segment(plan, session)
    segment.update(
        schema_version="scopebench.handoff.assessment_attempt.v2",
        interval_ended_at="2026-12-11T00:01:00+00:00",
    )
    if invalid == "missing":
        del segment["interval_ended_at"]
    elif invalid == "naive":
        segment["interval_ended_at"] = "2026-12-11T00:01:00"
    elif invalid == "backwards":
        segment["interval_ended_at"] = "2026-12-10T00:01:00+00:00"
    elif invalid == "short_enclosure":
        segment["interval_ended_at"] = segment["recorded_at"]
    else:
        segment["interval_ended_at"] = "2026-12-11T00:01:00+01:00"
    with pytest.raises(ValueError):
        parse_assessment_attempt(segment)


def test_legacy_audit_cannot_double_count_unbound_measurement_time_for_same_assessor(tmp_path):
    plans = [assignment("one", participant="p1"), assignment("two", participant="p2")]
    sessions = []
    for index, plan in enumerate(plans):
        recorder = create(
            tmp_path, plan, extras=[{"actor_id": "separate-assessor", "role": "assessor"}]
        )
        if index == 0:
            recorder.start("separate-assessor", "measurement", at=10)
            recorder.pause("separate-assessor", at=70)
        actor = plan["participant_id"]
        recorder.start(actor, "review", at=100 + index * 100)
        recorder.pause(actor, at=160 + index * 100)
        recorder.declare_coverage(
            actor, "review", "recorded", "Synthetic coverage", at=161 + index * 100
        )
        sessions.append(recorder.submit("resolved", ARTIFACT, at=162 + index * 100))
    segments = []
    for index, (plan, session) in enumerate(zip(plans, sessions)):
        segment = assessment_segment(plan, session, seconds=60.0, status="cancelled")
        segment.update(record_id=f"audit{index}", attempt_id=f"attempt{index}")
        segments.append(segment)
    row = condition(analyze(plans, sessions, [], assessment_attempts=segments))
    assert row["assessment_reported_seconds_sum"] == 120
    assert row["assessment_seconds_lower_bound"] == 60
    assert row["measurement_seconds_lower_bound"] == 60
    assert row["assessment_scheduling_complete"] is False
