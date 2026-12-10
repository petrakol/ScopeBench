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
        "assignment_id": f"{case}-{participant}-{condition}",
        "case_id": case,
        "condition_id": condition,
        "participant_id": participant,
        "case_hash": sha(case),
        "condition_hash": sha(case + condition),
        "evidence_kind": evidence,
    }


def create(tmp_path, plan, extras=None):
    return Recorder.create(
        tmp_path / f"{plan['assignment_id']}.json",
        plan,
        [{"actor_id": plan["participant_id"], "role": "reviewer"}, *(extras or [])],
        evidence_kind=plan["evidence_kind"],
    )


def finished(tmp_path, plan, status="resolved", start=100):
    recorder = create(tmp_path, plan)
    actor = plan["participant_id"]
    recorder.start(actor, "review", at=start)
    recorder.pause(actor, at=start + 60)
    recorder.submit(status, ARTIFACT, at=start + 61)
    return recorder


def checks(plan, session, accepted=True, independent=True):
    base = {
        "assignment_id": plan["assignment_id"],
        "session_id": session["session_id"],
        "case_hash": plan["case_hash"],
        "artifact_hash": ARTIFACT,
        "verified_success": accepted,
        "material_errors": 0 if accepted else 1,
        "session_evidence_kind": plan["evidence_kind"],
    }
    return [
        base | {"evidence_kind": "automated_checks"},
        base
        | {
            "evidence_kind": "human_assessment",
            "assessor_id": "separate-assessor",
            "independence_declared": independent,
            "rationale": "Acceptance criteria checked.",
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
    rec.correct_interval(first, 101, 125, "Corrected accidental early start", at=160)
    assert len(rec.snapshot()["events"]) == 5
    assert rec.snapshot()["intervals"][0]["corrected"]
    before = rec.path.read_bytes()
    with pytest.raises(ValueError, match="overlapping"):
        rec.correct_interval(first, 101, 140, "Incorrect overlap", at=170)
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
    supplied[0].update(verified_success=False, material_errors=0, verification_status="error")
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
    supplied[0].update(verified_success=False, material_errors=1)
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
    with pytest.raises(ValueError, match="evidence kinds"):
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
    supplied[0]["material_errors"] = 2
    supplied[1]["material_errors"] = 3
    report = analyze([plan], [session], supplied)
    row = condition(report)
    assert report["schema_version"] == "scopebench.handoff.report.v2"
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
    failed_check[0].update(verified_success=False, material_errors=0, verification_status="error")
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
    supplied[1].update(verified_success=False, material_errors=1)
    row = condition(analyze([plan], [session], supplied))
    assert row["automatic_check_passes"] == 1
    assert row["material_error_cases"] == 1
    assert row["verified_completions"] == 0
    assert row["incorrect_acceptances"] == 1
