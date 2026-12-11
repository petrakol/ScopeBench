"""Actual guided check and assessor inputs stay bound to the saved submission."""

import json

import pytest

from scopebench.handoffs import assessment_flow as flow
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.study import prepare_assignment, read_json
from scopebench.handoffs.web import checkpoint_artifact
from scopebench.handoffs.workflow import initialize_run, run_records


def recorded(tmp_path):
    directory = tmp_path / "local record"
    work = directory / "work"
    assignment = prepare_assignment(
        None,
        "clamp_correct",
        "ordinary",
        "reviewer",
        work,
        participants=[{"actor_id": "reviewer", "role": "reviewer"}],
        work_scope_declared=True,
        work_requirements=[
            {"actor_id": "reviewer", "activity": "review"},
            {"actor_id": "reviewer", "activity": "verification"},
        ],
    )
    initialize_run([work / "assignment.json"], directory / "run")
    recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
    recorder.start("reviewer", "review")
    recorder.pause("reviewer")
    fingerprint = checkpoint_artifact(work / "assignment.json", assignment)
    recorder.submit("resolved", fingerprint, reason="synthetic test submission")
    return directory, recorder


def answers(monkeypatch, *values):
    supplied = iter(values)

    def reply(prompt):
        value = next(supplied)
        if callable(value):
            return value()
        return value

    monkeypatch.setattr("builtins.input", reply)


def assessment_answers(*, accepted="yes", material="0", overall="all requirements checked"):
    return [
        "yes",
        "assessor",
        "yes",
        "yes",
        "criterion one checked",
        "yes",
        "criterion two checked",
        "yes",
        "criterion three checked",
        accepted,
        material,
        overall,
    ]


def test_verification_opt_out_does_not_change_records(tmp_path, monkeypatch):
    directory, recorder = recorded(tmp_path)
    before = recorder.path.read_bytes()
    answers(monkeypatch, "no")
    assert flow.follow_up(directory, action="verify") == 0
    assert recorder.path.read_bytes() == before
    assert list((directory / "run/checks").iterdir()) == []


def test_guided_verification_records_operator_work_and_new_candidate(tmp_path, monkeypatch):
    directory, recorder = recorded(tmp_path)
    original_id = recorder.snapshot()["submission_id"]
    snapshots = []
    monkeypatch.setattr(flow, "_publish", lambda d: snapshots.append(d))
    answers(monkeypatch, "yes", "reviewer", "", "yes")
    assert flow.follow_up(directory, action="verify") == 0
    state = recorder.snapshot()
    assert len(state["submissions"]) == 2
    assert state["submissions"][0]["submission_id"] == original_id
    assert state["submission_id"] != original_id
    assert any(i["activity"] == "verification" for i in state["intervals"])
    assert not state["active"]
    checks = run_records(directory / "run")[2]
    assert len(checks) == 2 and all(c["accepted"] for c in checks)
    assert {c["submission_id"] for c in checks} == {
        state["submission_id"],
        original_id,
    }
    assert snapshots == [directory]


def test_assessor_is_real_input_and_all_criteria_are_saved(tmp_path, monkeypatch):
    directory, recorder = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, *assessment_answers())
    assert flow.follow_up(directory, action="assess") == 0
    (assessment,) = run_records(directory / "run")[2]
    assert assessment["evidence_kind"] == "human_assessment"
    assert assessment["assessor_id"] == "assessor"
    assert assessment["submission_id"] == recorder.snapshot()["submission_id"]
    assert assessment["assessment_seconds"] >= 0
    assert assessment["independence_declared"] is True
    assert len(assessment["criteria"]) == 3
    assert all(c["satisfied"] is True for c in assessment["criteria"])


def test_assessor_blank_finding_does_not_publish_judgment(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "")
    with pytest.raises(ValueError, match="finding and its reason"):
        flow.follow_up(directory, action="assess")
    assert not list((directory / "run/checks").iterdir())


def test_operational_actor_cannot_claim_independent_audit(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    answers(monkeypatch, "yes", "reviewer", "yes")
    with pytest.raises(ValueError, match="operational participant"):
        flow.follow_up(directory, action="assess")
    assert not (directory / "assessments").exists()
    assert not list((directory / "run/checks").iterdir())


def test_changed_submission_is_rejected_at_publication(tmp_path, monkeypatch):
    directory, recorder = recorded(tmp_path)
    assignment = read_json(directory / "work/assignment.json")
    fingerprint = checkpoint_artifact(directory / "work/assignment.json", assignment)

    def change():
        recorder.reopen("reviewer", "synthetic concurrent repair")
        recorder.submit("resolved", fingerprint, reason="later synthetic submission")
        return "all requirements checked"

    script = assessment_answers()
    script[-1] = change
    answers(monkeypatch, *script)
    with pytest.raises(ValueError, match="candidate changed"):
        flow.follow_up(directory, action="assess")
    assert not list((directory / "run/checks").iterdir())


def test_corrected_judgment_keeps_previous_rating(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, *assessment_answers())
    assert flow.follow_up(directory, action="assess") == 0
    (first_file,) = (directory / "run/checks").iterdir()
    old = first_file.read_bytes()
    first = json.loads(old)
    script = assessment_answers(accepted="no", material="1", overall="found a material issue")
    script[3:3] = [first["record_id"], "correcting my earlier oversight"]
    script[5] = "no"
    answers(monkeypatch, *script)
    assert flow.follow_up(directory, action="assess") == 0
    results = run_records(directory / "run")[2]
    assert len(results) == 2
    assert first_file.read_bytes() == old
    correction = next(c for c in results if c["record_id"] != first["record_id"])
    assert correction["supersedes"] == first["record_id"]
    assert not correction["accepted"]


def test_unknown_criterion_remains_unfinished(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    answers(
        monkeypatch,
        "yes",
        "assessor",
        "yes",
        "unknown",
        "need policy",
        "yes",
        "checked",
        "yes",
        "checked",
    )
    assert flow.follow_up(directory, action="assess") == 0
    assert not list((directory / "run/checks").iterdir())
    (draft,) = directory.glob("assessments/*/incomplete-findings.json")
    assert read_json(draft)[0]["satisfied"] is None


def test_finished_flow_publishes_new_reports_and_keeps_old_bytes(tmp_path, monkeypatch):
    from scopebench.handoffs.cli import replay_report
    from scopebench.handoffs.record import publish_report

    directory, _ = recorded(tmp_path)
    before = publish_report(directory)
    original = {p.relative_to(before): p.read_bytes() for p in before.rglob("*") if p.is_file()}
    answers(monkeypatch, "yes", "reviewer", "", "yes")
    assert flow.follow_up(directory, action="verify") == 0
    answers(monkeypatch, *assessment_answers())
    assert flow.follow_up(directory, action="assess") == 0
    saved = list((directory / "reports").glob("*/report.json"))
    assert len(saved) == 2
    reports = [replay_report(path.parent) for path in saved]
    assert any(r["conditions"][0]["verified_completions"] == 1 for r in reports)
    assert original == {
        p.relative_to(before): p.read_bytes() for p in before.rglob("*") if p.is_file()
    }
    replay_report(before)


def test_partially_entered_audit_retains_its_completed_findings(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)

    def interrupt():
        raise KeyboardInterrupt

    answers(monkeypatch, "yes", "assessor", "yes", "yes", "first checked", interrupt)
    assert flow.follow_up(directory, action="assess") == 130
    (finding,) = directory.glob("assessments/*/finding-1.json")
    assert read_json(finding)["rationale"] == "first checked"
    assert not list((directory / "run/checks").iterdir())


@pytest.mark.parametrize("state", ["missing", "paused", "active"])
def test_finish_points_pending_work_to_the_same_resume_command(
    tmp_path, monkeypatch, capsys, state
):
    import shlex

    directory = tmp_path / "pending record"
    assignment = prepare_assignment(
        None, "clamp_correct", "ordinary", "reviewer", directory / "work"
    )
    initialize_run([directory / "work/assignment.json"], directory / "run")
    if state != "missing":
        recorder = Recorder.create(
            directory / "work/session.json", assignment, assignment["participants"]
        )
        recorder.start("reviewer", "review")
        if state == "paused":
            recorder.pause("reviewer")
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("pending work should offer resume first")
    )
    assert flow.follow_up(directory) == 0
    line = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Resume the same recording with ")
    )
    command = shlex.split(line.removeprefix("Resume the same recording with "))
    assert command[-2:] == ["--resume", str(directory)]
    assert not list((directory / "run/checks").iterdir())
