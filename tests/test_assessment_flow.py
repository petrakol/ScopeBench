"""Actual guided check and assessor inputs stay bound to the saved submission."""

import json

import pytest

from scopebench.handoffs import assessment_flow as flow
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.study import prepare_assignment, read_json
from scopebench.handoffs.web import checkpoint_artifact
from scopebench.handoffs.workflow import initialize_run, run_assessment_attempts, run_records


def recorded(tmp_path, *, prior_measurement=False, study=None):
    directory = tmp_path / "local record"
    work = directory / "work"
    assignment = prepare_assignment(
        study,
        "clamp_correct",
        "ordinary",
        "reviewer",
        work,
        participants=[
            {"actor_id": "reviewer", "role": "reviewer"},
            *([{"actor_id": "assessor", "role": "assessor"}] if prior_measurement else []),
        ],
        work_scope_declared=True,
        work_requirements=[
            {"actor_id": "reviewer", "activity": "review"},
            {"actor_id": "reviewer", "activity": "verification"},
        ],
    )
    initialize_run([work / "assignment.json"], directory / "run")
    recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
    if prior_measurement:
        recorder.start("assessor", "measurement", at=100)
        recorder.pause("assessor", at=105)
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
    answers(monkeypatch, "yes", "reviewer", "yes", "yes")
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
    assert assessment["assessment_seconds"] is None
    (attempt,) = run_assessment_attempts(directory / "run")
    assert attempt["assessment_seconds_lower_bound"] >= 0
    assert assessment["assessment_attempt_id"] == attempt["attempt_id"]
    assert attempt["judgment_record_id"] == assessment["record_id"]
    assert assessment["independence_declared"] is True
    assert len(assessment["criteria"]) == 3
    assert all(c["satisfied"] is True for c in assessment["criteria"])


def test_assessor_blank_finding_does_not_publish_judgment(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "", "cancel")
    assert flow.follow_up(directory, action="assess") == 0
    assert not run_records(directory / "run")[2]
    (attempt,) = run_assessment_attempts(directory / "run")
    assert attempt["status"] == "cancelled"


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
    (first_file,) = directory.glob("run/assessment-attempts/*/judgment.json")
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
    answers(monkeypatch, "yes", "reviewer", "yes", "yes")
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


def stop_input():
    raise EOFError


def test_interrupted_assessment_resumes_same_draft_and_counts_segments_once(tmp_path, monkeypatch):
    from scopebench.handoffs.analysis import analyze

    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "first checked", stop_input)
    assert flow.follow_up(directory, action="assess") == 130
    first = run_assessment_attempts(directory / "run")[0]
    answers(
        monkeypatch,
        "yes",
        "assessor",
        "yes",
        "second checked",
        "yes",
        "third checked",
        "yes",
        "0",
        "complete",
    )
    assert flow.follow_up(directory, action="assess") == 0
    attempts = sorted(
        run_assessment_attempts(directory / "run"), key=lambda row: row["segment_index"]
    )
    assert [row["status"] for row in attempts] == ["interrupted", "completed"]
    assert {row["attempt_id"] for row in attempts} == {first["attempt_id"]}
    assert attempts[-1]["criteria"][0]["rationale"] == "first checked"
    assignments, sessions, outcomes = run_records(directory / "run")
    report = analyze(assignments, sessions, outcomes, assessment_attempts=attempts)
    condition = report["conditions"][0]
    assert condition["assessment_attempts"] == 1
    assert condition["incomplete_assessment_attempts"] == 0
    assert condition["assessment_seconds_lower_bound"] == sum(
        row["assessment_seconds_lower_bound"] for row in attempts
    )
    assert condition["assessment_time_unknown_records"] == 0


def test_unknown_draft_resumes_only_unknown_criteria(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(
        monkeypatch,
        "yes",
        "assessor",
        "yes",
        "unknown",
        "need policy",
        "yes",
        "second",
        "yes",
        "third",
    )
    assert flow.follow_up(directory, action="assess") == 0
    answers(monkeypatch, "yes", "assessor", "yes", "policy established", "yes", "0", "all reviewed")
    assert flow.follow_up(directory, action="assess") == 0
    (judgment,) = run_records(directory / "run")[2]
    assert [row["rationale"] for row in judgment["criteria"]] == [
        "policy established",
        "second",
        "third",
    ]
    assert len(list(directory.glob("assessments/*/finding-1*.json"))) == 2


def test_typo_reprompts_at_current_criterion_and_numeric_field(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    script = assessment_answers()
    script[7:7] = ["yess"]
    script[-3:-3] = ["maybe"]
    script[-2:-2] = ["minus one", "-1", "1.5"]
    answers(monkeypatch, *script)
    assert flow.follow_up(directory, action="assess") == 0
    (judgment,) = run_records(directory / "run")[2]
    assert len(judgment["criteria"]) == 3
    assert len(list(directory.glob("assessments/*/finding-*.json"))) == 3


def test_back_revisits_preceding_criterion_and_retains_original_finding(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(
        monkeypatch,
        "yes",
        "assessor",
        "yes",
        "yes",
        "first",
        "yes",
        "second",
        "back",
        "no",
        "second corrected",
        "yes",
        "third",
        "no",
        "1",
        "needs repair",
    )
    assert flow.follow_up(directory, action="assess") == 0
    (judgment,) = run_records(directory / "run")[2]
    assert judgment["criteria"][1]["satisfied"] is False
    assert len(list(directory.glob("assessments/*/finding-2*.json"))) == 2


def test_unrelated_prior_interval_does_not_cover_later_audit(tmp_path, monkeypatch):
    from scopebench.handoffs.analysis import analyze

    directory, _ = recorded(tmp_path, prior_measurement=True)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, *assessment_answers())
    assert flow.follow_up(directory, action="assess") == 0
    attempts = run_assessment_attempts(directory / "run")
    assignments, sessions, judgments = run_records(directory / "run")
    condition = analyze(assignments, sessions, judgments, assessment_attempts=attempts)[
        "conditions"
    ][0]
    seconds = sum(row["assessment_seconds_lower_bound"] for row in attempts)
    assert condition["assessment_seconds_lower_bound"] == seconds
    assert condition["measurement_seconds_lower_bound"] == 5 + seconds
    assert seconds > 0


def test_active_measurement_requires_pause_before_guided_audit(tmp_path, monkeypatch):
    directory, recorder = recorded(tmp_path, prior_measurement=True)
    recorder.reopen("reviewer", "open interval test")
    recorder.start("assessor", "measurement")
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("active timer must be refused first")
    )
    with pytest.raises(ValueError, match="pause the recorded people"):
        flow.follow_up(directory, action="assess")
    assert not run_assessment_attempts(directory / "run")


def test_changed_submission_refuses_resuming_draft_without_rewriting(tmp_path, monkeypatch):
    directory, recorder = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "first", stop_input)
    assert flow.follow_up(directory, action="assess") == 130
    (draft_path,) = directory.glob("assessments/*/draft.json")
    before = draft_path.read_bytes()
    assignment = read_json(directory / "work/assignment.json")
    fingerprint = checkpoint_artifact(directory / "work/assignment.json", assignment)
    recorder.reopen("reviewer", "later correction")
    recorder.submit("resolved", fingerprint, reason="new submission")
    answers(monkeypatch, "yes", "assessor", "resume")
    with pytest.raises(ValueError, match="candidate changed"):
        flow.follow_up(directory, action="assess")
    assert draft_path.read_bytes() == before
    assert not run_records(directory / "run")[2]


def test_changed_criterion_file_refuses_resume_without_rewriting(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "first", stop_input)
    assert flow.follow_up(directory, action="assess") == 130
    (draft_path,) = directory.glob("assessments/*/draft.json")
    before = draft_path.read_bytes()
    (finding,) = directory.glob("assessments/*/finding-1.json")
    finding.write_text('{"criterion_id":"criterion-1","satisfied":true,"rationale":"changed"}')
    answers(monkeypatch, "yes", "assessor")
    with pytest.raises(ValueError, match="finding file differs"):
        flow.follow_up(directory, action="assess")
    assert draft_path.read_bytes() == before


def test_crashed_draft_recovery_excludes_downtime_and_retains_unknown(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    original = flow.atomic_new_json

    def lose_receipt(path, value):
        if path.parent.name == "assessment-attempts":
            raise OSError("synthetic interrupted receipt write")
        original(path, value)

    monkeypatch.setattr(flow, "atomic_new_json", lose_receipt)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "first", stop_input)
    with pytest.raises(OSError, match="synthetic interrupted"):
        flow.follow_up(directory, action="assess")
    (draft_path,) = directory.glob("assessments/*/draft.json")
    lower_bound = read_json(draft_path)["active_segment"]["seconds_lower_bound"]
    monkeypatch.setattr(flow, "atomic_new_json", original)
    answers(monkeypatch, "yes", "assessor", "yes", "second", "yes", "third", "yes", "0", "complete")
    assert flow.follow_up(directory, action="assess") == 0
    attempts = sorted(
        run_assessment_attempts(directory / "run"), key=lambda row: row["segment_index"]
    )
    assert attempts[0]["assessment_seconds_lower_bound"] == lower_bound
    assert attempts[0]["time_unknown"] is True
    assert attempts[-1]["status"] == "completed"


def test_completion_pair_failure_never_publishes_half_judgment(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    original = flow.atomic_new_json

    def fail_pair(path, value):
        if path.name == "attempt.json":
            raise OSError("synthetic pair failure")
        original(path, value)

    monkeypatch.setattr(flow, "atomic_new_json", fail_pair)
    answers(monkeypatch, *assessment_answers())
    with pytest.raises(OSError, match="synthetic pair failure"):
        flow.follow_up(directory, action="assess")
    assert not run_records(directory / "run")[2]
    assert not run_assessment_attempts(directory / "run")
    monkeypatch.setattr(flow, "atomic_new_json", original)
    answers(monkeypatch, "yes", "assessor")
    assert flow.follow_up(directory, action="assess") == 0
    assert len(run_records(directory / "run")[2]) == 1
    assert len(run_assessment_attempts(directory / "run")) == 2


def test_unsupported_attempt_and_draft_versions_are_not_rewritten(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "yes", "assessor", "yes", "cancel")
    assert flow.follow_up(directory, action="assess") == 0
    (draft_path,) = directory.glob("assessments/*/draft.json")
    value = read_json(draft_path)
    value["schema_version"] = "scopebench.handoff.assessment_draft.v99"
    draft_path.write_text(json.dumps(value))
    before = draft_path.read_bytes()
    answers(monkeypatch, "yes", "assessor")
    with pytest.raises(ValueError, match="unsupported assessment draft"):
        flow.follow_up(directory, action="assess")
    assert draft_path.read_bytes() == before
    (receipt,) = (directory / "run/assessment-attempts").glob("*.json")
    value = read_json(receipt)
    value["schema_version"] = "scopebench.handoff.assessment_attempt.v99"
    receipt.write_text(json.dumps(value))
    before = receipt.read_bytes()
    with pytest.raises(ValueError, match="unsupported assessment attempt"):
        run_assessment_attempts(directory / "run")
    assert receipt.read_bytes() == before


def test_populated_v2_judgment_stays_intact_beside_new_attempt_correction(tmp_path, monkeypatch):
    from scopebench.handoffs.analysis import analyze

    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, *assessment_answers())
    assert flow.follow_up(directory, action="assess") == 0
    (judgment_path,) = directory.glob("run/assessment-attempts/*/judgment.json")
    pair = judgment_path.parent
    old = read_json(judgment_path)
    old["schema_version"] = "scopebench.handoff.assessment.v2"
    old.pop("assessment_attempt_id")
    old["assessment_seconds"] = 2.5
    legacy = directory / "run/checks/old-judgment.json"
    legacy.write_text(json.dumps(old))
    for child in pair.iterdir():
        child.unlink()
    pair.rmdir()
    original = legacy.read_bytes()
    script = assessment_answers()
    script[3:3] = [old["record_id"], "retained correction reason"]
    answers(monkeypatch, *script)
    assert flow.follow_up(directory, action="assess") == 0
    assignments, sessions, outcomes = run_records(directory / "run")
    attempts = run_assessment_attempts(directory / "run")
    condition = analyze(assignments, sessions, outcomes, assessment_attempts=attempts)[
        "conditions"
    ][0]
    assert legacy.read_bytes() == original
    assert len(outcomes) == 2 and len(attempts) == 1
    assert (
        condition["assessment_seconds_lower_bound"]
        == 2.5 + attempts[0]["assessment_seconds_lower_bound"]
    )


def test_finish_menu_and_verification_actor_typo_reprompt_locally(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "wrong menu", "v", "yes", "typo", "reviewer", "yes", "yes")
    assert flow.follow_up(directory) == 0
    assert len(run_records(directory / "run")[2]) == 2


def test_stale_draft_preserved_while_assessor_explicitly_starts_current_audit(
    tmp_path, monkeypatch
):
    directory, recorder = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "old finding", stop_input)
    assert flow.follow_up(directory, action="assess") == 130
    (draft_path,) = directory.glob("assessments/*/draft.json")
    original = draft_path.read_bytes()
    assignment = read_json(directory / "work/assignment.json")
    fingerprint = checkpoint_artifact(directory / "work/assignment.json", assignment)
    recorder.reopen("reviewer", "new submitted attempt")
    recorder.submit("resolved", fingerprint, reason="new submission")
    script = assessment_answers()
    script[2:2] = ["new"]
    answers(monkeypatch, *script)
    assert flow.follow_up(directory, action="assess") == 0
    assert draft_path.read_bytes() == original
    assert len({row["attempt_id"] for row in run_assessment_attempts(directory / "run")}) == 2
    (judgment,) = run_records(directory / "run")[2]
    assert judgment["submission_id"] == recorder.snapshot()["submission_id"]


def test_receipt_committed_before_draft_update_recovers_without_rewriting(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    original = flow.atomic_replace_json

    def lose_update(path, value):
        if value.get("active_segment") is None and value.get("segments"):
            raise OSError("synthetic lost draft update")
        original(path, value)

    monkeypatch.setattr(flow, "atomic_replace_json", lose_update)
    answers(monkeypatch, "yes", "assessor", "yes", "cancel")
    with pytest.raises(OSError, match="synthetic lost draft update"):
        flow.follow_up(directory, action="assess")
    (receipt,) = (directory / "run/assessment-attempts").glob("*.json")
    retained = receipt.read_bytes()
    monkeypatch.setattr(flow, "atomic_replace_json", original)
    answers(
        monkeypatch,
        "yes",
        "assessor",
        "yes",
        "first",
        "yes",
        "second",
        "yes",
        "third",
        "yes",
        "0",
        "complete",
    )
    assert flow.follow_up(directory, action="assess") == 0
    assert receipt.read_bytes() == retained
    assert len(run_assessment_attempts(directory / "run")) == 2


@pytest.mark.skipif(__import__("os").name == "nt", reason="PTY acceptance uses POSIX terminals")
def test_actual_terminal_fifth_criterion_typo_eof_and_exact_resume(tmp_path):
    import os
    import pty
    import select
    import shutil
    import subprocess
    import sys
    import time

    from scopebench.handoffs.cli import replay_report
    from scopebench.handoffs.study import default_study_dir, freeze_study

    study = tmp_path / "five-criterion-study"
    shutil.copytree(default_study_dir(), study)
    cases = read_json(study / "cases.json")
    selected = next(row for row in cases["cases"] if row["case_id"] == "clamp_correct")
    selected["acceptance_criteria"] += ["Fourth authored criterion.", "Fifth authored criterion."]
    (study / "cases.json").write_text(json.dumps(cases))
    plan = read_json(study / "plan.json")
    plan["study_id"] = "five_criterion_terminal_fixture"
    (study / "plan.json").write_text(json.dumps(plan))
    freeze_study(study, overwrite=True, study_id="five_criterion_terminal_fixture")
    directory, _ = recorded(tmp_path, study=study)

    class Terminal:
        def __init__(self):
            self.master, slave = pty.openpty()
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "scopebench.cli",
                    "handoff",
                    "guided-assess",
                    str(directory),
                ],
                stdin=slave,
                stdout=slave,
                stderr=slave,
            )
            os.close(slave)
            self.pending = ""
            self.transcript = ""

        def expect(self, value):
            deadline = time.monotonic() + 10
            while value not in self.pending:
                assert time.monotonic() < deadline, self.transcript
                ready, _, _ = select.select([self.master], [], [], 0.1)
                if ready:
                    try:
                        raw = os.read(self.master, 65536)
                    except OSError:
                        raw = b""
                    assert raw, self.transcript
                    text = raw.decode("utf-8", errors="replace")
                    self.pending += text
                    self.transcript += text
            self.pending = self.pending.split(value, 1)[1]

        def answer(self, prompt, value):
            self.expect(prompt)
            os.write(self.master, (value + "\n").encode())

        def close(self):
            if self.process.poll() is None:
                self.process.terminate()
            self.process.wait(timeout=10)
            os.close(self.master)

    first = Terminal()
    try:
        first.answer("[y/N] ", "yes")
        first.answer("Your assessor ID: ", "assessor")
        first.answer("[y/N] ", "yes")
        for index in range(4):
            first.answer("Criterion satisfied? [yes/no/unknown] ", "yes")
            first.answer("Your finding and supporting reason: ", f"retained finding {index + 1}")
        first.answer("Criterion satisfied? [yes/no/unknown] ", "yess")
        first.expect("Choose yes, no or unknown for this criterion.")
        first.expect("Criterion satisfied? [yes/no/unknown] ")
        os.write(first.master, b"\x04")
        first.expect("Follow-up stopped.")
        assert first.process.wait(timeout=10) == 130
    finally:
        first.close()
    (interrupted,) = run_assessment_attempts(directory / "run")
    assert len(interrupted["criteria"]) == 4
    assert not run_records(directory / "run")[2]
    second = Terminal()
    try:
        second.answer("[y/N] ", "yes")
        second.answer("Your assessor ID: ", "assessor")
        second.expect("Fifth authored criterion.")
        assert "Fourth authored criterion." not in second.transcript
        second.answer("Criterion satisfied? [yes/no/unknown] ", "yes")
        second.answer("Your finding and supporting reason: ", "fifth checked")
        second.answer("[y/N] ", "maybe")
        second.answer("[y/N] ", "yes")
        second.answer("Number of material errors you found (including zero): ", "zero")
        second.answer("Number of material errors you found (including zero): ", "0")
        second.answer("Overall judgment and rationale: ", "all five checked")
        second.expect("Assessment saved at ")
        assert second.process.wait(timeout=10) == 0
    finally:
        second.close()
    (judgment,) = run_records(directory / "run")[2]
    assert len(judgment["criteria"]) == 5
    assert judgment["criteria"][0]["rationale"] == "retained finding 1"
    attempts = run_assessment_attempts(directory / "run")
    assert len(attempts) == 2 and len({row["attempt_id"] for row in attempts}) == 1
    saved = [
        directory / "report",
        *(path.parent for path in directory.glob("reports/*/report.json")),
    ]
    assert all(
        replay_report(path)["schema_version"] == "scopebench.handoff.report.v5" for path in saved
    )


def test_export_retains_unfinished_attempt_and_requires_its_assessor_permission(
    tmp_path, monkeypatch
):
    from scopebench.handoffs.cli import replay_report
    from scopebench.handoffs.record import publish_report
    from scopebench.handoffs.workflow import export_evidence

    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "retained partial finding", "cancel")
    assert flow.follow_up(directory, action="assess") == 0
    report = publish_report(directory)
    before = (report / "inputs/assessment_attempts.json").read_bytes()
    consent = {
        "schema_version": "scopebench.handoff.permission.v1",
        "publication_authorized": True,
        "participant_ids": ["reviewer"],
        "include_interactions": True,
        "include_artifacts": True,
        "include_judgments": True,
        "include_study_material": True,
        "include_collection_plan": True,
        "collection_closed": True,
        "authorization_reference": "synthetic test authorization",
    }
    permission = tmp_path / "permission.json"
    permission.write_text(json.dumps(consent))
    out = tmp_path / "permitted-evidence"
    with pytest.raises(ValueError, match="permission participant roster"):
        export_evidence(report, directory, permission, out)
    assert not out.exists()
    consent["participant_ids"].append("assessor")
    permission.write_text(json.dumps(consent))
    export_evidence(report, directory, permission, out)
    assert (out / "report/inputs/assessment_attempts.json").read_bytes() == before
    result = replay_report(out / "report")
    assert result["conditions"][0]["incomplete_assessment_attempts"] == 1
    assert not read_json(out / "report/inputs/verifications.json")
    assert (report / "inputs/assessment_attempts.json").read_bytes() == before


def test_committed_criterion_file_recovers_after_lost_draft_index_update(tmp_path, monkeypatch):
    directory, _ = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    original = flow.atomic_replace_json

    def lose_finding_index(path, value):
        if value.get("finding_files"):
            raise OSError("synthetic lost finding index")
        original(path, value)

    monkeypatch.setattr(flow, "atomic_replace_json", lose_finding_index)
    answers(monkeypatch, "yes", "assessor", "yes", "yes", "committed first finding")
    with pytest.raises(OSError, match="synthetic lost finding index"):
        flow.follow_up(directory, action="assess")
    (finding,) = directory.glob("assessments/*/finding-1.json")
    before = finding.read_bytes()
    monkeypatch.setattr(flow, "atomic_replace_json", original)
    answers(monkeypatch, "yes", "assessor", "yes", "second", "yes", "third", "yes", "0", "complete")
    assert flow.follow_up(directory, action="assess") == 0
    assert finding.read_bytes() == before
    (judgment,) = run_records(directory / "run")[2]
    assert judgment["criteria"][0]["rationale"] == "committed first finding"


def browser_flow(tmp_path, monkeypatch, *, action="choose"):
    from fastapi.testclient import TestClient
    from scopebench.handoffs.assessment_browser import create_app

    directory, recorder = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    app = create_app(directory, action=action)
    client = TestClient(app, base_url="http://127.0.0.1:8001")
    client.headers.update(
        {"x-scopebench-token": app.state.token, "Origin": "http://127.0.0.1:8001"}
    )
    return directory, recorder, app, client


def browser_state(client, actor="page-a"):
    return client.get("/api/state", params={"client_id": actor}).json()


def browser_send(client, action, actor="page-a", **values):
    from uuid import uuid4

    state = browser_state(client, actor)
    return client.post(
        "/api/action",
        json={
            "action": action,
            "operation_id": uuid4().hex,
            "client_id": actor,
            "expected_revision": state["revision"],
            **values,
        },
    )


def browser_wait(client, *, actor="page-a", done=False):
    import time

    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        state = browser_state(client, actor)
        if not state["running"] if done else state["prompt"] is not None:
            return state
        time.sleep(0.01)
    pytest.fail("browser flow did not reach its saved prompt")


def browser_answer(client, value):
    state = browser_wait(client)
    response = browser_send(client, "answer", answer=value, prompt_id=state["prompt"]["id"])
    assert response.status_code == 200, response.text
    # The next prompt must have a different identity, including local re-prompts.
    import time

    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        current = browser_state(client)
        if not current["running"] or (
            current["prompt"] and current["prompt"]["id"] != state["prompt"]["id"]
        ):
            return current
        time.sleep(0.01)
    pytest.fail("browser did not consume the confirmed answer")


def test_browser_assessment_preserves_domain_judgment_and_explicit_start(tmp_path, monkeypatch):
    directory, recorder, app, client = browser_flow(tmp_path, monkeypatch, action="assess")
    before = recorder.path.read_bytes()
    try:
        assert client.get("/").status_code == 200
        assert browser_state(client)["status"] == "ready"
        assert not list(directory.glob("assessments/*"))
        assert recorder.path.read_bytes() == before
        assert browser_send(client, "attach").status_code == 200
        assert browser_send(client, "begin", mode="assess").status_code == 200
        script = assessment_answers()
        for value in script[:3]:
            browser_answer(client, value)
        for offset in range(3, 9, 2):
            browser_answer(
                client, json.dumps({"choice": script[offset], "rationale": script[offset + 1]})
            )
        review = browser_state(client)["review"]
        assert len(review) == 3 and review[0]["rationale"] == "criterion one checked"
        assert review[0]["requirement"]
        for value in script[9:]:
            browser_answer(client, value)
        final = browser_wait(client, done=True)
        assert final["result"] == 0
        checks = run_records(directory / "run")[2]
        assert len(checks) == 1
        assert checks[0]["accepted"] and checks[0]["independence_declared"]
        assert checks[0]["submission_id"] == recorder.snapshot()["submission_id"]
        assert recorder.path.read_bytes() == before
        assert len(run_assessment_attempts(directory / "run")) == 1
    finally:
        app.state.interaction.stop()
        client.close()


def test_browser_followup_retries_same_prompt_and_denies_another_page(tmp_path, monkeypatch):
    from uuid import uuid4

    directory, recorder, app, client = browser_flow(tmp_path, monkeypatch)
    try:
        assert (
            client.post("/api/action", json={}, headers={"x-scopebench-token": "wrong"}).status_code
            == 403
        )
        assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
        assert (
            client.get("/api/state", headers={"Origin": "https://evil.example"}).status_code == 403
        )
        assert (
            client.post("/api/action", content='{"action":"begin","action":"answer"}').status_code
            == 400
        )
        assert browser_send(client, "attach").status_code == 200
        assert browser_send(client, "begin", mode="assess").status_code == 200
        state = browser_wait(client)
        body = {
            "action": "answer",
            "answer": "yes",
            "prompt_id": state["prompt"]["id"],
            "client_id": "page-a",
            "expected_revision": state["revision"],
            "operation_id": uuid4().hex,
        }
        assert client.post("/api/action", json=body).status_code == 200
        assert client.post("/api/action", json=body).status_code == 200
        assert browser_wait(client)["prompt"]["text"] == "Your assessor ID: "
        contact = app.state.interaction.contact
        browser_state(client, "page-b")
        assert app.state.interaction.contact == contact
        assert (
            browser_send(
                client, "answer", actor="page-b", answer="assessor", prompt_id=state["prompt"]["id"]
            ).status_code
            == 409
        )
        assert browser_send(client, "attach", actor="page-b", takeover=True).status_code == 200
        # An old retry cannot reclaim the new writer or answer the next prompt.
        assert client.post("/api/action", json=body).status_code == 409
        assert browser_wait(client, actor="page-b", done=True)["interrupted"]
        assert run_records(directory / "run")[2] == []
    finally:
        app.state.interaction.stop()
        client.close()


def test_browser_audit_contact_loss_keeps_findings_and_unknown_gap(tmp_path, monkeypatch):
    directory, recorder, app, client = browser_flow(tmp_path, monkeypatch, action="assess")
    try:
        browser_send(client, "attach")
        browser_send(client, "begin", mode="assess")
        for value in [
            "yes",
            "assessor",
            "yes",
            json.dumps({"choice": "yes", "rationale": "criterion one retained"}),
        ]:
            browser_answer(client, value)
        state = browser_wait(client)
        assert state["prompt"]["text"] == "Criterion satisfied? [yes/no/unknown] "
        with app.state.interaction.condition:
            app.state.interaction.contact -= 16
        final = browser_wait(client, done=True)
        assert final["interrupted"]
        (attempt,) = run_assessment_attempts(directory / "run")
        assert attempt["status"] == "interrupted"
        assert attempt["criteria"][0]["rationale"] == "criterion one retained"
        assert attempt["assessment_seconds_lower_bound"] < 3
        draft = read_json(next(directory.glob("assessments/*/draft.json")))
        assert draft["status"] == "paused"
        assert draft["active_segment"] is None
        assert run_records(directory / "run")[2] == []
    finally:
        app.state.interaction.stop()
        client.close()


@pytest.mark.parametrize("execution_answer", ["no", "cancel"])
def test_browser_verification_times_inspection_even_without_execution(
    tmp_path, monkeypatch, execution_answer
):
    publish = flow._publish
    directory, recorder, app, client = browser_flow(tmp_path, monkeypatch)
    monkeypatch.setattr(flow, "_publish", publish)
    original = recorder.snapshot()["submissions"][0]
    try:
        browser_send(client, "attach")
        browser_send(client, "begin", mode="verify")
        first = browser_wait(client)
        assert first["prompt"]["text"] == "Your planned operator ID for this verification: "
        assert not any("def clamp" in m for m in first["messages"])
        assert not recorder.snapshot()["active"]
        consent = browser_answer(client, "reviewer")
        assert consent["prompt"]["text"].startswith("Run these checks")
        assert any("def clamp" in m for m in consent["messages"])
        active = recorder.snapshot()["active"]
        assert len(active) == 1 and active[0]["activity"] == "verification"
        browser_answer(client, execution_answer)
        done = browser_wait(client, done=True)
        assert done["result"] == 0 and done["has_report"]
        assert not recorder.snapshot()["active"]
        assert recorder.snapshot()["submissions"] == [original]
        assert run_records(directory / "run")[2] == []
        assert any(i["activity"] == "verification" for i in recorder.snapshot()["intervals"])
        assert client.get("/result", params={"client_id": "page-a"}).status_code == 200
    finally:
        app.state.interaction.stop()
        client.close()


def test_browser_verified_submission_retains_inspection_and_signoff_work(tmp_path, monkeypatch):
    directory, recorder, app, client = browser_flow(tmp_path, monkeypatch)
    original = recorder.snapshot()["submission_id"]
    try:
        browser_send(client, "attach")
        browser_send(client, "begin", mode="verify")
        for value in ["reviewer", "yes", "yes"]:
            browser_answer(client, value)
        assert browser_wait(client, done=True)["result"] == 0
        state = recorder.snapshot()
        assert len(state["submissions"]) == 2
        assert state["submissions"][0]["submission_id"] == original
        assert not state["active"]
        assert len([r for r in state["intervals"] if r["activity"] == "verification"]) == 1
        checks = run_records(directory / "run")[2]
        assert len(checks) == 2 and all(r["accepted"] for r in checks)
        assert {r["submission_id"] for r in checks} == {original, state["submission_id"]}
    finally:
        app.state.interaction.stop()
        client.close()


def test_followup_choice_survives_polls_and_preserves_general_permissions(tmp_path, monkeypatch):
    directory, _, app, client = browser_flow(tmp_path, monkeypatch)
    try:
        browser_send(client, "attach")
        browser_send(client, "begin", mode="assess")
        browser_answer(client, "no")
        assert browser_wait(client, done=True)["action"] == "assess"
        assert browser_send(client, "choose").status_code == 200
        for _ in range(5):
            state = browser_state(client)
            assert state["status"] == "ready"
            assert state["allowed_actions"] == ["verify", "assess"]
        assert browser_send(client, "begin", mode="verify").status_code == 200
        assert browser_wait(client)["prompt"]["kind"] == "identifier"
    finally:
        app.state.interaction.stop()
        client.close()


def test_assessor_only_entry_keeps_verification_unavailable(tmp_path, monkeypatch):
    _, _, app, client = browser_flow(tmp_path, monkeypatch, action="assess")
    try:
        browser_send(client, "attach")
        assert browser_state(client)["allowed_actions"] == ["assess"]
        assert browser_send(client, "begin", mode="verify").status_code == 400
    finally:
        app.state.interaction.stop()
        client.close()


def test_nonowning_page_cannot_read_private_assessor_work(tmp_path, monkeypatch):
    _, _, app, client = browser_flow(tmp_path, monkeypatch, action="assess")
    try:
        browser_send(client, "attach")
        browser_send(client, "begin", mode="assess")
        for value in ["yes", "assessor", "yes"]:
            browser_answer(client, value)
        state = browser_wait(client)
        assert state["prompt"]["kind"] == "finding"
        assert state["messages"]
        other = browser_state(client, "page-b")
        assert other["messages"] == [] and other["prompt"] is None
        assert other["result"] is None and not other["has_report"]
        assert client.get("/result", params={"client_id": "page-b"}).status_code == 409
    finally:
        app.state.interaction.stop()
        client.close()


def test_pause_restores_unsubmitted_reason_without_publishing_a_finding(tmp_path, monkeypatch):
    directory, _, app, client = browser_flow(tmp_path, monkeypatch, action="assess")
    try:
        browser_send(client, "attach")
        browser_send(client, "begin", mode="assess")
        for value in ["yes", "assessor", "yes"]:
            browser_answer(client, value)
        state = browser_wait(client)
        response = browser_send(
            client,
            "answer",
            answer="cancel",
            prompt_id=state["prompt"]["id"],
            draft={"text": "unfinished private reasoning", "choice": "unknown"},
        )
        assert response.status_code == 200
        browser_wait(client, done=True)
        assert not list(directory.glob("assessments/*/finding-*.json"))
        assert not run_records(directory / "run")[2]
        browser_send(client, "choose")
        browser_send(client, "begin", mode="assess")
        for value in ["yes", "assessor"]:
            browser_answer(client, value)
        resumed = browser_wait(client)
        assert resumed["prompt"]["draft"]["text"] == "unfinished private reasoning"
        assert resumed["prompt"]["draft"]["choice"] == "unknown"
        assert resumed["prompt"]["progress"] == {"current": 1, "total": 3}
        browser_answer(client, json.dumps({"choice": "yes", "rationale": "completed review"}))
        assert not (directory / "work/followup-input.json").exists()
        finding = read_json(next(directory.glob("assessments/*/finding-1.json")))
        assert finding["rationale"] == "completed review"
    finally:
        app.state.interaction.stop()
        client.close()


def test_terminal_inspection_uses_same_active_boundary_as_browser(tmp_path, monkeypatch, capsys):
    directory, recorder = recorded(tmp_path)
    monkeypatch.setattr(flow, "_publish", lambda _: None)
    entered = []

    def reply(prompt):
        entered.append(prompt)
        output = capsys.readouterr().out
        if len(entered) == 1:
            assert "def clamp" not in output
            assert not recorder.snapshot()["active"]
            return "yes"
        if len(entered) == 2:
            assert "def clamp" not in output
            return "reviewer"
        assert "def clamp" in output
        assert recorder.snapshot()["active"][0]["activity"] == "verification"
        return "no"

    monkeypatch.setattr("builtins.input", reply)
    assert flow.follow_up(directory, action="verify") == 0
    assert len(entered) == 3
    assert not recorder.snapshot()["active"]
    assert run_records(directory / "run")[2] == []
    assert any(i["activity"] == "verification" for i in recorder.snapshot()["intervals"])


def test_packet_exposes_only_blinded_clarification_before_submission(tmp_path):
    from scopebench.handoffs.workflow import assessor_packet

    directory, recorder = recorded(tmp_path)
    assignment, session, artifact, first, _ = flow._context(directory)
    recorder.reopen("reviewer", "record an unresolved policy question")
    recorder.start("reviewer", "clarification")
    recorder.question("reviewer", "Which maximum did the owner select?")
    recorder.pause("reviewer")
    recorder.submit("unresolved", first["artifact_hash"], reason="owner unavailable")
    assignment, session, artifact, last, _ = flow._context(directory)
    earlier = assessor_packet(
        assignment, session, artifact, tmp_path / "early", submission_id=first["submission_id"]
    )
    packet = assessor_packet(
        assignment, session, artifact, tmp_path / "later", submission_id=last["submission_id"]
    )
    assert earlier["clarifications"] == []
    assert packet["schema_version"] == "scopebench.handoff.assessor_packet.v2"
    assert packet["clarifications"] == [
        {"question": "Which maximum did the owner select?", "answer": None, "respondent_role": None}
    ]
    assert not any(
        key in packet["clarifications"][0] for key in ["actor_id", "reviewer_id", "condition_id"]
    )
