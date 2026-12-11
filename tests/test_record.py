"""A person's opt-in and saved evidence through the terminal entry point."""

import http.client
import json
import re
import signal
import stat
import subprocess
import sys
import time

import pytest

from scopebench.cli import main
from scopebench.handoffs.cli import replay_report
from scopebench.handoffs.workflow import load_run


@pytest.mark.parametrize("answers", [("",), ("yes", ""), ("no",)])
def test_cancel_recording_before_creating_output(tmp_path, monkeypatch, answers):
    responses = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    parent = tmp_path / "real recordings"
    assert main(["handoff", "record", "--out", str(parent)]) == 0
    assert not parent.exists()


def test_record_serves_actual_workspace_and_captures_report_on_stop(tmp_path):
    parent = tmp_path / "real recordings"
    logfile = tmp_path / "terminal.log"
    with logfile.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "scopebench.cli",
                "handoff",
                "record",
                "--no-open",
                "--out",
                str(parent),
            ],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            process.stdin.write("yes\nsynthetic-tester\n")
            process.stdin.close()
            deadline = time.monotonic() + 8
            port = None
            while time.monotonic() < deadline and process.poll() is None:
                match = re.search(
                    r"Open your review at http://127\.0\.0\.1:(\d+)/", logfile.read_text()
                )
                if match:
                    port = int(match.group(1))
                    break
                time.sleep(0.03)
            assert port, logfile.read_text()
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                connection.request("GET", "/")
                page = connection.getresponse().read().decode()
                token = re.search(r"const token = '([^']+)';", page).group(1)
                for action in (
                    {"action": "start", "actor_id": "synthetic-tester", "activity": "review"},
                    {"action": "pause", "actor_id": "synthetic-tester"},
                    {"action": "submit", "status": "unresolved", "reason": "software test"},
                ):
                    connection.request(
                        "POST",
                        "/api/action",
                        json.dumps(action),
                        {"Content-Type": "application/json", "x-scopebench-token": token},
                    )
                    response = connection.getresponse()
                    assert response.status == 200, response.read()
                    response.read()
            finally:
                connection.close()
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=8) == 0, logfile.read_text()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    (directory,) = parent.iterdir()
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert "Operational work recorded so far" in logfile.read_text()
    run = load_run(directory / "run")
    (assignment,) = run["assignments"]
    assert assignment["work_scope_declared"] is False
    assert assignment["participant_id"] == "synthetic-tester"
    assert run["plan"]["local_recording_requested_by"] == "synthetic-tester"
    report = replay_report(directory / "report")
    assert report["evidence_kind"] == "observed"
    assert report["conditions"][0]["unresolved"] == 1
    assert report["conditions"][0]["total_active_human_minutes"] is None
    assert not list((directory / "run/checks").iterdir())
    assert (directory / "NEXT_STEPS.md").is_file()


def test_planned_recording_resumes_same_assignment_and_keeps_each_snapshot(tmp_path, monkeypatch):
    from scopebench.handoffs import record
    from scopebench.handoffs.web import checkpoint_artifact, create_app

    parent = tmp_path / "planned records"
    plan = tmp_path / "plan.json"
    value = {
        "participants": [
            {"actor_id": "r17", "role": "reviewer"},
            {"actor_id": "a7", "role": "preparer"},
        ],
        "work_scope_declared": True,
        "work_requirements": [
            {"actor_id": "r17", "activity": "review"},
            {"actor_id": "r17", "activity": "repair"},
            {"actor_id": "a7", "activity": "preparation"},
        ],
        "pilot": {"timing_reference": "actual reference supplied separately"},
    }
    plan.write_text(json.dumps(value))
    answers = iter(["yes", "r17"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    calls = []

    def serve(assignment_path, **kwargs):
        app = create_app(assignment_path)
        recorder = app.state.recorder
        assignment = json.loads(assignment_path.read_text())
        calls.append(assignment["assignment_id"])
        if len(calls) == 1:
            recorder.start("r17", "review", at=100)
            recorder.pause("r17", at=110)
            recorder.declare_coverage("r17", "review", "recorded", "review observed", at=111)
            artifact = checkpoint_artifact(assignment_path, assignment)
            recorder.submit("unresolved", artifact_hash=artifact, reason="repair remains", at=112)
        else:
            recorder.reopen("r17", "continue the same assigned review", at=120)
            recorder.start("a7", "preparation", at=121)
            recorder.pause("a7", at=125)
            recorder.declare_coverage(
                "a7", "preparation", "recorded", "preparation observed", at=126
            )
            recorder.start("r17", "repair", at=130)
            (assignment_path.parent / "workspace/solution.py").write_text(
                "def paginate(items, page, page_size):\n"
                "    if page < 1 or page_size < 1:\n"
                "        raise ValueError('positive page and size required')\n"
                "    start = (page - 1) * page_size\n"
                "    return items[start:start + page_size]\n"
            )
            recorder.pause("r17", at=136)
            recorder.declare_coverage("r17", "repair", "recorded", "repair observed", at=137)
            artifact = checkpoint_artifact(assignment_path, assignment)
            recorder.submit(
                "resolved", artifact_hash=artifact, reason="ready for assessment", at=140
            )
        return recorder

    monkeypatch.setattr(record, "serve_review", serve)
    assert record.record(parent, open_browser=False, plan=plan) == 0
    (directory,) = parent.iterdir()
    run = load_run(directory / "run")
    assert run["plan"]["pilot"] == value["pilot"]
    first = replay_report(directory / "report")
    assert first["conditions"][0]["total_active_human_minutes"] is None
    old_bytes = {
        p.relative_to(directory / "report"): p.read_bytes()
        for p in (directory / "report").rglob("*")
        if p.is_file()
    }
    assert record.record(parent, resume=directory, open_browser=False, plan=plan) == 0
    assert calls[0] == calls[1]
    assert old_bytes == {
        p.relative_to(directory / "report"): p.read_bytes()
        for p in (directory / "report").rglob("*")
        if p.is_file()
    }
    (updated,) = [p for p in (directory / "reports").glob("report-*") if p.is_dir()]
    current = replay_report(updated)
    assert current["conditions"][0]["retained_submissions"] == 2
    assert current["conditions"][0]["total_active_human_minutes"] == pytest.approx(20 / 60)
    assert current["conditions"][0]["verified_completions"] == 0
    assert updated.with_name(updated.name + "-summary.html").is_file()


def test_mismatched_resume_options_fail_before_writing(tmp_path, monkeypatch, capsys):
    from scopebench.handoffs import record
    from scopebench.handoffs.web import create_app

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    answers = iter(["yes", "r17"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(
        record, "serve_review", lambda assignment, **kwargs: create_app(assignment).state.recorder
    )
    assert record.record(tmp_path / "records", open_browser=False) == 0
    output = capsys.readouterr().out
    assert "Resume the recorded work:" in output
    assert "Continue checks or assessment:" not in output
    (directory,) = (tmp_path / "records").iterdir()
    original = {
        p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    }
    with pytest.raises(ValueError, match="case_id differs"):
        record.record(tmp_path, resume=directory, case_id="clamp_correct", open_browser=False)
    assert original == {
        p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    }


def test_guided_plan_is_explicit_and_plan_errors_create_no_recording(tmp_path, monkeypatch):
    from scopebench.handoffs import record
    from scopebench.handoffs.web import create_app

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    answers = iter(["yes", "r17", "yes", "review", "a7", "preparer", "preparation", "", "yes"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(
        record, "serve_review", lambda assignment, **kwargs: create_app(assignment).state.recorder
    )
    assert record.record(tmp_path / "guided", open_browser=False) == 0
    (directory,) = (tmp_path / "guided").iterdir()
    assignment = load_run(directory / "run")["assignments"][0]
    assert assignment["work_scope_declared"] is True
    assert assignment["participants"] == [
        {"actor_id": "r17", "role": "reviewer"},
        {"actor_id": "a7", "role": "preparer"},
    ]
    assert (
        replay_report(directory / "report")["conditions"][0]["total_active_human_minutes"] is None
    )
    invalid = tmp_path / "bad-plan.json"
    invalid.write_text(
        json.dumps({"participants": [], "work_scope_declared": True, "work_requirements": []})
    )
    answers = iter(["yes", "r17"])
    with pytest.raises(ValueError, match="actual participants"):
        record.record(tmp_path / "invalid", open_browser=False, plan=invalid)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("choice", ["p", "r", ""])
def test_shutdown_requires_explicit_pause_or_recovery(tmp_path, monkeypatch, choice):
    from scopebench.handoffs import record
    from scopebench.handoffs.recorder import Recorder
    from scopebench.handoffs.study import prepare_assignment

    work = tmp_path / "work"
    assignment = prepare_assignment(None, "clamp_correct", "ordinary", "r17", work)
    recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
    recorder.start("r17", "review")
    recorder.heartbeat("r17")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: choice)
    record._close_active(recorder)
    state = recorder.snapshot()
    assert bool(state["active"]) is (choice == "")
    assert state["timing_complete"] is False
    if choice == "r":
        assert state["intervals"][0]["recovered"] is True
    if choice == "p":
        assert state["intervals"][0]["recovered"] is False
