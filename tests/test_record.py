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
    assert (
        main(
            [
                "handoff",
                "record",
                "--out",
                str(parent),
                "--case",
                "clamp_correct",
                "--condition",
                "ordinary",
            ]
        )
        == 0
    )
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
                "--case",
                "clamp_correct",
                "--condition",
                "ordinary",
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
                token = re.search(r"\btoken\s*=\s*['\"]([A-Za-z0-9_-]+)['\"]", page).group(1)
                revision = 0
                for index, action in enumerate(
                    (
                        {"action": "attach"},
                        {"action": "start", "actor_id": "synthetic-tester", "activity": "review"},
                        {"action": "pause", "actor_id": "synthetic-tester"},
                        {"action": "submit", "status": "unresolved", "reason": "software test"},
                    )
                ):
                    action.update(
                        client_id="synthetic-browser",
                        operation_id=f"operation-{index}",
                        expected_revision=revision,
                    )
                    connection.request(
                        "POST",
                        "/api/action",
                        json.dumps(action),
                        {"Content-Type": "application/json", "x-scopebench-token": token},
                    )
                    response = connection.getresponse()
                    assert response.status == 200, response.read()
                    state = json.loads(response.read())
                    revision = state["session"]["revision"]
                    assert str(parent) in state["recording_directory"]
                    assert state["recording_directory"] in state["next_commands"]["finish"]
            finally:
                connection.close()
            from pathlib import Path
            from scopebench.handoffs.workspace import LocalWorkspaces

            running = Path(state["recording_directory"])
            launcher = LocalWorkspaces(parent)
            assert launcher.start("record", directory=running)["url"] == f"http://127.0.0.1:{port}/"
            assert not launcher.children  # Reuse the sole live console instead of another writer.
            launcher.close()
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=8) == 0, logfile.read_text()
            assert not (running / "active-console.json").exists()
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
    answers = iter(
        ["yes", "r17", "yes", "review", "a7", "preparer", "preparation", "", "yes", "start"]
    )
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


def test_guided_plan_corrects_each_field_and_retains_private_draft(tmp_path, monkeypatch, capsys):
    from scopebench.handoffs import record

    draft = tmp_path / "drafts/reviewer.json"
    answers = iter(
        ["review", "bad id", "reviewer", "a7", "", "respondent", "wrong-stage", "response", "save"]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert record._guided_plan("reviewer", draft, {"case_id": "synthetic"}) is None
    value = json.loads(draft.read_text())
    assert value["participants"] == [
        {"actor_id": "reviewer", "role": "reviewer"},
        {"actor_id": "a7", "role": "respondent"},
    ]
    assert value["work_requirements"] == [
        {"actor_id": "reviewer", "activity": "review"},
        {"actor_id": "a7", "activity": "response"},
    ]
    assert stat.S_IMODE(draft.stat().st_mode) == 0o600
    assert stat.S_IMODE(draft.parent.stat().st_mode) == 0o700
    assert not list(tmp_path.rglob("assignment.json"))
    assert "Please correct this entry" in capsys.readouterr().out
    answers = iter(["yes", "back", "repair", "", "yes", "back", "no", "start"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    plan = record._guided_plan("reviewer", draft, {"case_id": "synthetic"})
    assert plan["participants"] == value["participants"]
    assert plan["work_requirements"] == [
        {"actor_id": "reviewer", "activity": "review"},
        {"actor_id": "a7", "activity": "repair"},
    ]
    assert plan["work_scope_declared"] is False
    assert not draft.exists()


def test_interrupted_plan_reopens_and_corrupt_draft_is_not_rewritten(tmp_path, monkeypatch):
    from scopebench.handoffs import record

    draft = tmp_path / "drafts/reviewer.json"
    answers = iter(["review", "a7"])

    def interrupted(_):
        try:
            return next(answers)
        except StopIteration:
            raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)
    assert record._guided_plan("reviewer", draft) is None
    assert json.loads(draft.read_text())["pending_id"] == "a7"
    answers = iter(["yes", "respondent", "response", "", "yes", "start"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert len(record._guided_plan("reviewer", draft)["participants"]) == 2
    draft.parent.mkdir(exist_ok=True)
    draft.write_text('{"schema_version":"unknown"}')
    before = draft.read_bytes()
    with pytest.raises(ValueError, match="does not match"):
        record._guided_plan("reviewer", draft)
    assert draft.read_bytes() == before


@pytest.mark.parametrize(
    "pilot, field",
    [
        ({"timing_reference": 12}, "timing_reference"),
        ({"timing_reference": ""}, "timing_reference"),
        ({"predeclared_tolerances": {"max_missing_actor_stages": 0}}, "three predeclared"),
        ({"invented_permission": True}, "supported method fields"),
    ],
)
def test_manual_plan_rejects_malformed_pilot_structure(pilot, field):
    from scopebench.handoffs import record

    plan = {
        "participants": [{"actor_id": "r17", "role": "reviewer"}],
        "work_scope_declared": True,
        "work_requirements": [{"actor_id": "r17", "activity": "review"}],
        "pilot": pilot,
    }
    with pytest.raises(ValueError, match=field):
        record._work_plan(plan, "r17")


def test_pilot_readiness_preserves_unknown_and_human_declarations(capsys):
    from scopebench.handoffs import record

    plan = {
        "participants": [{"actor_id": "r17", "role": "reviewer"}],
        "work_scope_declared": True,
        "work_requirements": [{"actor_id": "r17", "activity": "review"}],
        "pilot": {
            "timing_reference": "actual method described separately",
            "timing_reference_permission": None,
        },
    }
    assert record._work_plan(plan, "r17") == plan
    missing = record._show_plan(plan)
    assert "timing_reference" not in missing
    assert "timing_reference_permission" in missing
    assert "operational_endpoint" in missing
    output = capsys.readouterr().out
    assert "Exploratory recording" in output
    assert "Filled fields do not authenticate consent" in output


def test_recording_commands_use_exact_paths_and_retained_report_target(tmp_path):
    import shlex
    from scopebench.handoffs import record

    directory = tmp_path / "recording with spaces"
    report = directory / "reports/later-report"
    context = record._recording_context(directory, report)
    assert context["report_directory"] == str(report)
    assert shlex.split(context["next_commands"]["resume"])[-1] == str(directory)
    assert shlex.split(context["next_commands"]["summary"])[-3:] == [
        str(report),
        "--run",
        str(directory / "run"),
    ]
    assert "Submission keeps this server running" in context["lifecycle"]


def test_pilot_planning_drafts_validate_and_export_without_recording(tmp_path):
    from fastapi.testclient import TestClient

    from scopebench.handoffs.planning import (
        completed_plan,
        create_app,
        initial_worksheet,
        prepare,
    )
    from scopebench.handoffs.pilot import PILOT_TEXT_FIELDS, TOLERANCES
    from scopebench.handoffs.study import read_json

    directory = prepare(tmp_path)
    app = create_app(directory)
    client = TestClient(app, base_url="http://127.0.0.1:51312")
    headers = {"x-scopebench-token": app.state.token, "Origin": "http://127.0.0.1:51312"}
    draft = initial_worksheet()
    body = {
        "action": "save",
        "operation_id": "save-1",
        "expected_revision": 0,
        "worksheet": draft,
        "page": 2,
        "confirmed": False,
    }
    assert client.post("/api/action", json=body).status_code == 403
    assert client.get("/api/state", headers={"Host": "["}).status_code == 403
    assert (
        client.post(
            "/api/action", json=body, headers={**headers, "Origin": "https://example.com"}
        ).status_code
        == 403
    )
    saved = client.post("/api/action", json=body, headers=headers)
    assert saved.status_code == 200 and saved.json()["revision"] == 1
    assert client.post("/api/action", json=body, headers=headers).json() == saved.json()
    assert not list(directory.rglob("session.json"))
    assert not list(directory.rglob("assignment.json"))
    assert stat.S_IMODE((directory / "draft.json").stat().st_mode) == 0o600
    resumed = TestClient(create_app(prepare(tmp_path, directory)), base_url="http://127.0.0.1")
    assert resumed.get("/api/state").json()["page"] == 2
    draft.update({key: "Synthetic software test declaration" for key in PILOT_TEXT_FIELDS})
    draft.update({key: "0" for key in TOLERANCES})
    draft.update(
        task="retry_policy",
        condition="ordinary",
        source_commit="a" * 40,
        people=[
            {"id": "r17", "role": "reviewer", "work": ["review", "clarification"]},
            {"id": "o17", "role": "respondent", "work": ["response"]},
        ],
    )
    body.update(
        action="export",
        operation_id="export-1",
        expected_revision=1,
        worksheet=draft,
        page=4,
        confirmed=True,
    )
    reply = client.post("/api/action", json=body, headers=headers)
    assert reply.status_code == 200, reply.text
    receipt = reply.json()["export"]
    path = directory / "exports/export-1/plan.json"
    assert read_json(path) == completed_plan(draft, True)
    assert receipt["reviewer_id"] == "r17"
    assert "retry_policy" in receipt["command"] and str(path) in receipt["command"]
    original = path.read_bytes()
    assert client.post("/api/action", json=body, headers=headers).json()["export"] == receipt
    body["worksheet"]["operational_endpoint"] = "Changed after export"
    assert client.post("/api/action", json=body, headers=headers).status_code == 400
    assert path.read_bytes() == original
    body.update(action="save", operation_id="stale", expected_revision=0)
    assert client.post("/api/action", json=body, headers=headers).status_code == 409
    assert not list(directory.rglob("session.json"))


def test_pilot_planning_refuses_ambiguous_malformed_and_linked_drafts(tmp_path):
    from fastapi.testclient import TestClient

    from scopebench.handoffs.planning import completed_plan, create_app, initial_worksheet, prepare

    directory = prepare(tmp_path)
    app = create_app(directory)
    client = TestClient(app, base_url="http://127.0.0.1")
    headers = {"x-scopebench-token": app.state.token}
    original = (directory / "draft.json").read_bytes()
    for raw in [b'{"action":"save","action":"export"}', b'{"n":NaN}', b"[" * 2000, b"x" * 131073]:
        assert client.post("/api/action", content=raw, headers=headers).status_code == 400
    body = {
        "action": "save",
        "operation_id": "../escaped",
        "expected_revision": 0,
        "worksheet": initial_worksheet(),
        "page": 0,
        "confirmed": False,
    }
    assert client.post("/api/action", json=body, headers=headers).status_code == 400
    body.update(operation_id="invalid")
    body["worksheet"]["people"][0]["work"] = ["review", "review"]
    assert client.post("/api/action", json=body, headers=headers).status_code == 400
    assert (directory / "draft.json").read_bytes() == original
    with pytest.raises(ValueError, match="confirm"):
        completed_plan(initial_worksheet(), False)
    alias = tmp_path / "linked"
    alias.symlink_to(directory, target_is_directory=True)
    with pytest.raises(ValueError, match="original"):
        prepare(tmp_path, alias)
    path = directory / "draft.json"
    path.write_text('{"schema_version":"unknown"}')
    with pytest.raises(ValueError, match="Unsupported"):
        prepare(tmp_path, directory)
    assert path.read_text() == '{"schema_version":"unknown"}'


def test_pilot_planning_real_tcp_launch_and_saved_resume(tmp_path):
    logfile = tmp_path / "planner.log"

    def launch(args):
        log = logfile.open("w")
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "scopebench.cli", "handoff", "plan", "--no-open", *args],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and process.poll() is None:
            match = re.search(
                r"Open your pilot planner: http://127\.0\.0\.1:(\d+)/", logfile.read_text()
            )
            if match:
                return process, log, int(match.group(1))
            time.sleep(0.02)
        process.terminate()
        process.wait(timeout=5)
        log.close()
        pytest.fail(logfile.read_text())

    process, log, port = launch(["--out", str(tmp_path / "plans")])
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/")
        html = conn.getresponse().read().decode()
        token = re.search(r"\btoken\s*=\s*['\"]([A-Za-z0-9_-]+)['\"]", html).group(1)
        conn.request("GET", "/api/state")
        saved = json.loads(conn.getresponse().read())
        directory = saved["directory"]
        saved["worksheet"]["workflow"] = "Real TCP synthetic persistence check"
        body = {
            "action": "save",
            "operation_id": "tcp-save",
            "expected_revision": 0,
            "worksheet": saved["worksheet"],
            "page": 1,
            "confirmed": False,
        }
        conn.request("POST", "/api/action", json.dumps(body), {"x-scopebench-token": token})
        response = conn.getresponse()
        assert response.status == 200
        response.read()
        conn.close()
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=5)
        log.close()
    process, log, port = launch(["--resume", directory])
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/api/state")
        resumed = json.loads(conn.getresponse().read())
        conn.close()
        assert resumed["worksheet"]["workflow"] == "Real TCP synthetic persistence check"
        assert resumed["page"] == 1
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=5)
        log.close()


def _bound_pilot_plan():
    from scopebench.handoffs.planning import completed_plan, initial_worksheet
    from scopebench.handoffs.pilot import PILOT_TEXT_FIELDS, TOLERANCES

    worksheet = initial_worksheet()
    worksheet.update({key: "Synthetic test reference" for key in PILOT_TEXT_FIELDS})
    worksheet.update({key: "2" for key in TOLERANCES})
    worksheet.update(
        task="retry_clean",
        condition="ordinary",
        source_commit="a" * 40,
        people=[{"id": "r17", "role": "reviewer", "work": ["review"]}],
    )
    return completed_plan(worksheet, True)


def test_bound_plan_infers_selection_and_reviewer_without_retyping(tmp_path, monkeypatch):
    from scopebench.handoffs import record
    from scopebench.handoffs.study import read_json

    value = _bound_pilot_plan()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(value))
    monkeypatch.setattr(
        record, "provenance", lambda: {"source_commit": "a" * 40, "source_dirty": False}
    )
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("A confirmed bound launch must not prompt again")
    )
    directory = record._new_recording(
        tmp_path / "records", None, None, None, path, confirmed_plan=True
    )
    assignment = read_json(directory / "work/assignment.json")
    assert (assignment["case_id"], assignment["condition_id"], assignment["participant_id"]) == (
        "retry_clean",
        "ordinary",
        "r17",
    )
    assert load_run(directory / "run")["plan"]["selection"] == value["selection"]
    # A bound pilot resumes only under its reviewed source. Old evidence is unchanged.
    original_run = {
        p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    }
    monkeypatch.setattr(
        record, "provenance", lambda: {"source_commit": "b" * 40, "source_dirty": False}
    )
    with pytest.raises(ValueError, match="reviewed source"):
        record._resume_recording(directory, None, None, None, path)
    assert {
        p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    } == original_run
    monkeypatch.setattr(
        record, "provenance", lambda: {"source_commit": "a" * 40, "source_dirty": False}
    )
    assert record._resume_recording(directory, None, None, None, path) == directory


@pytest.mark.parametrize(
    "change", ["case", "condition", "study", "source", "dirty", "reviewer", "legacy"]
)
def test_bound_launch_refuses_drift_before_creating_records(tmp_path, monkeypatch, change):
    from scopebench.handoffs import record
    from scopebench.handoffs.study import default_study_dir

    value = _bound_pilot_plan()
    kwargs = {}
    actual = {"source_commit": "a" * 40, "source_dirty": False}
    if change == "case":
        kwargs["case_id"] = "retry_policy"
    elif change == "condition":
        kwargs["condition_id"] = "evidence"
    elif change == "study":
        kwargs["study"] = default_study_dir()
    elif change == "source":
        actual["source_commit"] = "b" * 40
    elif change == "dirty":
        actual["source_dirty"] = True
    elif change == "reviewer":
        value["selection"]["reviewer_id"] = "another-person"
    else:
        value.pop("selection")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(value))
    monkeypatch.setattr(record, "provenance", lambda: actual)
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("Invalid launch must be refused before prompting")
    )
    with pytest.raises(ValueError):
        record._new_recording(
            tmp_path / "records",
            kwargs.get("study"),
            kwargs.get("case_id"),
            kwargs.get("condition_id"),
            path,
            confirmed_plan=True,
        )
    assert not (tmp_path / "records").exists()


def test_policy_task_requires_actual_planned_owner_even_outside_planner(tmp_path, monkeypatch):
    from scopebench.handoffs import record
    from scopebench.handoffs.study import default_study_dir

    value = _bound_pilot_plan()
    value["selection"]["case_id"] = "retry_policy"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(value))
    monkeypatch.setattr(
        record, "provenance", lambda: {"source_commit": "a" * 40, "source_dirty": False}
    )
    with pytest.raises(ValueError, match="separate policy owner"):
        record._new_recording(
            tmp_path / "records",
            default_study_dir().with_name("software_handoff_pilot_v2"),
            None,
            None,
            path,
            confirmed_plan=True,
        )
    assert not (tmp_path / "records").exists()


def test_acknowledged_unknown_has_an_honest_continuation():
    from scopebench.handoffs.web import _next_action

    saved = {
        "active": [],
        "status": "unresolved",
        "work_coverage": [
            {
                "actor_id": "r17",
                "activity": "review",
                "coverage": "unknown",
                "declaration_event_id": "known-unknown",
            }
        ],
    }
    context = {"next_commands": {"finish": "the-bound-finish-command"}}
    assert _next_action(saved, "current", False, context)["target"] == "next-steps"
    saved["work_coverage"][0]["declaration_event_id"] = None
    assert _next_action(saved, "current", False, context)["target"] == "coverage-status"


def test_planner_launch_uses_immutable_export_and_requires_reviewer_choice(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from scopebench.handoffs.planning import create_app, prepare
    from scopebench.handoffs.storage import atomic_new_json

    directory = prepare(tmp_path)
    export = directory / "exports/test-export"
    export.mkdir(parents=True)
    import hashlib
    from datetime import datetime, timezone
    from scopebench.handoffs.planning import (
        EXPORT_SCHEMA,
        _worksheet_hash,
        completed_plan,
        initial_worksheet,
    )
    from scopebench.handoffs.pilot import PILOT_TEXT_FIELDS, TOLERANCES
    from scopebench.handoffs.storage import encoded_json

    worksheet = initial_worksheet()
    worksheet.update({key: "Synthetic test reference" for key in PILOT_TEXT_FIELDS})
    worksheet.update({key: "2" for key in TOLERANCES})
    worksheet.update(
        task="retry_clean",
        condition="ordinary",
        source_commit="a" * 40,
        people=[{"id": "r17", "role": "reviewer", "work": ["review"]}],
    )
    value = completed_plan(worksheet, True)
    atomic_new_json(export / "plan.json", value)
    atomic_new_json(export / "worksheet.json", worksheet)
    atomic_new_json(
        export / "receipt.json",
        {
            "schema_version": EXPORT_SCHEMA,
            "plan_sha256": hashlib.sha256(encoded_json(value)).hexdigest(),
            "worksheet_sha256": _worksheet_hash(worksheet),
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "operation": {"id": "test-export", "sha256": "b" * 64},
            "reviewer_id": "r17",
            "path": str(export / "plan.json"),
            "task": "retry_clean",
            "condition": "ordinary",
            "command": "trusted test command",
        },
    )
    app = create_app(directory)
    calls = []
    from scopebench.handoffs.workspace import LocalWorkspaces

    monkeypatch.setattr(
        LocalWorkspaces,
        "start",
        lambda self, action, **kwargs: (
            calls.append((action, kwargs)) or {"url": "http://127.0.0.1:50001/", "action": action}
        ),
    )
    client = TestClient(app, base_url="http://127.0.0.1")
    body = {"export_id": "test-export", "confirmed": True}
    assert client.post("/api/launch", json=body).status_code == 403
    headers = {"x-scopebench-token": app.state.token}
    assert (
        client.post("/api/launch", json={**body, "confirmed": False}, headers=headers).status_code
        == 400
    )
    assert (
        client.post(
            "/api/launch", json={**body, "export_id": "../other"}, headers=headers
        ).status_code
        == 400
    )
    response = client.post("/api/launch", json=body, headers=headers)
    assert response.status_code == 200 and response.json()["url"] == "http://127.0.0.1:50001/"
    assert calls == [("record", {"plan": export / "plan.json"})]
    assert not list(directory.rglob("assignment.json"))


def test_bare_record_cli_opens_planning_without_selecting_an_unreviewed_task(tmp_path, monkeypatch):
    from scopebench.handoffs import cli, planning

    calls = []
    monkeypatch.setattr(planning, "plan", lambda out, **options: calls.append((out, options)) or 0)
    assert cli.main(["record", "--no-open", "--out", str(tmp_path / "record")]) == 0
    assert calls == [(tmp_path / "pilot-plans", {"open_browser": False})]
    assert not (tmp_path / "record").exists()


def _exported_planner(tmp_path):
    from fastapi.testclient import TestClient
    from scopebench.handoffs.planning import create_app, prepare, initial_worksheet
    from scopebench.handoffs.pilot import PILOT_TEXT_FIELDS, TOLERANCES

    directory = prepare(tmp_path)
    app = create_app(directory)
    client = TestClient(app, base_url="http://127.0.0.1")
    headers = {"x-scopebench-token": app.state.token}
    worksheet = initial_worksheet()
    worksheet.update({key: "Synthetic software test declaration" for key in PILOT_TEXT_FIELDS})
    worksheet.update({key: "2" for key in TOLERANCES})
    worksheet.update(
        task="retry_clean",
        condition="ordinary",
        source_commit="a" * 40,
        people=[{"id": "r17", "role": "reviewer", "work": ["review"]}],
    )
    body = {
        "action": "save",
        "operation_id": "saved-method",
        "expected_revision": 0,
        "worksheet": worksheet,
        "page": 4,
        "confirmed": False,
    }
    assert client.post("/api/action", json=body, headers=headers).status_code == 200
    body.update(
        action="export", operation_id="reviewed-version", expected_revision=1, confirmed=True
    )
    response = client.post("/api/action", json=body, headers=headers)
    assert response.status_code == 200, response.text
    return directory, app, client, headers, body, response.json()["export"]


def test_saved_planner_versions_survive_restart_and_bind_original_worksheet(tmp_path):
    from fastapi.testclient import TestClient
    from scopebench.handoffs.planning import create_app
    from scopebench.handoffs.study import read_json

    directory, app, client, headers, body, receipt = _exported_planner(tmp_path)
    original = {
        p.relative_to(directory): p.read_bytes()
        for p in (directory / "exports").rglob("*")
        if p.is_file()
    }
    restarted = create_app(directory)
    fresh = TestClient(restarted, base_url="http://127.0.0.1")
    state = fresh.get("/api/state").json()
    assert len(state["exports"]) == 1 and not state["export_errors"]
    assert state["exports"][0]["operation"]["id"] == "reviewed-version"
    assert state["exports"][0]["draft_matches"] is True
    assert state["exports"][0]["integrity_verified"] is True
    inspected = fresh.get("/api/export/reviewed-version").json()
    assert inspected["worksheet"] == body["worksheet"]
    assert inspected["export"]["plan_sha256"] == receipt["plan_sha256"]
    changed = dict(body["worksheet"], operational_endpoint="A later unreviewed endpoint")
    save = body | {
        "action": "save",
        "operation_id": "later-draft",
        "worksheet": changed,
        "confirmed": False,
    }
    result = fresh.post(
        "/api/action", json=save, headers={"x-scopebench-token": restarted.state.token}
    )
    assert result.status_code == 200, result.text
    assert result.json()["exports"][0]["draft_matches"] is False
    assert fresh.get("/api/export/reviewed-version").json()["worksheet"] == body["worksheet"]
    assert original == {
        p.relative_to(directory): p.read_bytes()
        for p in (directory / "exports").rglob("*")
        if p.is_file()
    }
    assert read_json(directory / "draft.json")["worksheet"] == changed


def test_export_catalog_and_launch_refuse_changed_plan_without_rewriting_it(tmp_path, monkeypatch):
    from scopebench.handoffs.study import read_json
    from scopebench.handoffs.workspace import LocalWorkspaces

    directory, app, client, headers, body, receipt = _exported_planner(tmp_path)
    plan_path = directory / "exports/reviewed-version/plan.json"
    value = read_json(plan_path)
    value["pilot"]["workflow"] = "Changed after the operator reviewed it"
    plan_path.write_text(json.dumps(value))
    before = plan_path.read_bytes()
    called = []
    monkeypatch.setattr(LocalWorkspaces, "start", lambda *args, **kwargs: called.append(args))
    state = client.get("/api/state").json()
    assert state["exports"] == [] and "changed after review" in state["export_errors"][0]["error"]
    assert (
        client.post(
            "/api/launch",
            json={"export_id": "reviewed-version", "confirmed": True},
            headers=headers,
        ).status_code
        == 400
    )
    assert not called and plan_path.read_bytes() == before


def test_legacy_exports_remain_visible_without_assigning_new_integrity_evidence(tmp_path):
    from scopebench.handoffs.study import read_json

    directory, app, client, headers, body, receipt = _exported_planner(tmp_path)
    path = directory / "exports/reviewed-version/receipt.json"
    value = read_json(path)
    for key in ("schema_version", "plan_sha256", "worksheet_sha256", "exported_at"):
        value.pop(key)
    path.write_text(json.dumps(value))
    before = path.read_bytes()
    state = client.get("/api/state").json()
    assert len(state["exports"]) == 1 and not state["exports"][0]["integrity_verified"]
    assert (
        client.post(
            "/api/launch",
            json={"export_id": "reviewed-version", "confirmed": True},
            headers=headers,
        ).status_code
        == 400
    )
    assert path.read_bytes() == before


def test_plan_launch_restart_resumes_one_sealed_assignment(tmp_path, monkeypatch):
    from pathlib import Path
    from fastapi.testclient import TestClient
    from scopebench.handoffs.planning import create_app
    from scopebench.handoffs.study import prepare_assignment, default_study_dir
    from scopebench.handoffs.workflow import initialize_run
    from scopebench.handoffs.workspace import LocalWorkspaces

    directory, app, client, headers, body, receipt = _exported_planner(tmp_path)
    calls = []

    def start(manager, action, **kwargs):
        calls.append(kwargs)
        if "plan" in kwargs:
            record = manager.root / "record/review-first"
            prepare_assignment(
                default_study_dir().with_name("software_handoff_pilot_v2"),
                "retry_clean",
                "ordinary",
                "r17",
                record / "work",
            )
            initialize_run([record / "work/assignment.json"], record / "run", kwargs["plan"])
        else:
            record = kwargs["directory"]
        return {"url": "http://127.0.0.1:50001/", "directory": str(record), "action": action}

    monkeypatch.setattr(LocalWorkspaces, "start", start)
    payload = {"export_id": "reviewed-version", "confirmed": True}
    first = client.post("/api/launch", json=payload, headers=headers)
    assert first.status_code == 200, first.text
    record = Path(first.json()["directory"])
    before = {p.relative_to(record): p.read_bytes() for p in record.rglob("*") if p.is_file()}
    restarted = create_app(directory)
    fresh = TestClient(restarted, base_url="http://127.0.0.1")
    second = fresh.post(
        "/api/launch", json=payload, headers={"x-scopebench-token": restarted.state.token}
    )
    assert second.status_code == 200, second.text
    assert second.json()["directory"] == first.json()["directory"]
    assert calls == [
        {"plan": directory / "exports/reviewed-version/plan.json"},
        {"directory": record},
    ]
    assert before == {
        p.relative_to(record): p.read_bytes() for p in record.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("fault", ["incomplete", "multiple", "linked", "different_plan"])
def test_plan_launch_uncertainty_never_creates_a_silent_replacement(tmp_path, monkeypatch, fault):
    from scopebench.handoffs.workspace import LocalWorkspaces
    from scopebench.handoffs.study import default_study_dir, prepare_assignment
    from scopebench.handoffs.storage import atomic_new_json
    from scopebench.handoffs.workflow import initialize_run

    directory, app, client, headers, body, receipt = _exported_planner(tmp_path)
    root = directory / "launches/reviewed-version/record"
    record = root / "review-original"
    record.mkdir(parents=True)
    if fault == "multiple":
        (root / "review-extra").mkdir()
    if fault == "linked":
        record.rmdir()
        record.symlink_to(tmp_path, target_is_directory=True)
    if fault == "different_plan":
        prepare_assignment(
            default_study_dir().with_name("software_handoff_pilot_v2"),
            "retry_clean",
            "ordinary",
            "r17",
            record / "work",
        )
        other = tmp_path / "other-plan.json"
        atomic_new_json(other, {"different": "synthetic plan"})
        initialize_run([record / "work/assignment.json"], record / "run", other)
    before = {
        str(p.relative_to(root)): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink()
    }
    calls = []
    monkeypatch.setattr(LocalWorkspaces, "start", lambda *args, **kwargs: calls.append(args))
    result = client.post(
        "/api/launch", json={"export_id": "reviewed-version", "confirmed": True}, headers=headers
    )
    assert result.status_code == 400, result.text
    assert not calls
    assert before == {
        str(p.relative_to(root)): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink()
    }
