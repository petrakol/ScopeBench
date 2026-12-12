"""Local recording, source binding and offline replay integration checks."""

from __future__ import annotations

import hashlib
import http.client
import json
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi.testclient import TestClient

from scopebench.handoffs import cli, recorder as recording, web
from scopebench.handoffs.cli import demo, main, replay_report
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.study import default_study_dir, prepare_assignment
from scopebench.handoffs.web import create_app


def prepared(tmp_path, respondent=None, extra_participants=None):
    directory = tmp_path / "work"
    participants = [{"actor_id": "reviewer", "role": "reviewer"}]
    if respondent:
        participants.append({"actor_id": respondent, "role": "respondent"})
    participants.extend(extra_participants or [])
    prepare_assignment(
        default_study_dir(),
        "clamp_correct",
        "ordinary",
        "reviewer",
        directory,
        participants=participants,
    )
    return directory


def criteria_arguments(directory):
    packet = json.loads((directory / "participant.json").read_text())
    path = directory / "test-criteria.json"
    path.write_text(
        json.dumps(
            [
                {
                    "criterion_id": criterion,
                    "satisfied": True,
                    "rationale": "Fixture criterion checked",
                }
                for criterion in packet["criterion_ids"]
            ]
        )
    )
    return ["--criteria", str(path)]


def client(directory, respondent=None):
    app = create_app(directory / "assignment.json", respondent=respondent)
    c = TestClient(app, base_url="http://127.0.0.1")
    c.scopebench_client_id = uuid.uuid4().hex
    c.scopebench_revision = app.state.recorder.snapshot()["revision"]
    assert action(c, app, "attach").status_code == 200
    return c, app


def action(c, app, operation, **kwargs):
    response = c.post(
        "/api/action",
        json={
            "action": operation,
            "client_id": c.scopebench_client_id,
            "operation_id": uuid.uuid4().hex,
            "expected_revision": c.scopebench_revision,
            **kwargs,
        },
        headers={"X-ScopeBench-Token": app.state.token},
    )
    data = response.json()
    current = data if "session" in data else data.get("detail", {}).get("state")
    if current:
        c.scopebench_revision = current["session"]["revision"]
    return response


@contextmanager
def running_http(directory, app=None):
    """Exercise the actual socket boundary with event-based startup and teardown."""
    app = app or create_app(directory / "assignment.json")
    ready = threading.Event()
    failures = []

    class ReadyServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = ReadyServer(
            uvicorn.Config(app, log_level="error", access_log=False, timeout_graceful_shutdown=1)
        )

        def serve():
            try:
                server.run(sockets=[listener])
            except BaseException as error:
                failures.append(error)
            finally:
                ready.set()

        def request(method, path, payload=None, headers=None):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            try:
                connection.request(
                    method,
                    path,
                    body=(
                        payload
                        if isinstance(payload, (str, bytes))
                        else json.dumps(payload)
                        if payload is not None
                        else None
                    ),
                    headers={"Content-Type": "application/json", **(headers or {})},
                )
                response = connection.getresponse()
                return SimpleNamespace(
                    status=response.status,
                    headers=dict(response.getheaders()),
                    body=response.read().decode("utf-8"),
                )
            finally:
                connection.close()

        thread = threading.Thread(target=serve, name="handoff-http-test", daemon=True)
        thread.start()
        try:
            assert ready.wait(3), "local server did not become ready"
            assert server.started and not failures, failures

            def send(operation, **fields):
                revision = json.loads(request("GET", "/api/state").body)["session"]["revision"]
                return request(
                    "POST",
                    "/api/action",
                    {
                        "action": operation,
                        "client_id": "tcp-page",
                        "operation_id": uuid.uuid4().hex,
                        "expected_revision": revision,
                        **fields,
                    },
                    {"X-ScopeBench-Token": app.state.token},
                )

            yield SimpleNamespace(
                request=request,
                send=send,
                app=app,
                directory=directory,
                token=app.state.token,
                origin=f"http://127.0.0.1:{port}",
            )
        finally:
            server.should_exit = True
            thread.join(3)
            if thread.is_alive():
                server.force_exit = True
                thread.join(2)
            assert not thread.is_alive(), "local server did not shut down"
            assert not failures, failures


@pytest.fixture
def local_http(tmp_path):
    with running_http(prepared(tmp_path)) as http:
        assert http.send("attach").status == 200
        yield http


def test_real_http_rejects_untrusted_mutations_without_recording_work(local_http):
    http = local_http
    page = http.request("GET", "/")
    assert page.status == 200
    assert page.headers["cache-control"] == "no-store"
    assert page.headers["x-content-type-options"] == "nosniff"
    for headers in (
        {},
        {"X-ScopeBench-Token": "wrong-token"},
        {"X-ScopeBench-Token": http.token, "Origin": "https://unrelated.example"},
        {"X-ScopeBench-Token": http.token, "Host": "unrelated.example"},
    ):
        response = http.request(
            "POST",
            "/api/action",
            {"action": "start", "actor_id": "reviewer", "activity": "review"},
            headers,
        )
        assert response.status == 403
    state = http.request("GET", "/api/state")
    assert state.status == 200
    assert json.loads(state.body)["session"]["events"] == []


def test_real_http_submits_the_exact_recorded_artifact(local_http):
    http = local_http
    send = http.send

    started = send("start", actor_id="reviewer", activity="review")
    assert started.status == 200
    assert json.loads(started.body)["session"]["active"][0]["actor_id"] == "reviewer"
    assert send("submit", status="resolved").status == 400
    assert send("pause", actor_id="reviewer").status == 200
    result = send("submit", status="resolved")
    assert result.status == 200
    session = json.loads(result.body)["session"]
    content = (http.directory / "workspace/solution.py").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    assert session["status"] == "resolved" and not session["timing_complete"]
    assert session["submitted_artifact_hash"] == digest
    assert (http.directory / "artifacts" / f"{digest}.py").read_bytes() == content
    persisted = json.loads((http.directory / "session.json").read_text())
    assert persisted["assignment_id"] == session["assignment_id"]
    assert persisted["events"] == session["events"]
    assert send("start", actor_id="reviewer", activity="review").status == 400
    final = json.loads(http.request("GET", "/api/state").body)["session"]
    assert final["events"] == session["events"]


def test_local_mutations_require_host_origin_and_token(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    assert c.get("/").status_code == 200
    assert c.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert c.post("/api/action", json={"action": "start"}).status_code == 403
    assert (
        c.post(
            "/api/action",
            json={"action": "start"},
            headers={"X-ScopeBench-Token": app.state.token, "Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    state = c.get("/api/state").json()
    assert state["participant"] == {} and state["artifact"] is None
    action(c, app, "start", actor_id="reviewer", activity="review")
    exposed = action(c, app, "reveal", actor_id="reviewer").json()
    assert "acceptance_criteria" in exposed["participant"]
    assert "grader" not in json.dumps(exposed["participant"])
    assert c.get("/").headers["cache-control"] == "no-store"


def test_records_both_sides_of_clarification_and_bound_submission(tmp_path):
    directory = prepared(tmp_path, respondent="respondent")
    c, app = client(directory, "respondent")
    assert action(c, app, "start", actor_id="reviewer", activity="clarification").status_code == 200
    result = action(c, app, "question", actor_id="reviewer", text="Which boundary is inclusive?")
    question = result.json()["session"]["interactions"][-1]["event_id"]
    assert action(c, app, "start", actor_id="respondent", activity="response").status_code == 200
    assert (
        action(
            c, app, "answer", actor_id="respondent", question_id=question, text="Both."
        ).status_code
        == 200
    )
    assert action(c, app, "submit", status="resolved").status_code == 400
    for actor in ("reviewer", "respondent"):
        assert action(c, app, "pause", actor_id=actor).status_code == 200
    result = action(c, app, "submit", status="resolved")
    assert result.status_code == 200
    session = result.json()["session"]
    assert (
        session["submitted_artifact_hash"]
        == hashlib.sha256((directory / "workspace/solution.py").read_bytes()).hexdigest()
    )
    assert len(session["intervals"]) == 2
    assert not session["timing_complete"]  # No declared complete work scope was supplied.


def test_refresh_and_process_restart_require_explicit_recovery(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    # A browser refresh is a new attachment even if the Python server survived.
    assert c.get("/").status_code == 200
    assert not c.get("/api/state").json()["recovery_required"]
    c.scopebench_client_id = "refreshed-page"
    assert action(c, app, "attach").status_code == 200
    assert c.get("/api/state").json()["recovery_required"]
    assert action(c, app, "pause", actor_id="reviewer").status_code == 409
    assert action(c, app, "recover").status_code == 200
    assert not c.get("/api/state").json()["session"]["timing_complete"]
    action(c, app, "start", actor_id="reviewer", activity="review")
    c2, app2 = client(directory)
    assert c2.get("/api/state").json()["recovery_required"]
    assert action(c2, app2, "recover").status_code == 200


def test_participant_packet_and_case_binding_cannot_be_changed(tmp_path):
    directory = prepared(tmp_path)
    packet = json.loads((directory / "participant.json").read_text())
    packet["handoff"] = "A hidden grader answer"
    (directory / "participant.json").write_text(json.dumps(packet))
    with pytest.raises(ValueError, match="participant material changed"):
        create_app(directory / "assignment.json")


def test_workspace_cannot_escape_through_symlink(tmp_path):
    directory = prepared(tmp_path)
    source = directory / "workspace/solution.py"
    source.unlink()
    external = tmp_path / "outside.py"
    external.write_text("SECRET = True")
    source.symlink_to(external)
    with pytest.raises(ValueError, match="inside the prepared workspace"):
        create_app(directory / "assignment.json")


def test_aliased_assignment_ancestor_can_capture_and_resume_submissions(tmp_path):
    actual = tmp_path / "private" / "var"
    actual.mkdir(parents=True)
    alias = tmp_path / "var"
    alias.symlink_to(actual, target_is_directory=True)
    directory = alias / "prepared"
    assignment = prepare_assignment(None, "retry_cap", "ordinary", "reviewer", directory)
    source = directory / "workspace/solution.py"
    source.write_text(source.read_text().replace("return 2 ** (attempt - 1)", "return 1"))
    recorder = Recorder.create(directory / "session.json", assignment, assignment["participants"])
    recorder.start("reviewer", "review")
    recorder.pause("reviewer")
    first = web.checkpoint_artifact(directory / "assignment.json", assignment)
    recorder.submit("resolved", first)
    original = web.submitted_artifact(directory / "assignment.json", assignment, first).read_bytes()

    resumed = Recorder(directory / "session.json", assignment)
    resumed.reopen("reviewer", "Repair the submitted retry cap")
    resumed.start("reviewer", "repair")
    source.write_text(source.read_text().replace("return 1", "return min(2 ** (attempt - 1), 30)"))
    resumed.pause("reviewer")
    second = web.checkpoint_artifact(directory / "assignment.json", assignment)
    resumed.submit("resolved", second)

    assert first != second
    assert len(resumed.snapshot()["submissions"]) == 2
    assert (
        web.submitted_artifact(directory / "assignment.json", assignment, first).read_bytes()
        == original
    )
    assert web.artifact_path(directory / "assignment.json", assignment) == source.resolve()


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_nested_workspace_symlink_is_refused_even_inside_same_assignment(tmp_path, kind):
    directory = prepared(tmp_path)
    assignment = json.loads((directory / "assignment.json").read_text())
    workspace = directory / "workspace"
    if kind == "file":
        (workspace / "linked.py").symlink_to(workspace / "solution.py")
        assignment["artifact_path"] = "workspace/linked.py"
    else:
        actual = workspace / "actual"
        actual.mkdir()
        shutil.copyfile(workspace / "solution.py", actual / "solution.py")
        (workspace / "linked").symlink_to(actual, target_is_directory=True)
        assignment["artifact_path"] = "workspace/linked/solution.py"
    with pytest.raises(ValueError, match="inside the prepared workspace"):
        web.artifact_path(directory / "assignment.json", assignment)


def test_offline_demo_is_fixture_only_and_replays_immutable_records(tmp_path):
    out = tmp_path / "demo"
    demo(out)
    report = replay_report(out)
    assert report["evidence_kind"] == "fixture"
    assert report["schema_version"] == "scopebench.handoff.report.v5"
    assert report["assigned_attempts"] == 3
    assert len(report["conditions"]) == 1
    condition = report["conditions"][0]
    assert condition["verified_completions"] == 1
    assert condition["unresolved"] == 1
    assert condition["missing_sessions"] == 1
    assert condition["total_active_human_minutes"] is None
    assert condition["observed_operational_seconds_lower_bound"] == 280
    source = default_study_dir() / "candidates" / "clamp_correct.py"
    candidate_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    inputs = json.loads((out / "inputs" / "sessions.json").read_text())
    assert all(
        next(event["artifact_hash"] for event in row["events"] if event["event_type"] == "submit")
        == candidate_hash
        for row in inputs
    )
    with pytest.raises(FileExistsError):
        demo(out)
    (out / "report.md").write_text("altered")
    with pytest.raises(ValueError, match="frozen file changed"):
        replay_report(out)


def test_replay_depends_on_analysis_source_not_collection_ui(tmp_path, monkeypatch):
    out = tmp_path / "demo"
    demo(out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["schema_version"] == "scopebench.handoff.report_manifest.v5"
    assert set(manifest["analysis_code"]) == {
        "analysis.py",
        "records.py",
        "outcomes.py",
        "assessment_attempts.py",
        "policy_checks.py",
    }
    assert "review.html" in manifest["collection_code"]
    # A moved source directory with a changed page still has identical analysis.
    source = tmp_path / "source"
    source.mkdir()
    for name in manifest["analysis_code"]:
        shutil.copyfile(Path(cli.__file__).with_name(name), source / name)
    (source / "review.html").write_text("A different collection interface")
    monkeypatch.setattr(cli, "__file__", str(source / "cli.py"))
    replay_report(out)
    (source / "analysis.py").write_text("A different analysis implementation")
    with pytest.raises(ValueError, match="analysis source differs"):
        replay_report(out)


def test_older_reports_require_their_recorded_source_version(tmp_path):
    out = tmp_path / "demo"
    demo(out)
    path = out / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = "scopebench.handoff.report_manifest.v1"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="use the recorded source version"):
        replay_report(out)


def test_help_and_saved_replay_do_not_require_study_resources(tmp_path, monkeypatch):
    out = tmp_path / "demo"
    demo(out)

    def missing_study():
        raise FileNotFoundError("study resources are deliberately unavailable")

    monkeypatch.setattr("scopebench.handoffs.study.default_study_dir", missing_study)
    with pytest.raises(SystemExit) as result:
        main(["--help"])
    assert result.value.code == 0
    assert main(["replay", str(out)]) == 0


def test_report_import_rejects_nonfinite_json_before_creating_output(tmp_path, capsys):
    assignments = tmp_path / "assignments.json"
    assignments.write_text('{"unconsumed_metadata": NaN}')
    sessions = tmp_path / "sessions.json"
    sessions.write_text("[]")
    out = tmp_path / "report"
    with pytest.raises(SystemExit) as result:
        main(
            [
                "report",
                "--assignments",
                str(assignments),
                "--sessions",
                str(sessions),
                "--out",
                str(out),
            ]
        )
    assert result.value.code == 2
    assert "nonfinite JSON value" in capsys.readouterr().err
    assert not out.exists()


def test_replay_rejects_manifest_path_traversal(tmp_path):
    out = tmp_path / "demo"
    demo(out)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["../other.json"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="bind exactly"):
        replay_report(out)


def finish(directory):
    assignment = json.loads((directory / "assignment.json").read_text())
    recorder = Recorder.create(
        directory / "session.json",
        assignment,
        [{"actor_id": assignment["participant_id"], "role": "reviewer"}],
    )
    recorder.start("reviewer", "review")
    recorder.pause("reviewer")
    recorder.submit(
        "resolved", hashlib.sha256((directory / "workspace/solution.py").read_bytes()).hexdigest()
    )


def test_verify_requires_execution_opt_in_and_assess_is_distinct(tmp_path):
    directory = prepared(tmp_path)
    finish(directory)
    common = [
        "--assignment",
        str(directory / "assignment.json"),
        "--session",
        str(directory / "session.json"),
    ]
    with pytest.raises(SystemExit) as exc:
        main(["verify", *common, "--out", str(tmp_path / "check.json")])
    assert exc.value.code == 2
    assert not (tmp_path / "check.json").exists()
    assert (
        main(["verify", *common, "--allow-code-execution", "--out", str(tmp_path / "check.json")])
        == 0
    )
    automatic = json.loads((tmp_path / "check.json").read_text())
    assert automatic["evidence_kind"] == "automated_checks"
    assert automatic["session_evidence_kind"] == "observed"
    assert {"assessor_id", "independence_declared", "independence_authenticated"}.isdisjoint(
        automatic
    )
    assert (
        main(
            [
                "assess",
                *common,
                "--assessor",
                "assessor",
                "--accepted",
                "--rationale",
                "Acceptance criteria checked against source and tests",
                "--independent",
                *criteria_arguments(directory),
                "--out",
                str(tmp_path / "human.json"),
            ]
        )
        == 0
    )
    human = json.loads((tmp_path / "human.json").read_text())
    assert human["evidence_kind"] == "human_assessment"
    assert human["independence_declared"]
    assert not human["identity_and_independence_authenticated"]
    assert (
        main(
            [
                "report",
                "--assignments",
                str(directory / "assignment.json"),
                "--sessions",
                str(directory / "session.json"),
                "--verifications",
                str(tmp_path / "human.json"),
                "--out",
                str(tmp_path / "report"),
            ]
        )
        == 0
    )
    partial = replay_report(tmp_path / "report")
    assert partial["conditions"][0]["verified_completions"] == 0
    assert partial["conditions"][0]["quality_unknown_cases"] == 1
    assert (
        main(
            [
                "report",
                "--assignments",
                str(directory / "assignment.json"),
                "--sessions",
                str(directory / "session.json"),
                "--verifications",
                str(tmp_path),
                "--out",
                str(tmp_path / "complete-report"),
            ]
        )
        == 0
    )
    complete = replay_report(tmp_path / "complete-report")["conditions"][0]
    assert complete["verified_completions"] == 1
    assert complete["quality_assessed_cases"] == 1
    assert complete["material_error_cases"] == 0


@pytest.mark.parametrize("flag", ["--assessor", "--independent"])
def test_automatic_verification_cannot_claim_human_identity(tmp_path, flag):
    directory = prepared(tmp_path)
    finish(directory)
    arguments = [
        "verify",
        "--assignment",
        str(directory / "assignment.json"),
        "--session",
        str(directory / "session.json"),
        "--allow-code-execution",
        "--out",
        str(tmp_path / "check.json"),
        flag,
    ]
    if flag == "--assessor":
        arguments.append("claimed-person")
    with pytest.raises(SystemExit) as result:
        main(arguments)
    assert result.value.code == 2
    assert not (tmp_path / "check.json").exists()


def test_assessor_cannot_declare_independence_from_own_session(tmp_path):
    directory = prepared(tmp_path)
    finish(directory)
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "assess",
                "--assignment",
                str(directory / "assignment.json"),
                "--session",
                str(directory / "session.json"),
                "--assessor",
                "reviewer",
                "--independent",
                "--accepted",
                "--rationale",
                "Self assessment",
                *criteria_arguments(directory),
                "--out",
                str(tmp_path / "human.json"),
            ]
        )
    assert exc.value.code == 2


def test_saved_submission_survives_later_workspace_edits(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    action(c, app, "pause", actor_id="reviewer")
    result = action(c, app, "submit", status="resolved")
    assert result.status_code == 200
    digest = result.json()["session"]["submitted_artifact_hash"]
    assert (directory / "artifacts" / (digest + ".py")).is_file()
    assert result.json()["session"]["artifact_versions"]
    (directory / "workspace/solution.py").write_text("Edited after submission")
    assert (
        main(
            [
                "assess",
                "--assignment",
                str(directory / "assignment.json"),
                "--session",
                str(directory / "session.json"),
                "--assessor",
                "assessor",
                "--accepted",
                "--rationale",
                "Reviewed recorded submission",
                *criteria_arguments(directory),
                "--out",
                str(tmp_path / "assessment.json"),
            ]
        )
        == 0
    )
    assert json.loads((tmp_path / "assessment.json").read_text())["artifact_hash"] == digest
    assert c.get("/api/state").json()["artifact"] is None
    preview = action(c, app, "preview", actor_id="reviewer").json()
    assert preview["artifact_source"] == "submitted"
    assert preview["artifact"] != "Edited after submission"
    assert hashlib.sha256(preview["artifact"].encode()).hexdigest() == digest


@pytest.mark.parametrize("value", [None, 1])
def test_report_rejects_scalar_json_with_a_cli_error(tmp_path, capsys, value):
    assignments = tmp_path / "assignments.json"
    assignments.write_text(json.dumps(value))
    sessions = tmp_path / "sessions.json"
    sessions.write_text("[]")
    output = tmp_path / "report"
    with pytest.raises(SystemExit) as result:
        main(
            [
                "report",
                "--assignments",
                str(assignments),
                "--sessions",
                str(sessions),
                "--out",
                str(output),
            ]
        )
    assert result.value.code == 2
    assert "assignments input must be a JSON object or list of objects" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("value", [None, 1, []])
def test_replay_rejects_nonobject_manifest_with_a_cli_error(tmp_path, capsys, value):
    (tmp_path / "manifest.json").write_text(json.dumps(value))
    with pytest.raises(SystemExit) as result:
        main(["replay", str(tmp_path)])
    assert result.value.code == 2
    assert "report manifest must be a JSON object" in capsys.readouterr().err


@pytest.mark.parametrize(
    "field,value",
    [
        ("assignment_id", "another-assignment"),
        ("study_hash", "1" * 64),
        ("source_hash", "1" * 64),
        ("evidence_kind", "fixture"),
    ],
)
def test_existing_session_must_match_every_assignment_binding(tmp_path, field, value):
    directory = prepared(tmp_path)
    client(directory)
    path = directory / "session.json"
    record = json.loads(path.read_text())
    record[field] = value
    original = json.dumps(record)
    path.write_text(original)
    with pytest.raises(ValueError, match="disagree|binding"):
        create_app(directory / "assignment.json")
    assert path.read_text() == original


@pytest.mark.parametrize("field", ["assignment_id", "session_id"])
def test_replaced_session_cannot_receive_an_open_pages_mutation(tmp_path, field):
    directory = prepared(tmp_path)
    c, app = client(directory)
    path = directory / "session.json"
    record = json.loads(path.read_text())
    record[field] = "replacement-session"
    original = json.dumps(record)
    path.write_text(original)
    response = action(c, app, "start", actor_id="reviewer", activity="review")
    assert response.status_code == 409
    assert path.read_text() == original
    assert c.get("/api/state").status_code == 409


def test_failed_capture_does_not_commit_a_hidden_pause(tmp_path, monkeypatch):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    original = (directory / "session.json").read_bytes()

    def failed_capture(*args):
        raise OSError("capture storage unavailable")

    monkeypatch.setattr(web, "checkpoint_artifact", failed_capture)
    response = action(c, app, "pause", actor_id="reviewer")
    assert response.status_code == 400
    assert (directory / "session.json").read_bytes() == original
    assert c.get("/api/state").json()["session"]["active"]


def test_failed_event_commit_retains_prior_history_and_complete_blob(tmp_path, monkeypatch):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    original = (directory / "session.json").read_bytes()

    def failed_write(*args):
        raise OSError("recording storage unavailable")

    monkeypatch.setattr(recording, "_write", failed_write)
    assert action(c, app, "pause", actor_id="reviewer").status_code == 400
    assert (directory / "session.json").read_bytes() == original
    data = (directory / "workspace/solution.py").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert (directory / "artifacts" / f"{digest}.py").read_bytes() == data


def test_missing_workspace_can_be_recorded_as_abandoned(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    (directory / "workspace/solution.py").unlink()
    state = c.get("/api/state")
    assert state.status_code == 200 and state.json()["artifact_error"]
    assert action(c, app, "pause", actor_id="reviewer").status_code == 200
    assert action(c, app, "submit", status="resolved").status_code == 400
    response = action(c, app, "submit", status="abandoned", reason="Working file was lost")
    assert response.status_code == 200
    saved = response.json()["session"]
    assert saved["status"] == "abandoned" and saved["submitted_artifact_hash"] is None
    assert saved["terminal_reason"] == "Working file was lost"
    assert saved["intervals"]


def test_unreadable_working_file_does_not_trap_failed_work(tmp_path, monkeypatch):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")

    def unreadable_workspace(*args):
        raise PermissionError("working file cannot be read")

    monkeypatch.setattr(web, "artifact_path", unreadable_workspace)
    assert c.get("/api/state").json()["artifact_error"]
    assert action(c, app, "pause", actor_id="reviewer").status_code == 200
    result = action(c, app, "submit", status="unresolved", reason="Working file unavailable")
    assert result.status_code == 200
    assert result.json()["session"]["submitted_artifact_hash"] is None
    assert result.json()["session"]["intervals"]


def test_workspace_root_symlink_is_not_an_allowed_boundary(tmp_path):
    directory = prepared(tmp_path)
    shutil.rmtree(directory / "workspace")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "solution.py").write_text("SECRET_OUTSIDE = True")
    (directory / "workspace").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="workspace must stay inside"):
        create_app(directory / "assignment.json")
    assert not (directory / "session.json").exists()


def test_pause_retry_reconciles_original_capture_even_after_workspace_changes(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    started = action(c, app, "start", actor_id="reviewer", activity="review").json()
    options = {
        "actor_id": "reviewer",
        "operation_id": "pause-once",
        "expected_revision": started["session"]["revision"],
    }
    first = action(c, app, "pause", **options)
    assert first.status_code == 200
    before = (directory / "session.json").read_bytes()
    (directory / "workspace/solution.py").write_text("Later workspace version")
    retried = action(c, app, "pause", **options)
    assert retried.status_code == 200
    assert retried.json()["session"]["revision"] == first.json()["session"]["revision"]
    assert (directory / "session.json").read_bytes() == before


def test_submission_retry_returns_the_original_receipt_after_workspace_changes(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    paused = action(c, app, "pause", actor_id="reviewer").json()["session"]
    options = {
        "status": "resolved",
        "reason": "Ready",
        "operation_id": "submit-once",
        "expected_revision": paused["revision"],
    }
    first = action(c, app, "submit", **options)
    assert first.status_code == 200
    before = (directory / "session.json").read_bytes()
    (directory / "workspace/solution.py").write_text("Edited after response was lost")
    retried = action(c, app, "submit", **options)
    assert retried.status_code == 200
    assert (
        retried.json()["session"]["operation_receipt"]
        == first.json()["session"]["operation_receipt"]
    )
    assert retried.json()["artifact"] == first.json()["artifact"]
    assert (directory / "session.json").read_bytes() == before
    assert action(c, app, "submit", **(options | {"reason": "Changed intent"})).status_code == 400


def test_question_retry_has_one_logical_event_and_stale_mutations_refuse(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    started = action(c, app, "start", actor_id="reviewer", activity="review").json()
    options = {
        "actor_id": "reviewer",
        "text": "Which policy?",
        "operation_id": "question-once",
        "expected_revision": started["session"]["revision"],
    }
    response = action(c, app, "question", **options)
    assert response.status_code == 200
    before = (directory / "session.json").read_bytes()
    assert action(c, app, "question", **options).status_code == 200
    assert (
        action(c, app, "question", **(options | {"text": "A different question"})).status_code
        == 400
    )
    assert action(c, app, "pause", actor_id="reviewer", expected_revision=0).status_code == 409
    assert (directory / "session.json").read_bytes() == before
    assert len(c.get("/api/state").json()["session"]["interactions"]) == 1


def test_second_tab_recovery_is_visible_in_original_clients_error(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    action(c, app, "attach", client_id="first-tab")
    action(c, app, "start", client_id="first-tab", actor_id="reviewer", activity="review")
    second = action(c, app, "attach", client_id="second-tab")
    assert second.json()["recovery_required"]
    heartbeat = action(c, app, "heartbeat", client_id="first-tab", actor_id="reviewer")
    assert heartbeat.status_code == 409
    assert heartbeat.json()["detail"]["code"] == "stale_client"
    assert heartbeat.json()["detail"]["state"]["recovery_required"]


def test_respondent_cannot_be_added_or_changed_silently_on_resume(tmp_path):
    directory = prepared(tmp_path)
    with pytest.raises(ValueError, match="not in the planned assignment"):
        client(directory, "owner")
    client(directory)
    original = (directory / "session.json").read_bytes()
    with pytest.raises(ValueError, match="does not match the recorded session"):
        client(directory, "owner")
    assert (directory / "session.json").read_bytes() == original


def test_operational_reopen_and_post_submission_measurement_keep_attempts(tmp_path):
    directory = prepared(
        tmp_path, extra_participants=[{"actor_id": "observer", "role": "operator"}]
    )
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    action(c, app, "pause", actor_id="reviewer")
    first = action(c, app, "submit", status="resolved", reason="Ready").json()["session"]
    assert action(c, app, "start", actor_id="observer", activity="measurement").status_code == 200
    assert action(c, app, "pause", actor_id="observer").status_code == 200
    after_measurement = c.get("/api/state").json()["session"]
    assert after_measurement["submissions"] == first["submissions"]
    assert after_measurement["intervals"][-1]["activity"] == "measurement"
    assert (
        action(c, app, "reopen", actor_id="reviewer", reason="Normal sign-off recheck").status_code
        == 200
    )
    assert action(c, app, "start", actor_id="reviewer", activity="verification").status_code == 200
    action(c, app, "pause", actor_id="reviewer")
    final = action(c, app, "submit", status="resolved", reason="Normal checking complete").json()[
        "session"
    ]
    assert len(final["submissions"]) == 2
    assert final["submissions"][0] == first["submissions"][0]
    assert (
        final["submissions"][1]["previous_submission_id"]
        == first["submissions"][0]["submission_id"]
    )


def recorded_bytes(directory):
    """Evidence touched by the HTTP owner, excluding the unrelated live workspace."""
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in [directory / "session.json", *sorted((directory / "artifacts").glob("*.py"))]
    }


def test_real_http_superseded_writer_cannot_replay_or_refresh_back_into_ownership(local_http):
    http = local_http
    first_attach = {
        "client_id": "page-a",
        "operation_id": "attach-a",
        "expected_revision": 0,
    }
    assert http.send("attach", **first_attach).status == 200
    started = http.send(
        "start", client_id="page-a", operation_id="start-a", actor_id="reviewer", activity="review"
    )
    assert started.status == 200
    revision = json.loads(started.body)["session"]["revision"]
    assert http.send("attach", client_id="page-b").status == 200
    assert http.send("recover", client_id="page-b").status == 200
    assert (
        http.send("start", client_id="page-b", actor_id="reviewer", activity="repair").status == 200
    )
    before = recorded_bytes(http.directory)
    for name, fields in (
        ("start", {"operation_id": "start-a", "expected_revision": revision, "activity": "review"}),
        ("pause", {}),
        ("start", {"activity": "review"}),
    ):
        denied = http.send(name, client_id="page-a", actor_id="reviewer", **fields)
        assert denied.status == 409
        detail = json.loads(denied.body)["detail"]
        assert detail["code"] == "stale_client"
        assert detail["state"]["ownership"] == "other"
        assert not detail["state"]["writable"]
        assert recorded_bytes(http.directory) == before
    # Retrying the original lost attach is not a new takeover decision.
    old_attach = http.send("attach", **first_attach)
    assert old_attach.status == 409
    assert json.loads(old_attach.body)["detail"]["code"] == "stale_client"
    assert recorded_bytes(http.directory) == before
    # An explicit fresh attach can take over, preserving conservative recovery.
    attached = json.loads(http.send("attach", client_id="page-a").body)
    assert attached["ownership"] == "current" and attached["recovery_required"]
    assert http.send("recover", client_id="page-a").status == 200
    assert (
        http.send("start", client_id="page-a", actor_id="reviewer", activity="review").status == 200
    )


def test_real_http_stale_revision_and_changed_retry_cannot_publish_artifacts(local_http):
    http = local_http
    assert http.send("start", actor_id="reviewer", activity="review").status == 200
    before = recorded_bytes(http.directory)
    assert http.send("pause", actor_id="reviewer", expected_revision=0).status == 409
    assert recorded_bytes(http.directory) == before
    first = http.send("pause", actor_id="reviewer", operation_id="pause-once")
    assert first.status == 200
    before = recorded_bytes(http.directory)
    (http.directory / "workspace/solution.py").write_text("A later unsaved response candidate")
    retried = http.send(
        "pause", actor_id="reviewer", operation_id="pause-once", expected_revision=1
    )
    assert retried.status == 200
    assert (
        json.loads(retried.body)["session"]["operation_receipt"]
        == json.loads(first.body)["session"]["operation_receipt"]
    )
    conflict = http.send("pause", actor_id="somebody-else", operation_id="pause-once")
    assert conflict.status == 400
    assert recorded_bytes(http.directory) == before


def test_real_http_restart_refuses_old_token_and_recovers_saved_checkpoint(tmp_path):
    directory = prepared(tmp_path)
    with running_http(directory) as first:
        assert first.send("attach", client_id="old-page").status == 200
        assert (
            first.send("start", client_id="old-page", actor_id="reviewer", activity="review").status
            == 200
        )
        assert (
            first.send(
                "heartbeat",
                client_id="old-page",
                actor_id="reviewer",
                operation_id="lost-checkpoint",
            ).status
            == 200
        )
        token = first.token
    before = recorded_bytes(directory)
    with running_http(directory) as reopened:
        state = json.loads(reopened.request("GET", "/api/state").body)
        assert state["recovery_required"] and state["recovery_reason"] == "restart"
        old_token = reopened.request(
            "POST",
            "/api/action",
            {
                "action": "recover",
                "client_id": "tcp-page",
                "operation_id": "recovery",
                "expected_revision": state["session"]["revision"],
            },
            {"X-ScopeBench-Token": token},
        )
        assert old_token.status == 403
        assert json.loads(old_token.body)["detail"]["code"] == "session_token_expired"
        assert reopened.send("recover").status == 409  # Attach explicitly before recovery.
        assert recorded_bytes(directory) == before
        assert reopened.send("attach", client_id="new-page").status == 200
        # Explicit reconnection permits the same durable intent/operation to be
        # reconciled from the current page; its transport client is not a person.
        replay = reopened.send(
            "heartbeat",
            client_id="new-page",
            actor_id="reviewer",
            operation_id="lost-checkpoint",
            expected_revision=1,
        )
        assert replay.status == 200 and json.loads(replay.body)["recovery_required"]
        assert recorded_bytes(directory) == before
        assert (
            reopened.send(
                "heartbeat",
                client_id="old-page",
                actor_id="reviewer",
                operation_id="lost-checkpoint",
            ).status
            == 409
        )
        assert recorded_bytes(directory) == before
        result = reopened.send("recover", client_id="new-page", operation_id="recover-once")
        assert result.status == 200
        after = recorded_bytes(directory)
        assert (
            reopened.send("recover", client_id="new-page", operation_id="recover-once").status
            == 200
        )
        assert recorded_bytes(directory) == after
        saved = json.loads(result.body)["session"]
        assert not saved["active"] and not saved["timing_complete"]
        assert saved["intervals"][0]["timing_basis"] == "last_checkpoint_lower_bound"


def controlled_recorder_clock(http, monkeypatch):
    recorder = http.app.state.recorder
    clock = SimpleNamespace(wall=recorder._clock_wall + 5, mono=recorder._clock_mono + 5)
    monkeypatch.setattr(
        recording, "time", SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono)
    )
    monkeypatch.setattr(web, "_monotonic", lambda: clock.mono)
    monkeypatch.setattr(web, "_wall_time", lambda: clock.wall)

    def advance(seconds, *, wall_seconds=None):
        clock.wall += seconds if wall_seconds is None else wall_seconds
        clock.mono += seconds

    return advance


def test_real_http_sleep_without_monotonic_progress_requires_recovery(local_http, monkeypatch):
    http = local_http
    advance = controlled_recorder_clock(http, monkeypatch)
    assert http.send("start", actor_id="reviewer", activity="review").status == 200
    advance(5)
    assert http.send("heartbeat", actor_id="reviewer").status == 200
    before = recorded_bytes(http.directory)
    advance(0, wall_seconds=600)
    refused = http.send("heartbeat", actor_id="reviewer")
    assert refused.status == 409
    state = json.loads(refused.body)["detail"]["state"]
    assert state["recovery_required"] and state["continuity_gap_seconds"] == 600
    assert state["confirmed_seconds"] == 5
    assert recorded_bytes(http.directory) == before
    recovered = json.loads(http.send("recover").body)
    assert recovered["confirmed_seconds"] == 5
    assert recovered["last_confirmed_at"] == state["last_confirmed_at"]
    assert not recovered["session"]["timing_complete"]


def test_real_http_600_second_gap_requires_recovery_at_last_confirmed_time(local_http, monkeypatch):
    http = local_http
    advance = controlled_recorder_clock(http, monkeypatch)
    assert http.send("start", actor_id="reviewer", activity="review").status == 200
    advance(5)
    heartbeat = json.loads(
        http.send("heartbeat", actor_id="reviewer", operation_id="confirmed-checkpoint").body
    )
    assert heartbeat["confirmed_seconds"] == 5
    checkpoint = heartbeat["last_confirmed_at"]
    advance(600)
    before = recorded_bytes(http.directory)
    for name in ("heartbeat", "pause"):
        refused = http.send(name, actor_id="reviewer")
        assert refused.status == 409
        state = json.loads(refused.body)["detail"]["state"]
        assert state["recovery_reason"] == "contact_gap"
        assert state["last_confirmed_at"] == checkpoint
        assert state["confirmed_seconds"] == 5
        assert state["continuity_gap_seconds"] == 600
        assert recorded_bytes(http.directory) == before
    # A committed request whose response was lost can be reconciled, but cannot
    # make a later unconfirmed period into recorded work or clear recovery.
    replay = json.loads(
        http.send("heartbeat", actor_id="reviewer", operation_id="confirmed-checkpoint").body
    )
    assert replay["recovery_required"] and replay["confirmed_seconds"] == 5
    assert recorded_bytes(http.directory) == before
    result = json.loads(http.send("recover").body)
    interval = result["session"]["intervals"][0]
    assert interval["end"] == checkpoint and interval["duration_seconds"] == 5
    assert interval["timing_basis"] == "last_checkpoint_lower_bound"
    assert not result["session"]["timing_complete"]
    assert not result["session"]["active"]
    # Known omitted work can use the existing reasoned correction path; the
    # recovery record and original interval remain retained and incomplete.
    corrected = http.send(
        "correct",
        actor_id="reviewer",
        interval_id=interval["interval_id"],
        start=interval["start"],
        end=interval["end"] + 20,
        reason="Fixture manual reference identifies twenty omitted seconds",
    )
    assert corrected.status == 200
    saved = json.loads(corrected.body)["session"]
    assert saved["intervals"][0]["correction_history"]
    assert any(event["event_type"] == "recover" for event in saved["events"])
    assert not saved["timing_complete"]


def test_real_http_continuous_contact_allows_normal_external_editor_work(local_http, monkeypatch):
    http = local_http
    advance = controlled_recorder_clock(http, monkeypatch)
    assert http.send("start", actor_id="reviewer", activity="repair").status == 200
    for index in range(4):
        advance(5)
        (http.directory / "workspace/solution.py").write_text(
            f"# Saved in an external editor: {index}\n"
        )
        response = http.send("heartbeat", actor_id="reviewer")
        assert response.status == 200
        assert not json.loads(response.body)["recovery_required"]
    paused = json.loads(http.send("pause", actor_id="reviewer").body)
    assert paused["session"]["intervals"][0]["duration_seconds"] == 20
    assert not paused["session"]["intervals"][0]["recovered"]
    assert paused["workspace_file"] == str(http.directory / "workspace/solution.py")
    assert paused["artifact"] is None
    preview = json.loads(http.send("preview", actor_id="reviewer").body)
    assert preview["artifact"].startswith("# Saved in an external editor: 3")


@pytest.mark.parametrize(
    "invalid",
    [
        "{",
        "[]",
        '{"action":"pause","action":"submit"}',
        '{"action":"correct","start":NaN}',
        '{"action":"pause","unexpected":true}',
        {"action": "not-an-action"},
        {"action": "pause", "actor_id": ["reviewer"]},
        {"action": "pause", "expected_revision": True},
        {"action": "pause", "client_id": ""},
        {"action": "pause", "operation_id": "x" * 97},
        {"action": "submit", "status": ["resolved"]},
        {
            "action": "correct",
            "interval_id": "interval",
            "start": "1",
            "end": 2,
            "reason": "Fixture correction",
        },
        {"action": "question", "text": "x" * (web._TEXT_LIMIT + 1)},
        b"[" * 1100 + b"]" * 1100,
        b"{" + b" " * web._BODY_LIMIT,
        b"\xff",
    ],
)
def test_real_http_malformed_actions_are_bounded_and_leave_evidence_unchanged(local_http, invalid):
    http = local_http
    before = recorded_bytes(http.directory)
    payload = (
        {
            "action": "pause",
            "actor_id": "reviewer",
            "client_id": "tcp-page",
            "operation_id": "invalid-request",
            "expected_revision": 0,
            **invalid,
        }
        if isinstance(invalid, dict)
        else invalid
    )
    result = http.request("POST", "/api/action", payload, {"X-ScopeBench-Token": http.token})
    assert result.status == 400
    detail = json.loads(result.body)["detail"]
    assert detail["code"] == "invalid_action" and detail["message"]
    assert recorded_bytes(http.directory) == before


def test_real_http_long_real_note_boundary_and_semantic_refusals(local_http):
    http = local_http
    before = recorded_bytes(http.directory)
    # A well-formed pause on an inactive participant must not publish a blob.
    assert http.send("pause", actor_id="reviewer").status == 400
    assert recorded_bytes(http.directory) == before
    assert http.send("start", actor_id="reviewer", activity="clarification").status == 200
    note = "é" * web._TEXT_LIMIT
    result = http.send("question", actor_id="reviewer", text=note)
    assert result.status == 200
    assert json.loads(result.body)["session"]["interactions"][-1]["text"] == note
    assert json.loads(result.body)["action_limits"]["note_characters"] == web._TEXT_LIMIT


def test_real_http_pause_holds_session_lock_through_artifact_capture(local_http, monkeypatch):
    http = local_http
    assert http.send("start", actor_id="reviewer", activity="review").status == 200
    outsider = Recorder(http.directory / "session.json")
    capturing, release, attempted, finished = (threading.Event() for _ in range(4))
    original_capture = web.checkpoint_artifact
    pause_results, other_results, failures = [], [], []

    def held_capture(*args):
        capturing.set()
        assert release.wait(2), "capture test did not release its transaction"
        return original_capture(*args)

    monkeypatch.setattr(web, "checkpoint_artifact", held_capture)

    def pause():
        try:
            pause_results.append(http.send("pause", actor_id="reviewer"))
        except BaseException as error:
            failures.append(error)

    def start_next_work():
        attempted.set()
        try:
            other_results.append(outsider.start("reviewer", "review"))
        except BaseException as error:
            failures.append(error)
        finally:
            finished.set()

    pause_thread = threading.Thread(target=pause, daemon=True)
    other_thread = threading.Thread(target=start_next_work, daemon=True)
    pause_thread.start()
    try:
        assert capturing.wait(2)
        other_thread.start()
        assert attempted.wait(2)
        assert not finished.wait(0.1), "a concurrent write escaped the artifact transaction"
    finally:
        release.set()
        pause_thread.join(3)
        if other_thread.ident is not None:
            other_thread.join(3)
    assert not pause_thread.is_alive() and not other_thread.is_alive()
    assert not failures, failures
    assert pause_results[0].status == 200
    assert other_results[0]["active"]
    assert [event["event_type"] for event in outsider.snapshot()["events"]] == [
        "start",
        "pause",
        "artifact",
        "start",
    ]


def review_server_command(directory):
    return [
        sys.executable,
        "-u",
        "-c",
        "from pathlib import Path; import sys; "
        "from scopebench.handoffs.record import serve_review; "
        "serve_review(Path(sys.argv[1]))",
        str(directory / "assignment.json"),
    ]


@contextmanager
def launched_review_server(directory):
    """Use the supported server entry point and its actual readiness notice."""
    process = subprocess.Popen(
        review_server_command(directory),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines, output = queue.Queue(), []

    def read_output():
        for line in process.stdout:
            output.append(line)
            lines.put(line)
        lines.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    try:
        deadline, port = time.monotonic() + 6, None
        while time.monotonic() < deadline:
            try:
                line = lines.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                break
            match = re.search(r"Open your review at http://127\.0\.0\.1:(\d+)/", line)
            if match:
                port = int(match.group(1))
                break
        assert port, "".join(output)

        def request(method, path, payload=None, token=None):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                connection.request(
                    method,
                    path,
                    body=json.dumps(payload) if payload is not None else None,
                    headers={"Content-Type": "application/json", "X-ScopeBench-Token": token or ""},
                )
                response = connection.getresponse()
                return SimpleNamespace(status=response.status, body=response.read().decode())
            finally:
                connection.close()

        page = request("GET", "/")
        assert page.status == 200
        token = re.search(r"\btoken\s*=\s*['\"]([A-Za-z0-9_-]+)['\"]", page.body).group(1)

        def send(action, **fields):
            state = json.loads(request("GET", "/api/state").body)
            return request(
                "POST",
                "/api/action",
                {
                    "action": action,
                    "client_id": "sole-console",
                    "operation_id": uuid.uuid4().hex,
                    "expected_revision": state["session"]["revision"],
                    **fields,
                },
                token,
            )

        yield SimpleNamespace(process=process, request=request, send=send, output=output)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        reader.join(2)
        process.stdout.close()
        assert not reader.is_alive(), "review-server output reader did not stop"


def test_two_actual_review_servers_refuse_second_console_and_release_lease_after_crash(tmp_path):
    directory = prepared(tmp_path)
    with launched_review_server(directory) as first:
        assert first.send("attach").status == 200
        assert first.send("start", actor_id="reviewer", activity="review").status == 200
        before = recorded_bytes(directory)
        second = subprocess.run(
            review_server_command(directory),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4,
        )
        assert second.returncode != 0
        assert "already has an open review server" in second.stderr
        assert "Open your review at" not in second.stdout
        assert recorded_bytes(directory) == before
        current = json.loads(first.request("GET", "/api/state?client_id=sole-console").body)
        assert current["writable"] and current["ownership"] == "current"
        assert first.send("heartbeat", actor_id="reviewer").status == 200
        # A crash releases the OS lease while retaining an unfinished interval.
        first.process.kill()
        first.process.wait(timeout=3)
    with launched_review_server(directory) as reopened:
        saved = json.loads(reopened.request("GET", "/api/state").body)
        assert saved["recovery_required"] and saved["recovery_reason"] == "restart"
        assert reopened.send("attach").status == 200
        recovered = reopened.send("recover")
        assert recovered.status == 200
        interval = json.loads(recovered.body)["session"]["intervals"][0]
        assert interval["recovered"] and interval["timing_basis"] == "last_checkpoint_lower_bound"


def test_real_http_material_is_deliberate_and_capture_matches_preview(local_http, monkeypatch):
    http = local_http
    before = (http.directory / "session.json").read_bytes()
    hidden = json.loads(http.request("GET", "/api/state").body)
    assert hidden["participant"] == {} and hidden["artifact"] is None
    assert http.send("reveal", actor_id="reviewer").status == 400
    assert http.send("preview", actor_id="reviewer").status == 400
    assert (http.directory / "session.json").read_bytes() == before
    assert http.send("start", actor_id="reviewer", activity="preparation").status == 200
    assert http.send("reveal", actor_id="reviewer").status == 400
    assert http.send("switch", actor_id="reviewer", activity="review").status == 200
    before = (http.directory / "session.json").read_bytes()
    material = json.loads(http.send("reveal", actor_id="reviewer").body)
    assert material["participant"]["task"] and material["artifact"].startswith("def clamp")
    assert (http.directory / "session.json").read_bytes() == before
    hidden = json.loads(http.request("GET", "/api/state").body)
    assert hidden["participant"] == {} and hidden["artifact"] is None
    active_preview = json.loads(http.send("preview", actor_id="reviewer").body)
    assert active_preview["artifact"] == material["artifact"]
    assert (http.directory / "session.json").read_bytes() == before
    assert http.send("pause", actor_id="reviewer").status == 200
    preview = json.loads(http.send("preview", actor_id="reviewer").body)
    assert preview["artifact_hash"] == active_preview["artifact_hash"]
    assert preview["participant"] == {} and preview["artifact"]
    assert http.send("reveal", actor_id="reviewer").status == 400
    path = http.directory / "workspace/solution.py"
    path.write_text("# Later editor save\n" + preview["artifact"])
    before = (http.directory / "session.json").read_bytes()
    refused = http.send(
        "submit", status="resolved", expected_artifact_hash=preview["artifact_hash"]
    )
    assert refused.status == 409 and "changed after preview" in refused.body
    assert (http.directory / "session.json").read_bytes() == before
    refreshed = json.loads(http.send("preview", actor_id="reviewer").body)
    assert refreshed["artifact_hash"] != preview["artifact_hash"]
    # A save racing the immutable publication cannot replace the confirmed bytes.
    original_publish = web._publish_artifact_bytes

    def edit_after_preflight(assignment_path, raw):
        path.write_text("# Save after preview preflight\n")
        return original_publish(assignment_path, raw)

    monkeypatch.setattr(web, "_publish_artifact_bytes", edit_after_preflight)
    result = http.send(
        "submit", status="resolved", expected_artifact_hash=refreshed["artifact_hash"]
    )
    assert result.status == 200
    digest = json.loads(result.body)["session"]["submitted_artifact_hash"]
    assert digest == refreshed["artifact_hash"]
    assert (http.directory / "artifacts" / (digest + ".py")).read_text() == refreshed["artifact"]
    assert path.read_text() != refreshed["artifact"]


def test_material_actions_refuse_other_person_stale_writer_and_recovery(tmp_path):
    directory = prepared(tmp_path, respondent="owner")
    c, app = client(directory)
    action(c, app, "start", actor_id="reviewer", activity="review")
    action(c, app, "start", actor_id="owner", activity="response")
    assert action(c, app, "reveal", actor_id="owner").status_code == 400
    before = (directory / "session.json").read_bytes()
    stale = action(c, app, "reveal", actor_id="reviewer", client_id="other-page")
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "stale_client"
    app.state.recovery_required = True
    assert action(c, app, "reveal", actor_id="reviewer").status_code == 409
    assert (directory / "session.json").read_bytes() == before


def test_next_step_names_recovery_work_preview_and_missing_coverage(tmp_path):
    directory = tmp_path / "work"
    prepare_assignment(
        default_study_dir(),
        "clamp_correct",
        "ordinary",
        "reviewer",
        directory,
        participants=[{"actor_id": "reviewer", "role": "reviewer"}],
        work_scope_declared=True,
        work_requirements=[{"actor_id": "reviewer", "activity": "review"}],
    )
    c, app = client(directory)
    state = c.get("/api/state", params={"client_id": c.scopebench_client_id}).json()
    assert state["next_action"]["target"] == "start"
    started = action(c, app, "start", actor_id="reviewer", activity="review").json()
    assert started["next_action"]["target"] == "pause"
    paused = action(c, app, "pause", actor_id="reviewer").json()
    assert paused["next_action"]["target"] == "preview"
    captured = action(c, app, "submit", status="resolved").json()
    assert captured["next_action"]["target"] == "coverage-status"
    assert captured["next_action"]["actor_id"] == "reviewer"
    app.state.recovery_required = True
    assert (
        c.get("/api/state", params={"client_id": c.scopebench_client_id}).json()["next_action"][
            "target"
        ]
        == "recover"
    )


def test_grouped_coverage_confirms_only_this_person_saved_stages(tmp_path):
    directory = prepared(tmp_path, respondent="owner")
    c, app = client(directory)
    assert action(c, app, "start", actor_id="reviewer", activity="review").status_code == 200
    assert action(c, app, "confirm-recorded", actor_id="reviewer").status_code == 400
    assert action(c, app, "pause", actor_id="reviewer").status_code == 200
    reply = action(c, app, "confirm-recorded", actor_id="reviewer")
    assert reply.status_code == 200, reply.text
    rows = reply.json()["session"]["work_coverage"]
    assert next(r for r in rows if r["actor_id"] == "reviewer")["coverage"] == "recorded"
    assert action(c, app, "confirm-recorded", actor_id="owner").status_code == 400
    assert action(c, app, "confirm-recorded", actor_id="reviewer").status_code == 400
    # An acknowledged unknown is deliberately retained rather than overwritten.
    assert (
        action(
            c,
            app,
            "coverage",
            actor_id="reviewer",
            activity="review",
            coverage="unknown",
            reason="Part of my review was outside the recorder",
        ).status_code
        == 200
    )
    assert action(c, app, "confirm-recorded", actor_id="reviewer").status_code == 400
    assert app.state.recorder.snapshot()["work_coverage"][0]["coverage"] == "unknown"


def test_current_pilot_questions_keep_owner_and_stage_boundaries(tmp_path):
    study = default_study_dir().with_name("software_handoff_pilot_v2")
    directory = tmp_path / "work"
    prepare_assignment(
        study,
        "retry_policy",
        "ordinary",
        "reviewer",
        directory,
        participants=[
            {"actor_id": "reviewer", "role": "reviewer"},
            {"actor_id": "owner", "role": "respondent"},
            {"actor_id": "peer", "role": "maintainer"},
        ],
    )
    c, app = client(directory)
    assert action(c, app, "start", actor_id="reviewer", activity="review").status_code == 200
    assert (
        action(
            c, app, "question", actor_id="reviewer", text="Which cap did the owner select?"
        ).status_code
        == 400
    )
    assert (
        action(c, app, "switch", actor_id="reviewer", activity="clarification").status_code == 200
    )
    reply = action(c, app, "question", actor_id="reviewer", text="Which cap did the owner select?")
    assert reply.status_code == 200
    question = next(e for e in reply.json()["session"]["events"] if e["event_type"] == "question")[
        "event_id"
    ]
    assert action(c, app, "start", actor_id="peer", activity="response").status_code == 200
    assert (
        action(
            c, app, "answer", actor_id="peer", question_id=question, text="I think thirty."
        ).status_code
        == 400
    )
    assert action(c, app, "pause", actor_id="peer").status_code == 200
    assert action(c, app, "start", actor_id="owner", activity="review").status_code == 200
    assert (
        action(
            c, app, "answer", actor_id="owner", question_id=question, text="Thirty seconds."
        ).status_code
        == 400
    )
    assert action(c, app, "switch", actor_id="owner", activity="response").status_code == 200
    assert (
        action(
            c, app, "answer", actor_id="owner", question_id=question, text="Thirty seconds."
        ).status_code
        == 200
    )


def test_recorder_result_and_follow_up_are_bound_and_retryable(tmp_path, monkeypatch):
    from scopebench.handoffs.record import _recording_context
    from scopebench.handoffs.workflow import initialize_run

    directory = prepared(tmp_path)
    initialize_run([directory / "assignment.json"], tmp_path / "run")
    app = create_app(directory / "assignment.json", recording_context=_recording_context(tmp_path))
    c = TestClient(app, base_url="http://127.0.0.1")
    c.scopebench_client_id = uuid.uuid4().hex
    c.scopebench_revision = app.state.recorder.snapshot()["revision"]
    assert action(c, app, "attach").status_code == 200
    assert action(c, app, "continue", target="finish").status_code == 400
    assert action(c, app, "start", actor_id="reviewer", activity="review").status_code == 200
    assert action(c, app, "pause", actor_id="reviewer").status_code == 200
    assert (
        action(
            c, app, "submit", status="unresolved", reason="Need further verification"
        ).status_code
        == 200
    )
    calls = []
    monkeypatch.setattr(
        app.state.launcher,
        "start",
        lambda target, **kwargs: (
            calls.append((target, kwargs)) or {"url": "http://127.0.0.1:50001/", "action": target}
        ),
    )
    body = {
        "action": "continue",
        "target": "finish",
        "operation_id": "continue-once",
        "expected_revision": c.scopebench_revision,
        "client_id": c.scopebench_client_id,
    }
    headers = {"X-ScopeBench-Token": app.state.token}
    first = c.post("/api/action", json=body, headers=headers)
    assert first.status_code == 200 and first.json()["launch"]["url"] == "http://127.0.0.1:50001/"
    assert (
        c.post("/api/action", json=body, headers=headers).json()["launch"] == first.json()["launch"]
    )
    assert calls == [("finish", {"directory": tmp_path})]
    assert (
        c.post("/api/action", json={**body, "target": "assess"}, headers=headers).status_code == 409
    )
    response = action(c, app, "continue", target="summary")
    assert response.status_code == 200, response.text
    url = response.json()["launch"]["url"]
    page = c.get(url)
    assert page.status_code == 200 and "ScopeBench" in page.text
    evidence = c.get(url.removesuffix("summary.html") + "report/report.json")
    assert (
        evidence.status_code == 200 and evidence.json()["conditions"][0]["assigned_attempts"] == 1
    )
    assert (
        c.get(url.removesuffix("summary.html") + "report/../work/assignment.json").status_code
        == 404
    )
    assert (
        c.get(url.removesuffix("summary.html") + "report/inputs/sessions.json").status_code == 200
    )


def test_real_http_browser_draft_save_inspect_pause_and_capture(local_http):
    http = local_http
    path = http.directory / "workspace/solution.py"
    old = path.read_bytes()
    initial_hash = hashlib.sha256(old).hexdigest()
    draft = old.decode() + "\n# Reviewed draft for synthetic software acceptance.\n"
    request = {"actor_id": "reviewer", "source": draft, "expected_artifact_hash": initial_hash}
    assert http.send("save-draft", **request).status == 400
    assert http.send("start", actor_id="reviewer", activity="review").status == 200
    assert http.send("reveal", actor_id="reviewer").status == 200
    assert http.send("save-draft", client_id="other-page", **request).status == 409
    assert http.send("save-draft", **{**request, "source": "x" * 65537}).status == 400
    saved = http.send("save-draft", **request)
    assert saved.status == 200, saved.body
    state = json.loads(saved.body)
    assert state["material"] == "draft" and state["artifact"] == draft
    assert state["participant"]["title"] and state["participant"]["task"]
    assert path.read_text() == draft
    active_preview = json.loads(http.send("preview", actor_id="reviewer").body)
    assert active_preview["artifact"] == draft
    assert http.send("pause", actor_id="reviewer").status == 200
    submitted = http.send(
        "submit", status="resolved", expected_artifact_hash=active_preview["artifact_hash"]
    )
    assert submitted.status == 200, submitted.body
    capture_hash = json.loads(submitted.body)["session"]["submitted_artifact_hash"]
    captured = http.directory / "artifacts" / (capture_hash + ".py")
    assert captured.read_text() == draft
    path.write_text("# Later external editor change\n")
    assert captured.read_text() == draft
    assert http.send("save-draft", **request).status == 400
    assert path.read_text() == "# Later external editor change\n"


def test_draft_save_retains_partial_write_and_reconciles_exact_operation(tmp_path, monkeypatch):
    directory = prepared(tmp_path)
    c, app = client(directory)
    assert action(c, app, "start", actor_id="reviewer", activity="review").status_code == 200
    path = directory / "workspace/solution.py"
    original = path.read_bytes()
    draft = original.decode() + "\n# Draft operation recovery\n"
    body = {
        "action": "save-draft",
        "actor_id": "reviewer",
        "source": draft,
        "expected_artifact_hash": hashlib.sha256(original).hexdigest(),
        "expected_revision": c.scopebench_revision,
        "client_id": c.scopebench_client_id,
        "operation_id": "draft-save-once",
    }
    headers = {"X-ScopeBench-Token": app.state.token}
    append = app.state.recorder.append_batch

    def lose_receipt(*args, **kwargs):
        raise OSError("Synthetic interruption after workspace replacement")

    monkeypatch.setattr(app.state.recorder, "append_batch", lose_receipt)
    before = (directory / "session.json").read_bytes()
    first = c.post("/api/action", json=body, headers=headers)
    assert first.status_code == 503
    assert first.json()["detail"]["code"] == "draft_save_unconfirmed"
    assert path.read_text() == draft
    assert (directory / "session.json").read_bytes() == before
    monkeypatch.setattr(app.state.recorder, "append_batch", append)
    reconciled = c.post("/api/action", json=body, headers=headers)
    assert reconciled.status_code == 200, reconciled.text
    after = (directory / "session.json").read_bytes()
    assert c.post("/api/action", json=body, headers=headers).status_code == 200
    assert (directory / "session.json").read_bytes() == after
    # An external edit after the completed operation is never overwritten by retry.
    path.write_text("# A later saved change\n")
    assert c.post("/api/action", json=body, headers=headers).status_code == 200
    assert path.read_text() == "# A later saved change\n"
    assert len(list((directory / "draft-operations").iterdir())) == 1


def test_draft_save_refuses_stale_hash_and_linked_workspace(tmp_path):
    directory = prepared(tmp_path)
    c, app = client(directory)
    assert action(c, app, "start", actor_id="reviewer", activity="repair").status_code == 200
    path = directory / "workspace/solution.py"
    original = path.read_bytes()
    fingerprint = hashlib.sha256(original).hexdigest()
    path.write_text("# External save before browser write\n")
    before = (directory / "session.json").read_bytes()
    assert (
        action(
            c,
            app,
            "save-draft",
            actor_id="reviewer",
            source="def clamp(x): return x\n",
            expected_artifact_hash=fingerprint,
        ).status_code
        == 409
    )
    assert path.read_text() == "# External save before browser write\n"
    outside = tmp_path / "outside.py"
    outside.write_bytes(original)
    path.unlink()
    path.symlink_to(outside)
    assert (
        action(
            c,
            app,
            "save-draft",
            actor_id="reviewer",
            source="changed\n",
            expected_artifact_hash=fingerprint,
        ).status_code
        == 400
    )
    assert outside.read_bytes() == original
    assert (directory / "session.json").read_bytes() == before
