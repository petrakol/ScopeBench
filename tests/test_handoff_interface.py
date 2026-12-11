"""Local recording, source binding and offline replay integration checks."""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import socket
import threading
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
    return TestClient(app, base_url="http://127.0.0.1"), app


def action(c, app, operation, **kwargs):
    return c.post(
        "/api/action",
        json={"action": operation, **kwargs},
        headers={"X-ScopeBench-Token": app.state.token},
    )


@pytest.fixture
def local_http(tmp_path):
    """Exercise the actual socket boundary with event-based startup and teardown."""
    directory = prepared(tmp_path)
    app = create_app(directory / "assignment.json")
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
                    body=json.dumps(payload) if payload is not None else None,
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
            yield SimpleNamespace(
                request=request,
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
    headers = {"X-ScopeBench-Token": http.token, "Origin": http.origin}

    def send(action, **fields):
        return http.request("POST", "/api/action", {"action": action, **fields}, headers)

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
    assert "acceptance_criteria" in state["participant"]
    assert "grader" not in json.dumps(state["participant"])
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
    assert report["schema_version"] == "scopebench.handoff.report.v3"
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
    assert manifest["schema_version"] == "scopebench.handoff.report_manifest.v3"
    assert set(manifest["analysis_code"]) == {"analysis.py", "records.py", "outcomes.py"}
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
    preview = c.get("/api/state").json()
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
    action(c, app, "start", actor_id="reviewer", activity="review")
    second = action(c, app, "attach", client_id="second-tab")
    assert second.json()["recovery_required"]
    heartbeat = action(c, app, "heartbeat", actor_id="reviewer")
    assert heartbeat.status_code == 409
    assert heartbeat.json()["detail"]["code"] == "recovery_required"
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
