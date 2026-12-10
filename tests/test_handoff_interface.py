"""Local recording, source binding and offline replay integration checks."""

from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from scopebench.handoffs.cli import demo, main, replay_report
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.study import default_study_dir, prepare_assignment
from scopebench.handoffs.web import create_app


def prepared(tmp_path):
    directory = tmp_path / "work"
    prepare_assignment(default_study_dir(), "clamp_correct", "ordinary", "reviewer", directory)
    return directory


def client(directory, respondent=None):
    app = create_app(directory / "assignment.json", respondent=respondent)
    return TestClient(app, base_url="http://127.0.0.1"), app


def action(c, app, operation, **kwargs):
    return c.post(
        "/api/action",
        json={"action": operation, **kwargs},
        headers={"X-ScopeBench-Token": app.state.token},
    )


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
    directory = prepared(tmp_path)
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
    assert session["timing_complete"]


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


def test_offline_demo_is_fixture_only_and_replays_immutable_records(tmp_path):
    out = tmp_path / "demo"
    demo(out)
    report = replay_report(out)
    assert report["evidence_kind"] == "fixture"
    with pytest.raises(FileExistsError):
        demo(out)
    (out / "report.md").write_text("altered")
    with pytest.raises(ValueError, match="frozen file changed"):
        replay_report(out)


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
        "--assessor",
        "assessor",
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
    assert (
        main(
            [
                "assess",
                *common,
                "--accepted",
                "--rationale",
                "Acceptance criteria checked against source and tests",
                "--independent",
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
    replay_report(tmp_path / "report")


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
                "--out",
                str(tmp_path / "assessment.json"),
            ]
        )
        == 0
    )
    assert json.loads((tmp_path / "assessment.json").read_text())["artifact_hash"] == digest
