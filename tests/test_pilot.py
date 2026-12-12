"""Authored pilot probes and strict diagnostics for synthetic timing-reference inputs."""

import json
from pathlib import Path

import pytest

from scopebench.handoffs.cli import replay_report, write_report
from scopebench.handoffs.pilot import diagnose_pilot
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.storage import atomic_new_json
from scopebench.handoffs.study import file_hash, load_study, participant_view, prepare_assignment
from scopebench.handoffs.verification import verify_artifact
from scopebench.handoffs.web import checkpoint_artifact
from scopebench.handoffs.workflow import collection_receipt, initialize_run

PACK = Path(__file__).resolve().parents[1] / "studies/software_handoff_pilot_v2"
LIMITS = {
    "max_absolute_timing_error_seconds": 2,
    "max_missing_actor_stages": 0,
    "max_recording_burden_seconds": 5,
}


def pilot_report(tmp_path, *, with_plan=True, declared=True, limits=None):
    limits = LIMITS if limits is None else limits
    work = tmp_path / "work"
    assignment = prepare_assignment(
        None, "clamp_correct", "ordinary", "reviewer", work, work_scope_declared=declared
    )
    plan = tmp_path / "plan.json"
    atomic_new_json(plan, {"pilot": {"predeclared_tolerances": limits}})
    run = initialize_run([work / "assignment.json"], tmp_path / "run", plan if with_plan else None)
    recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
    recorder.start("reviewer", "review", at=100)
    recorder.pause("reviewer", at=160)
    recorder.declare_coverage("reviewer", "review", "recorded", "synthetic test coverage", at=161)
    artifact = checkpoint_artifact(work / "assignment.json", assignment)
    recorder.submit("resolved", artifact_hash=artifact, at=162)
    report = tmp_path / "report"
    write_report(
        [assignment],
        [json.loads((work / "session.json").read_text())],
        [],
        report,
        collection_receipt=collection_receipt(run, tmp_path / "run/run.json"),
    )
    reference = {
        "schema_version": "scopebench.pilot.reference.v1",
        "source_report_manifest_sha256": file_hash(report / "manifest.json"),
        "observer_id": "synthetic-observer",
        "timing_reference_description": "synthetic independent-clock software fixture",
        "permission_reference": "synthetic test permission",
        "predeclared_tolerances": dict(limits),
        "observations": [
            {
                "assignment_id": assignment["assignment_id"],
                "actor_id": "reviewer",
                "activity": "review",
                "reference_seconds": 61,
                "recording_burden_seconds": 3,
                "omitted_work_reason": None,
            }
        ],
    }
    return report, reference


def diagnose(tmp_path, report, reference):
    source = tmp_path / "reference.json"
    source.write_text(json.dumps(reference))
    out = diagnose_pilot(report, source, tmp_path / "diagnostics")
    return json.loads((out / "diagnostic.json").read_text()), out


def test_pilot_pack_has_matched_information_and_real_fixed_check_differences(tmp_path):
    study = load_study(PACK)
    assert study["study_id"] == "software_handoff_pilot_v2"
    assert len(study["cases"]) == 3
    for case in study["cases"]:
        packets = [
            participant_view(study, case["case_id"], c["condition_id"]) for c in study["conditions"]
        ]
        for field in ("task", "acceptance_criteria", "available_evidence", "source"):
            assert len({json.dumps(p[field]) for p in packets}) == 1
        result = verify_artifact(
            PACK, case["case_id"], PACK / case["source_path"], allow_execution=True
        )
        assert result["verification_status"] == "completed"
        assert result["accepted"] is (case["case_id"] == "retry_clean")
        if case["case_id"] == "retry_policy":
            assert all("30 seconds" not in p["task"] + p["handoff"] for p in packets)
    alternate = tmp_path / "alternate.py"
    alternate.write_text(
        (PACK / "candidates/retry_clean.py")
        .read_text()
        .replace("min(delay, 30)", "delay if delay < 30 else 30")
    )
    assert verify_artifact(PACK, "retry_repair", alternate, allow_execution=True)["accepted"]
    mapping = json.loads((PACK / "criterion_map.json").read_text())
    checks = {
        c["check_id"]
        for c in json.loads((PACK / "graders/retry_decision.json").read_text())["checks"]
    }
    assert all(set(row["check_ids"]) <= checks for row in mapping["criteria"].values())


def test_pilot_diagnostic_uses_bound_actual_inputs_and_preserves_report(tmp_path):
    report, reference = pilot_report(tmp_path)
    before = {p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()}
    value, out = diagnose(tmp_path, report, reference)
    assert value["status"] == "within_supplied_tolerances"
    assert set(value["comparison"].values()) == {"met"}
    assert value["maximum_absolute_discrepancy_seconds"] == 1
    assert value["recording_burden_seconds"] == 3
    assert value["tolerances_bound_to_collection_plan"]
    assert value["reference_independence_authenticated"] is False
    assert (out / "reference.json").is_file() and (out / "diagnostic.md").is_file()
    assert before == {
        p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()
    }
    replay_report(report)


@pytest.mark.parametrize(
    "missing",
    [
        "observations",
        "reference_seconds",
        "recording_burden_seconds",
        "tolerances",
        "scope",
        "plan",
    ],
)
def test_pilot_missing_evidence_and_unsealed_tolerances_remain_inconclusive(tmp_path, missing):
    report, reference = pilot_report(
        tmp_path, with_plan=missing != "plan", declared=missing != "scope"
    )
    if missing == "observations":
        reference["observations"] = []
    elif missing in {"reference_seconds", "recording_burden_seconds"}:
        reference["observations"][0][missing] = None
    elif missing == "tolerances":
        reference["predeclared_tolerances"]["max_absolute_timing_error_seconds"] = None
        # A supplied post-collection change cannot replace the sealed plan.
        with pytest.raises(ValueError, match="differ from the sealed"):
            diagnose(tmp_path, report, reference)
        return
    value, _ = diagnose(tmp_path, report, reference)
    assert value["status"] == "inconclusive"
    assert "unknown" in value["comparison"].values()


def test_pilot_detects_omitted_person_and_exceeded_burden(tmp_path):
    report, reference = pilot_report(tmp_path)
    reference["observations"].append(
        reference["observations"][0]
        | {
            "actor_id": "respondent",
            "activity": "response",
            "reference_seconds": 20,
            "recording_burden_seconds": 4,
            "omitted_work_reason": "synthetic omitted actor",
        }
    )
    value, _ = diagnose(tmp_path, report, reference)
    assert value["status"] == "repair_required"
    assert value["observed_omitted_actor_stages"] == 1
    assert value["comparison"]["coverage"] == "exceeded"
    assert value["comparison"]["burden"] == "exceeded"
    assert any(not r["actor_in_recorded_roster"] for r in value["observations"])


@pytest.mark.parametrize(
    "fault",
    ["manifest", "duplicate", "assignment", "permission", "negative", "boolean", "unknown_field"],
)
def test_pilot_refuses_ambiguous_mismatched_or_invalid_reference_before_writes(tmp_path, fault):
    report, reference = pilot_report(tmp_path)
    if fault == "manifest":
        reference["source_report_manifest_sha256"] = "0" * 64
    elif fault == "duplicate":
        reference["observations"] *= 2
    elif fault == "assignment":
        reference["observations"][0]["assignment_id"] = "not-assigned"
    elif fault == "permission":
        reference["permission_reference"] = ""
    elif fault == "negative":
        reference["observations"][0]["reference_seconds"] = -1
    elif fault == "boolean":
        reference["predeclared_tolerances"]["max_missing_actor_stages"] = True
    else:
        reference["observations"][0]["silently_skip"] = True
    with pytest.raises(ValueError):
        diagnose(tmp_path, report, reference)
    assert not (tmp_path / "diagnostics").exists()


@pytest.mark.parametrize("metric", ["burden", "coverage", "timing"])
def test_known_bound_failure_survives_unknown_remaining_cells(tmp_path, metric):
    report, reference = pilot_report(tmp_path)
    observed = reference["observations"][0]
    reference["observations"].append(
        observed
        | {
            "actor_id": "unknown-person",
            "reference_seconds": None,
            "recording_burden_seconds": None,
        }
    )
    if metric == "burden":
        observed["recording_burden_seconds"] = 10
    elif metric == "coverage":
        reference["observations"].append(
            observed | {"actor_id": "omitted-person", "reference_seconds": 10}
        )
    else:
        observed["reference_seconds"] = 70
    value, out = diagnose(tmp_path, report, reference)
    assert value["status"] == "repair_required"
    assert value["comparison"][metric] == "exceeded"
    assert value["missing_reference_actor_stages"] == 1
    assert value["covered_assignment_count"] == 1
    assert value["covered_assignment_ids"] == [observed["assignment_id"]]
    assert "not a per-person ceiling" in (out / "diagnostic.md").read_text()
    assert value["known_timing_discrepancy_cell_count"] == 1


@pytest.mark.parametrize("burden", [3, 5])
def test_incomplete_bound_below_or_equal_to_ceiling_stays_unknown(tmp_path, burden):
    report, reference = pilot_report(tmp_path)
    reference["observations"][0]["recording_burden_seconds"] = burden
    reference["observations"].append(
        reference["observations"][0]
        | {
            "actor_id": "unknown-person",
            "reference_seconds": None,
            "recording_burden_seconds": None,
        }
    )
    value, _ = diagnose(tmp_path, report, reference)
    assert value["status"] == "inconclusive"
    assert value["comparison"]["burden"] == "unknown"
    assert value["recording_burden_seconds"] is None
    assert value["recording_burden_seconds_lower_bound"] == burden


def test_unbound_failure_and_incomplete_timing_difference_are_unknown(tmp_path):
    report, reference = pilot_report(tmp_path / "unbound", with_plan=False)
    reference["observations"][0]["recording_burden_seconds"] = 10
    value, _ = diagnose(tmp_path / "unbound", report, reference)
    assert value["status"] == "inconclusive"
    assert set(value["comparison"].values()) == {"unknown"}
    report, reference = pilot_report(tmp_path / "incomplete", declared=False)
    reference["observations"][0]["reference_seconds"] = 1000
    value, _ = diagnose(tmp_path / "incomplete", report, reference)
    assert value["comparison"]["timing"] == "unknown"
    assert value["maximum_absolute_discrepancy_seconds"] is None
    assert value["observations"][0]["absolute_discrepancy_seconds"] is None


def test_bound_unknown_tolerance_cannot_establish_passing_pilot(tmp_path):
    limits = dict(LIMITS, max_absolute_timing_error_seconds=None)
    report, reference = pilot_report(tmp_path, limits=limits)
    value, _ = diagnose(tmp_path, report, reference)
    assert value["tolerances_bound_to_collection_plan"] is True
    assert value["status"] == "inconclusive"
    assert value["comparison"]["timing"] == "unknown"


def test_observer_workspace_hides_recorder_times_and_locks_exact_reference(tmp_path):
    from scopebench.handoffs.reference import ReferenceWorkspace

    report, supplied = pilot_report(tmp_path)
    before = {p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()}
    workspace = ReferenceWorkspace(report, tmp_path / "worksheets")
    initial = workspace.state()
    assert initial["revision"] == 0 and not initial["locked"]
    assert initial["reference"]["observer_id"] == ""
    assert initial["reference"]["observations"][0]["reference_seconds"] is None
    assert "recorded_seconds" not in json.dumps(initial)
    assert initial["reference"]["predeclared_tolerances"] == LIMITS
    supplied["observations"].append(
        supplied["observations"][0]
        | {
            "actor_id": "not-recorded",
            "activity": "response",
            "reference_seconds": 20,
            "recording_burden_seconds": None,
            "omitted_work_reason": "test omitted response",
        }
    )
    saved = workspace.update("save", 0, supplied)
    assert saved["revision"] == 1
    assert workspace.update("save", 0, supplied) == saved
    reopened = ReferenceWorkspace(report, tmp_path / "unused", workspace.directory)
    assert reopened.state() == saved
    with pytest.raises(ValueError, match="changed"):
        workspace.update("save", 0, supplied | {"observer_id": "another"})
    locked = reopened.update("lock", 1, supplied)
    assert locked["locked"] and locked["result_url"] == "/result"
    result = workspace.directory / "result"
    diagnostic = json.loads((result / "diagnostic.json").read_text())
    assert diagnostic["status"] == "repair_required"
    assert diagnostic["observed_omitted_actor_stages"] == 1
    assert "The recorder needs repair." in (result / "diagnostic.html").read_text()
    assert "not-recorded" in (result / "diagnostic.html").read_text()
    assert reopened.update("lock", 1, supplied) == locked
    with pytest.raises(ValueError, match="locked"):
        reopened.update("save", 2, supplied)
    assert before == {
        p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()
    }


def test_observer_workspace_refuses_changed_thresholds_manifest_and_ambiguous_draft(tmp_path):
    from scopebench.handoffs.reference import ReferenceWorkspace

    report, supplied = pilot_report(tmp_path)
    workspace = ReferenceWorkspace(report, tmp_path / "worksheets")
    before = (workspace.directory / "draft.json").read_bytes()
    for value in [
        supplied | {"source_report_manifest_sha256": "0" * 64},
        supplied | {"predeclared_tolerances": LIMITS | {"max_missing_actor_stages": 1}},
        supplied | {"observations": []},
        supplied | {"observations": [supplied["observations"][0] | {"reference_seconds": True}]},
    ]:
        with pytest.raises(ValueError):
            workspace.update("lock", 0, value)
        assert (workspace.directory / "draft.json").read_bytes() == before
    path = workspace.directory / "draft.json"
    path.write_text('{"schema_version":"x","schema_version":"y"}')
    with pytest.raises(ValueError, match="duplicate"):
        ReferenceWorkspace(report, tmp_path / "unused", workspace.directory)


def test_observer_lock_can_recover_diagnostic_failure_without_revising_reference(
    tmp_path, monkeypatch
):
    from scopebench.handoffs import reference as module

    report, supplied = pilot_report(tmp_path)
    workspace = module.ReferenceWorkspace(report, tmp_path / "worksheets")
    original = module.diagnose_pilot
    monkeypatch.setattr(
        module, "diagnose_pilot", lambda *args: (_ for _ in ()).throw(OSError("interrupted"))
    )
    with pytest.raises(OSError, match="interrupted"):
        workspace.update("lock", 0, supplied)
    locked_bytes = (workspace.directory / "draft.json").read_bytes()
    assert workspace.state()["locked"] and workspace.state()["result_url"] is None
    monkeypatch.setattr(module, "diagnose_pilot", original)
    assert workspace.update("lock", 0, supplied)["result_url"] == "/result"
    assert (workspace.directory / "draft.json").read_bytes() == locked_bytes


def test_observer_worksheet_http_refuses_cross_origin_tokens_ambiguous_and_large_requests(tmp_path):
    import http.client
    import socket
    import threading

    import uvicorn
    from scopebench.handoffs.reference import ReferenceWorkspace, create_app

    report, supplied = pilot_report(tmp_path)
    workspace = ReferenceWorkspace(report, tmp_path / "worksheets")
    app = create_app(workspace)
    ready = threading.Event()

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = Server(
            uvicorn.Config(app, access_log=False, log_level="error", timeout_graceful_shutdown=1)
        )
        thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
        thread.start()

        def request(method, path, body=None, headers=None):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                connection.request(method, path, body, headers or {})
                response = connection.getresponse()
                return response.status, response.read().decode()
            finally:
                connection.close()

        try:
            assert ready.wait(3) and server.started
            assert request("GET", "/", headers={"Host": "evil.example"})[0] == 403
            assert request("GET", "/", headers={"Host": "["})[0] == 403
            assert request("GET", "/result")[0] == 409
            payload = json.dumps({"action": "lock", "revision": 0, "reference": supplied})
            assert request("POST", "/api/action", payload)[0] == 403
            headers = {"X-ScopeBench-Token": app.state.token, "Origin": f"http://127.0.0.1:{port}"}
            assert (
                request(
                    "POST", "/api/action", payload, headers | {"Origin": "https://evil.example"}
                )[0]
                == 403
            )
            assert (
                request("POST", "/api/action", '{"action":"save","action":"lock"}', headers)[0]
                == 409
            )
            assert request("POST", "/api/action", "x" * 262145, headers)[0] == 409
            assert workspace.state()["revision"] == 0
            status, page = request("GET", "/")
            assert status == 200 and "Recorder times and discrepancies remain hidden" in page
            status, value = request("POST", "/api/action", payload, headers)
            assert status == 200 and json.loads(value)["locked"]
            assert request("GET", "/result")[0] == 200
        finally:
            server.should_exit = True
            thread.join(3)
            assert not thread.is_alive()
