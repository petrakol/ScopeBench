"""An observation correction keeps the blind original and its evidence boundary."""

import json
from fastapi.testclient import TestClient
from test_pilot import pilot_report
from scopebench.handoffs.reference import ReferenceWorkspace, create_app


def test_observer_correction_keeps_original_and_cannot_be_a_blind_pass(tmp_path):
    report, observation = pilot_report(tmp_path)
    original = ReferenceWorkspace(report, tmp_path / "worksheets")
    original.update("lock", 0, observation)
    before = {
        p.relative_to(original.directory): p.read_bytes()
        for p in original.directory.rglob("*")
        if p.is_file()
    }
    revised = original.correction(1, "Original paper clock says 62 seconds.")
    state = revised.state()
    assert state["reference"]["schema_version"] == "scopebench.pilot.reference.v2"
    assert state["reference"]["correction"]["comparison_previously_disclosed"] is True
    assert (
        original.correction(1, "Original paper clock says 62 seconds.").directory
        == revised.directory
    )
    supplied = state["reference"]
    supplied["observations"][0]["reference_seconds"] = 62
    revised.update("lock", 0, supplied)
    diagnostic = json.loads((revised.directory / "result/diagnostic.json").read_text())
    assert diagnostic["status"] != "within_supplied_tolerances"
    assert before == {
        p.relative_to(original.directory): p.read_bytes()
        for p in original.directory.rglob("*")
        if p.is_file()
    }


def test_observer_correction_http_retries_current_draft_without_a_second_copy(tmp_path):
    report, observation = pilot_report(tmp_path)
    original = ReferenceWorkspace(report, tmp_path / "worksheets")
    original.update("lock", 0, observation)
    app = create_app(original)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        body = {
            "action": "correct",
            "revision": 1,
            "reference": {"reason": "Transcription correction from original clock."},
        }
        headers = {"x-scopebench-token": app.state.token}
        first = client.post("/api/action", json=body, headers=headers)
        assert first.status_code == 200, first.text
        assert client.post("/api/action", json=body, headers=headers).json() == first.json()
        assert first.json()["directory"] != str(original.directory)
        assert client.get("/api/state").json() == first.json()
        for invalid in [None, 42, True, {}]:
            rejected = client.post(
                "/api/action", json=body | {"reference": {"reason": invalid}}, headers=headers
            )
            assert rejected.status_code == 409
            assert client.get("/api/state").json() == first.json()
