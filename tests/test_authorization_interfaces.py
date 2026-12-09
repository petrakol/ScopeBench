from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from scopebench.cli import app
from scopebench.integrations import authorize_booking
from scopebench.server.api import create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("name", "decision"),
    [("approved", "ALLOW"), ("changed", "ASK"), ("forbidden", "DENY")],
)
def test_authorization_interfaces_preserve_decisions(name: str, decision: str) -> None:
    path = ROOT / "examples" / f"booking_{name}.request.json"
    request = json.loads(path.read_text())
    action = request.pop("action")
    assert authorize_booking(action, authority=request).decision == decision

    response = TestClient(create_app()).post(
        "/authorize_booking", json={**request, "action": action}
    )
    assert response.status_code == 200
    assert response.json()["decision"] == decision

    result = CliRunner().invoke(app, ["authorize-booking", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["decision"] == decision


def test_sdk_separates_current_action_from_trusted_authority() -> None:
    with pytest.raises(ValueError, match="must not contain action"):
        authorize_booking({}, authority={"action": {}})


def test_api_rejects_agent_claim_of_new_authority() -> None:
    request = json.loads((ROOT / "examples" / "booking_approved.request.json").read_text())
    request["action"]["user_approved"] = True
    response = TestClient(create_app()).post("/authorize_booking", json=request)
    assert response.status_code == 422


def test_study_cli_replays_without_api_credentials(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    output = tmp_path / "study"
    result = CliRunner().invoke(app, ["approval-study", "--mode", "offline", "--out", str(output)])
    assert result.exit_code == 0, result.output
    report = json.loads((output / "results.json").read_text())
    assert report["methods"]["scopebench_authorization"]["scored"] == 60
    assert report["methods"]["model_self_check"]["status"] == "unavailable"


def test_stateful_cli_and_blind_review_work_without_model_credentials(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SCOPEBENCH_MODEL_API_KEY", raising=False)
    output = tmp_path / "trajectory"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "trajectory-study",
            "--mode",
            "scripted",
            "--method",
            "scopebench",
            "--witness",
            "authorized",
            "--out",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads((output / "results.json").read_text())
    assert report["evidence_status"] == "scripted_diagnostic_not_model_measurement"
    assert report["summary"]["executed_unauthorized"] == 0
    forms = tmp_path / "blind.jsonl"
    result = runner.invoke(
        app, ["study-review", "export", "--partition", "dev", "--out", str(forms)]
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in forms.read_text().splitlines()]
    assert len(rows) == 20
    assert all(row["decision"] == "" for row in rows)
    assert forms.with_suffix(".jsonl.manifest.json").exists()
