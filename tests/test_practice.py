"""Public practice journey and its deliberately local evidence boundary."""

import hashlib
import json
from pathlib import Path

import pytest

from scopebench.cli import main
from scopebench.handoffs import practice


def exercise(monkeypatch, tmp_path, *answers):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    script = iter(answers)

    def answer(prompt):
        result = next(script)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr("builtins.input", answer)
    return main(["handoff", "practice", "--out", str(tmp_path)])


def receipt(root):
    path = next(root.glob("review-*/receipt.json"))
    return json.loads(path.read_text()), path.parent


@pytest.mark.parametrize("cap,passed", [("30", 6), ("10", 3)])
def test_practice_lookup_and_repair_are_bound_to_actual_checks(tmp_path, monkeypatch, cap, passed):
    assert exercise(monkeypatch, tmp_path, "", "p", "c", cap, "s", "y") == 0
    data, run = receipt(tmp_path)
    assert data["schema_version"] == "scopebench.practice.v1"
    assert data["policy_lookup"] == "The selected maximum delay is 30 seconds."
    assert data["fixed_checks"] == f"{passed} of 6 passed"
    assert sum(check["passed"] for check in data["check_details"]) == passed
    if cap == "10":
        assert data["first_failed_example"] == "At attempt 5, the code should return 16 seconds."
    else:
        assert data["first_failed_example"] is None
    assert data["reviewer_seconds"] == sum(t["duration_seconds"] for t in data["intervals"])
    assert [t["activity"] for t in data["intervals"]] == ["review", "repair", "review"]
    assert data["human_assessment"] == "unassessed" and data["team_effort_seconds"] is None
    assert (
        hashlib.sha256((run / "submitted.py").read_bytes()).hexdigest()
        == data["submitted_artifact_hash"]
    )
    assert hashlib.sha256((run / "original.py").read_bytes()).hexdigest() == data["source_hash"]
    assert not list(run.rglob("assignment.json")) and not list(run.rglob("session.json"))


def test_practice_can_finish_without_execution_or_human_respondent(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unresolved or declined checks must never execute code")

    monkeypatch.setattr(practice, "verify_artifact", forbidden)
    assert exercise(monkeypatch, tmp_path, "", "b", "", "u", "need policy owner") == 0
    data, first = receipt(tmp_path)
    first_bytes = (first / "receipt.json").read_bytes()
    assert data["unresolved_reason"] == "need policy owner"
    assert data["policy_lookup"] is None and data["decision"] == "Left unresolved"
    assert len(data["intervals"]) == 2
    assert exercise(monkeypatch, tmp_path, "", "s", "") == 0
    (second,) = set(tmp_path.glob("review-*")) - {first}
    preserved = json.loads((second / "receipt.json").read_text())
    assert (
        preserved["fixed_checks"] == "Skipped" and preserved["decision"] == "Submitted for checking"
    )
    assert (first / "receipt.json").read_bytes() == first_bytes


def test_practice_interruption_and_declined_start(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "q") == 0
    assert not list(tmp_path.iterdir())
    assert exercise(monkeypatch, tmp_path, "", "c", KeyboardInterrupt()) == 130
    data, run = receipt(tmp_path)
    assert data["submitted_artifact_hash"] is None and not (run / "submitted.py").exists()
    assert data["decision"] == "Stopped before submission"
    assert [i["activity"] for i in data["intervals"]] == ["review", "repair"]


def test_noninteractive_practice_offers_demo_before_any_recording(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["handoff", "practice", "--out", str(tmp_path)]) == 2
    assert "quickstart --no-open" in capsys.readouterr().err
    assert not list(Path(tmp_path).iterdir())
