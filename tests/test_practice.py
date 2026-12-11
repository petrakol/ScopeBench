"""Public practice journey and its deliberately local evidence boundary."""

import copy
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
    choices = ("", "p", "c", cap) + (("k",) if cap != "30" else ()) + ("s", "y", "f")
    assert exercise(monkeypatch, tmp_path, *choices) == 0
    data, run = receipt(tmp_path)
    assert data["schema_version"] == "scopebench.practice.v2"
    assert data["policy_lookup"] == "The selected maximum delay is 30 seconds."
    assert data["fixed_checks"] == f"{passed} of 6 passed"
    assert sum(check["passed"] for check in data["check_details"]) == passed
    if cap == "10":
        assert data["first_failed_example"] == (
            "At attempt 5, the code should return 16 seconds. With your selected setting, "
            "the wait is 10 seconds; the requirement expects 16 seconds."
        )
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
    assert exercise(monkeypatch, tmp_path, "", "b", "", "u", "need policy owner", "f") == 0
    data, first = receipt(tmp_path)
    first_bytes = (first / "receipt.json").read_bytes()
    assert data["unresolved_reason"] == "need policy owner"
    assert data["policy_lookup"] is None and data["decision"] == "Left unresolved"
    assert len(data["intervals"]) == 2
    assert exercise(monkeypatch, tmp_path, "", "s", "", "f") == 0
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


def resume_exercise(monkeypatch, root, *answers):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    script = iter(answers)

    def answer(prompt):
        value = next(script)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", answer)
    return practice.practice(root.parent, resume=root)


def latest_receipt(run):
    return json.loads(sorted((run / "receipts").glob("*.json"))[-1].read_text())


def test_failed_submission_can_be_repaired_in_the_same_exercise(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "s", "y", "r", "p", "c", "30", "s", "y", "f") == 0
    data, run = receipt(tmp_path)
    assert len(data["submissions"]) == 2
    assert [c["summary"] for c in data["check_history"]] == ["4 of 6 passed", "6 of 6 passed"]
    assert len({c["artifact_hash"] for c in data["check_history"]}) == 2
    assert data["reviewer_seconds"] == sum(i["duration_seconds"] for i in data["intervals"])
    assert {i["submission_ordinal"] for i in data["intervals"]} == {1, 2}
    for item in data["submissions"]:
        raw = (run / "artifacts" / f"{item['artifact_hash']}.py").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item["artifact_hash"]
    assert data["fixed_checks"] == "6 of 6 passed"
    assert data["team_effort_seconds"] is None


def test_resume_preserves_cap_draft_and_prior_receipt(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "c", "17", KeyboardInterrupt()) == 130
    first, run = receipt(tmp_path)
    original_receipt = (run / "receipt.json").read_bytes()
    original_history = {p.name: p.read_bytes() for p in (run / "checkpoints").glob("*.json")}
    context = json.loads(sorted((run / "checkpoints").glob("*.json"))[-1].read_text())
    assert "min(2 ** (attempt - 1), 17)" in context["draft"]
    assert resume_exercise(monkeypatch, run, "", "s", "y", "f") == 0
    data = latest_receipt(run)
    assert data["selected_cap_seconds"] == 17
    assert data["fixed_checks"] == "4 of 6 passed"
    assert (run / "receipt.json").read_bytes() == original_receipt
    for name, content in original_history.items():
        assert (run / "checkpoints" / name).read_bytes() == content
    # Separate invocations yield separate closed intervals, never a span across downtime.
    assert len(data["intervals"]) == len(first["intervals"]) + 1
    assert data["reviewer_seconds"] >= first["reviewer_seconds"]


def test_completed_exercise_can_resume_for_another_immutable_submission(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "s", "y", "f") == 0
    first, run = receipt(tmp_path)
    original = copy.deepcopy(first)
    original_artifacts = {p.name: p.read_bytes() for p in (run / "artifacts").iterdir()}
    assert resume_exercise(monkeypatch, run, "", "r", "c", "30", "s", "y", "f") == 0
    data = latest_receipt(run)
    assert len(data["submissions"]) == 2
    assert data["fixed_checks"] == "6 of 6 passed"
    assert json.loads((run / "receipt.json").read_text()) == original
    assert all(
        (run / "artifacts" / name).read_bytes() == raw for name, raw in original_artifacts.items()
    )


def test_hard_interruption_requires_explicit_checkpoint_recovery(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "c", "17", KeyboardInterrupt()) == 130
    _, run = receipt(tmp_path)
    checkpoints = sorted((run / "checkpoints").glob("*.json"))
    # Model the process dying after its last durable action, before its graceful pause.
    checkpoints[-1].unlink()
    context = json.loads(sorted((run / "checkpoints").glob("*.json"))[-1].read_text())
    assert context["session"]["events"][-1]["event_type"] == "heartbeat"
    before = {p.name: p.read_bytes() for p in (run / "checkpoints").iterdir()}
    assert resume_exercise(monkeypatch, run, "", "n") == 0
    assert before == {p.name: p.read_bytes() for p in (run / "checkpoints").iterdir()}
    assert resume_exercise(monkeypatch, run, "", "y", "s", "", "f") == 0
    data = latest_receipt(run)
    assert any(i["recovered"] for i in data["intervals"])
    assert data["selected_cap_seconds"] == 17


def test_invalid_or_legacy_resume_fails_without_writes(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    (tmp_path / "receipt.json").write_text(json.dumps({"schema_version": "scopebench.practice.v1"}))
    before = (tmp_path / "receipt.json").read_bytes()
    with pytest.raises(ValueError, match="v1 receipt has no resumable draft"):
        practice.practice(tmp_path.parent, resume=tmp_path)
    assert (tmp_path / "receipt.json").read_bytes() == before
    with pytest.raises(ValueError, match="existing personal practice"):
        practice.practice(tmp_path.parent, resume=tmp_path / "missing")
    assert not (tmp_path / "missing").exists()


def test_resume_refuses_modified_checkpoint_history(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "s", "", "f") == 0
    _, run = receipt(tmp_path)
    first = sorted((run / "checkpoints").glob("*.json"))[0]
    first.write_bytes(first.read_bytes() + b"\n")
    before = {str(p.relative_to(run)): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="history changed"):
        resume_exercise(monkeypatch, run)
    assert before == {
        str(p.relative_to(run)): p.read_bytes() for p in run.rglob("*") if p.is_file()
    }


def test_unchanged_resubmissions_remain_immutable_and_resumable(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "s", "y", "r", "s", "y", "f") == 0
    data, run = receipt(tmp_path)
    assert len(data["submissions"]) == 2
    assert len(list((run / "artifacts").iterdir())) == 1
    assert resume_exercise(monkeypatch, run, "", "f") == 0
    assert latest_receipt(run)["submissions"] == data["submissions"]


def test_changed_original_and_mismatched_check_refuse_resume(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "s", "y", "f") == 0
    _, run = receipt(tmp_path)
    original = (run / "original.py").read_bytes()
    (run / "original.py").write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="original changed"):
        resume_exercise(monkeypatch, run, "")
    (run / "original.py").write_bytes(original)
    checkpoint = sorted((run / "checkpoints").glob("*.json"))[-1]
    context = json.loads(checkpoint.read_text())
    context["checks"][0]["submission_id"] = "another-submission"
    checkpoint.write_text(json.dumps(context))
    before = len(list((run / "checkpoints").iterdir()))
    with pytest.raises(ValueError, match="not bound to a retained submission"):
        resume_exercise(monkeypatch, run, "")
    assert len(list((run / "checkpoints").iterdir())) == before


def test_contradictory_check_summary_fails_before_resume_writes(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "s", "y", "f") == 0
    _, run = receipt(tmp_path)
    checkpoint = sorted((run / "checkpoints").glob("*.json"))[-1]
    context = json.loads(checkpoint.read_text())
    context["checks"][0]["summary"] = "6 of 6 passed"
    checkpoint.write_text(json.dumps(context))
    before = len(list((run / "checkpoints").iterdir()))
    with pytest.raises(ValueError, match="summary contradicts"):
        resume_exercise(monkeypatch, run, "")
    assert len(list((run / "checkpoints").iterdir())) == before


def test_known_policy_mismatch_can_be_kept_then_repaired_with_aliased_temp_root(
    tmp_path, monkeypatch, capsys
):
    actual = tmp_path / "private" / "var"
    actual.mkdir(parents=True)
    alias = tmp_path / "var"
    alias.symlink_to(actual, target_is_directory=True)
    monkeypatch.setattr(practice.tempfile, "tempdir", str(alias))
    out = tmp_path / "personal work"
    assert (
        exercise(monkeypatch, out, "", "p", "c", "1", "k", "s", "y", "r", "c", "30", "s", "y", "f")
        == 0
    )
    data, run = receipt(out)
    output = capsys.readouterr().out
    assert "You chose 1 second. The policy you looked up requires 30 seconds." in output
    assert "attempt 2 must wait 2 seconds; the setting you entered would wait 1 second" in output
    assert [row["summary"] for row in data["check_history"]] == ["2 of 6 passed", "6 of 6 passed"]
    assert len(data["submissions"]) == 2
    assert data["selected_cap_seconds"] == 30
    assert "the wait is 1 second; the requirement expects 2 seconds" in output
    assert "Earlier attempts and their check results are kept" in output
    assert all(
        hashlib.sha256(
            (run / "artifacts" / (row["artifact_hash"] + ".py")).read_bytes()
        ).hexdigest()
        == row["artifact_hash"]
        for row in data["submissions"]
    )


@pytest.mark.parametrize("choice,expected", [("", 30), ("a", 30), ("c", None)])
def test_policy_mismatch_requires_choice_without_silent_override(
    tmp_path, monkeypatch, choice, expected
):
    assert exercise(monkeypatch, tmp_path, "", "p", "c", "1", choice, "q") == 0
    data, run = receipt(tmp_path)
    checkpoint = json.loads(sorted((run / "checkpoints").glob("*.json"))[-1].read_text())
    assert data["selected_cap_seconds"] == expected
    assert not data["submissions"]
    assert ("min(" in checkpoint["draft"]) is (expected is not None)
    assert data["decision"] == "Stopped before submission"


def test_capture_failure_saves_draft_and_prints_resume(tmp_path, monkeypatch, capsys):
    original = practice.checkpoint_artifact

    def fail_capture(*args, **kwargs):
        raise ValueError("injected capture failure")

    monkeypatch.setattr(practice, "checkpoint_artifact", fail_capture)
    assert exercise(monkeypatch, tmp_path, "", "p", "c", "30", "s") == 2
    data, run = receipt(tmp_path)
    output = capsys.readouterr().out
    assert "Your submission could not be captured. injected capture failure" in output
    assert "Resume this exercise:" in output and str(run) in output
    assert data["submissions"] == []
    assert data["selected_cap_seconds"] == 30
    monkeypatch.setattr(practice, "checkpoint_artifact", original)
    original_receipt = (run / "receipt.json").read_bytes()
    assert resume_exercise(monkeypatch, run, "", "s", "y", "f") == 0
    assert latest_receipt(run)["fixed_checks"] == "6 of 6 passed"
    assert (run / "receipt.json").read_bytes() == original_receipt


def test_quit_from_change_and_pause_preserves_resume(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "c", "q") == 0
    data, run = receipt(tmp_path)
    assert data["submissions"] == []
    assert resume_exercise(monkeypatch, run, "", "b", "q") == 0
    assert latest_receipt(run)["submissions"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("policy_lookup", 30),
        ("policy_lookup", "wrong policy"),
        ("selected_cap_seconds", True),
        ("selected_cap_seconds", -1),
    ],
)
def test_resume_refuses_invalid_personal_settings_before_new_checkpoints(
    tmp_path, monkeypatch, field, value
):
    assert exercise(monkeypatch, tmp_path, "", "q") == 0
    _, run = receipt(tmp_path)
    checkpoint = sorted((run / "checkpoints").glob("*.json"))[-1]
    saved = json.loads(checkpoint.read_text())
    saved["details"][field] = value
    checkpoint.write_text(json.dumps(saved))
    before = len(list((run / "checkpoints").glob("*.json")))
    with pytest.raises(ValueError, match="saved practice"):
        resume_exercise(monkeypatch, run, "")
    assert len(list((run / "checkpoints").glob("*.json"))) == before


@pytest.mark.parametrize(
    "chosen,attempt,expected,selected",
    [
        ("1", 2, "2 seconds", "1 second"),
        ("17", 6, "30 seconds", "17 seconds"),
        ("99", 6, "30 seconds", "32 seconds"),
    ],
)
def test_policy_warning_uses_a_retry_where_the_choices_differ(
    tmp_path, monkeypatch, capsys, chosen, attempt, expected, selected
):
    assert exercise(monkeypatch, tmp_path, "", "p", "c", chosen, "k", "q") == 0
    assert (
        f"attempt {attempt} must wait {expected}; the setting you entered would wait {selected}"
        in capsys.readouterr().out
    )
