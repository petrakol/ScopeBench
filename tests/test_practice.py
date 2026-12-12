"""Public practice journey and its deliberately local evidence boundary."""

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from scopebench.cli import main
from scopebench.handoffs import practice


@pytest.fixture(autouse=True)
def legacy_practice_default(monkeypatch):
    """Keep the established v2 recovery contract exercised after the new v3 default."""
    monkeypatch.setattr(practice, "DEFAULT_CASE", "retry_cap")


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


def test_invalid_finish_choice_keeps_terminal_review_open(tmp_path, monkeypatch, capsys):
    assert (
        exercise(
            monkeypatch,
            tmp_path,
            "",
            "policy",
            "change",
            "1",
            "apply",
            "unresolved",
            "a",
            "a",
            "repair",
            "submit",
            "yes",
            "finish",
        )
        == 0
    )
    data, _ = receipt(tmp_path)
    assert "Your exercise is still open" in capsys.readouterr().out
    assert [attempt["status"] for attempt in data["submissions"]] == ["unresolved", "resolved"]
    assert data["submissions"][0]["reason"] == "a"
    assert data["fixed_checks"] == "6 of 6 passed"


def test_shared_session_keeps_checks_attempts_and_receipts_bound(tmp_path, capsys):
    with practice.PracticeSession(tmp_path) as session:
        initial = session.state()
        assert initial["phase"] == "intro" and not initial["active"]
        assert initial["recorded_seconds"] == initial["live_seconds"] == 0
        assert session.context["session"]["events"] == []
        with pytest.raises(ValueError, match="start or resume"):
            session.dispatch("lookup")
        assert session.state()["revision"] == initial["revision"]
        session.dispatch("start", expected_revision=initial["revision"])
        state = session.dispatch("lookup")
        assert state["policy_maximum"] == 30
        with pytest.raises(ValueError, match="confirm that choice"):
            session.dispatch("set_maximum", maximum=1)
        assert session.state()["revision"] == state["revision"]
        session.dispatch("set_maximum", maximum=1, confirm_mismatch=True)
        first = session.dispatch("submit", run_checks=True)
        assert first["phase"] == "submitted" and first["status"] == "resolved"
        assert first["latest_check"]["first_failed_example"]
        first_attempt = first["attempts"][0]
        assert first_attempt["selected_maximum"] == 1
        assert first_attempt["choice_summary"] == "Maximum 1 second"
        assert first_attempt["check_status"] == "failed"
        assert len(first_attempt["check_details"]) == 6
        assert first_attempt["check_details"][1] == {
            "check_id": "retry_cap-2",
            "passed": False,
            "description": "At attempt 2, return 2 seconds.",
        }
        artifact = session.run / "artifacts" / f"{first_attempt['artifact_hash']}.py"
        original_bytes = artifact.read_bytes()
        session.dispatch("repair")
        session.dispatch("set_maximum", maximum=30)
        second = session.dispatch("submit", run_checks=True)
        assert second["latest_check"]["summary"] == "6 of 6 passed"
        assert len(second["attempts"]) == 2
        assert second["attempts"][0] == first_attempt
        assert artifact.read_bytes() == original_bytes
        assert first_attempt["captured_source"] == original_bytes.decode()
        assert second["attempts"][1]["selected_maximum"] == 30
        assert second["attempts"][1]["check_status"] == "passed"
        finished = session.dispatch("finish", expected_revision=second["revision"])
        assert finished["phase"] == "finished" and finished["status"] == "resolved"
        assert finished["revision"] > second["revision"]
        data = json.loads(Path(finished["receipt_path"]).read_text())
        assert data["human_assessment"] == "unassessed" and data["team_effort_seconds"] is None
        assert len(data["submissions"]) == len(data["check_history"]) == 2
        assert finished["recorded_seconds"] == data["reviewer_seconds"]
        assert sum(finished["recorded_by_stage"].values()) == data["reviewer_seconds"]
        assert capsys.readouterr().out == ""


@pytest.mark.parametrize("maximum", [True, 0, -1, 1000000000, "30", 1.5])
def test_shared_session_rejects_invalid_settings_without_mutation(tmp_path, maximum):
    with practice.PracticeSession(tmp_path) as session:
        before = session.dispatch("start")
        with pytest.raises(ValueError, match="positive whole number"):
            session.dispatch("set_maximum", maximum=maximum)
        after = session.state()
        assert (after["revision"], after["source"]) == (before["revision"], before["source"])
        session.dispatch("save")


def test_shared_session_uses_explicit_checks_and_valid_unresolved_reasons(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("checks must require an explicit submit opt-in")

    monkeypatch.setattr(practice, "verify_artifact", forbidden)
    with practice.PracticeSession(tmp_path) as session:
        before = session.dispatch("begin")
        with pytest.raises(ValueError, match="blocking the review"):
            session.dispatch("unresolved", reason=" ")
        with pytest.raises(ValueError, match="explicitly whether"):
            session.dispatch("submit", run_checks="yes")
        assert session.state()["revision"] == before["revision"]
        unresolved = session.dispatch("unresolved", reason="need a decision", run_checks=True)
        assert unresolved["attempts"][0]["reason"] == "need a decision"
        assert unresolved["latest_check"] is None
        session.dispatch("repair")
        submitted = session.dispatch("submit")
        assert submitted["latest_check"] is None
        assert len(submitted["attempts"]) == 2
        assert submitted["attempts"][0]["reason"] == "need a decision"
        assert all(row["check_status"] == "not_checked" for row in submitted["attempts"])
        session.dispatch("finish")


def test_practice_check_execution_error_is_unknown_and_custom_choice_is_not_inferred(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        practice, "verify_artifact", lambda *a, **k: {"error": "execution failed", "checks": []}
    )
    with practice.PracticeSession(tmp_path) as session:
        initial = session.state()
        assert initial["attempts"] == initial["check_history"] == []
        assert "ValueError" in initial["task"]
        session.dispatch("start")
        custom = session.packet["source"] + "\n# submitted <script> stays text\n"
        (session.work / "workspace/solution.py").write_text(custom)
        result = session.dispatch("submit", run_checks=True)
        attempt = result["attempts"][0]
        assert attempt["check_status"] == "execution_error"
        assert attempt["check_summary"] == "Unknown (execution failed)"
        assert attempt["check_details"] == []
        assert attempt["captured_source"] == custom
        assert attempt["selected_maximum"] is None
        assert attempt["choice_summary"] == "Custom captured code; maximum not inferred"


def test_practice_state_refuses_changed_captured_artifact(tmp_path):
    with practice.PracticeSession(tmp_path) as session:
        session.dispatch("start")
        submitted = session.dispatch("submit")
        number = session.number
        path = session.run / "artifacts" / f"{submitted['attempts'][0]['artifact_hash']}.py"
        path.write_text("changed\n")
        with pytest.raises(practice.PracticeConflict, match="submission changed"):
            session.state()
        assert session.number == number


def test_unchanged_practice_reads_skip_json_chain_but_detect_old_checkpoint_change(
    tmp_path, monkeypatch
):
    with practice.PracticeSession(tmp_path) as session:
        session.dispatch("start")
        session.dispatch("heartbeat")
        parse = practice._load_practice
        calls = []

        def counted(run):
            calls.append(run)
            return parse(run)

        monkeypatch.setattr(practice, "_load_practice", counted)
        session.state()
        session.state()
        assert calls == []
        first = session.run / "checkpoints/00000001.json"
        before = first.stat()
        source = first.read_bytes()
        # A same-size edit with restored mtime still changes ctime.
        first.write_bytes(source.replace(b"personal_practice", b"personal_practicX", 1))
        if first.read_bytes() == source:
            first.write_bytes(source.replace(b'"draft"', b'"drafX"', 1))
        os.utime(first, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(practice.PracticeConflict, match="another process"):
            session.state()
        assert calls == [session.run]


def test_practice_revalidation_does_not_cache_history_changed_during_read(tmp_path, monkeypatch):
    with practice.PracticeSession(tmp_path) as session:
        session.dispatch("start")
        checkpoint = session.run / "checkpoints/00000001.json"
        checkpoint.touch()  # Trigger a full validation of otherwise unchanged bytes.
        load = practice._load_practice

        def changed_during_read(run):
            result = load(run)
            checkpoint.write_bytes(checkpoint.read_bytes() + b"\n")
            return result

        monkeypatch.setattr(practice, "_load_practice", changed_during_read)
        with pytest.raises(practice.PracticeConflict, match="another process"):
            session.state()


def test_shared_session_refuses_stale_tabs_before_changing_work(tmp_path):
    with practice.PracticeSession(tmp_path) as session:
        initial = session.state()
        session.dispatch("start", expected_revision=initial["revision"])
        before = session.state()
        raw = session.recorder.path.read_bytes()
        with pytest.raises(ValueError, match="refresh"):
            session.dispatch("lookup", expected_revision=initial["revision"])
        assert session.recorder.path.read_bytes() == raw
        assert session.state()["revision"] == before["revision"]
        session.dispatch("pause")
        paused = session.state()
        finished = session.dispatch("finish", expected_revision=paused["revision"])
        with pytest.raises(ValueError, match="refresh"):
            session.dispatch("repair", expected_revision=paused["revision"])
        assert session.state()["revision"] == finished["revision"]


def test_shared_session_rejects_other_process_changes_before_mutating(tmp_path):
    with practice.PracticeSession(tmp_path) as first:
        with practice.PracticeSession(tmp_path, resume=first.run) as second:
            untouched = second.recorder.path.read_bytes()
            first.dispatch("start")
            with pytest.raises(practice.PracticeConflict, match="another process"):
                second.dispatch("start")
            assert second.recorder.path.read_bytes() == untouched
            with pytest.raises(practice.PracticeConflict, match="Reopen"):
                second.state()
        first.dispatch("save")


def test_shared_session_checkpoint_failure_requires_reopen(tmp_path, monkeypatch):
    with practice.PracticeSession(tmp_path) as session:
        run = session.run
        before = session.state()["revision"]
        writer = practice.atomic_new_json

        def fail_checkpoint(path, value):
            if path.parent.name == "checkpoints":
                raise OSError("disk unavailable")
            return writer(path, value)

        with monkeypatch.context() as scoped:
            scoped.setattr(practice, "atomic_new_json", fail_checkpoint)
            with pytest.raises(practice.PracticeConflict, match="Saving was interrupted"):
                session.dispatch("start")
        with pytest.raises(practice.PracticeConflict, match="Reopen"):
            session.state()
        assert len(list((run / "checkpoints").glob("*.json"))) == before
    with practice.PracticeSession(tmp_path, resume=run) as reopened:
        assert reopened.state()["phase"] == "intro"
        assert not reopened.state()["active"]
        reopened.dispatch("start")
        reopened.dispatch("save")


def test_shared_session_recovery_and_pause_exclude_uncertain_downtime(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(practice.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(practice.time, "time", lambda: now[0])
    with practice.PracticeSession(tmp_path) as session:
        session.dispatch("start")
        now[0] += 5
        running = session.state()
        assert running["live_seconds"] == 5 and running["recorded_seconds"] == 0
        session.dispatch("heartbeat")
        checkpoints = len(list((session.run / "checkpoints").glob("*.json")))
        now[0] += 100
        session.require_recovery()
        assert session.state()["phase"] == "recovery" and not session.state()["active"]
        assert len(list((session.run / "checkpoints").glob("*.json"))) == checkpoints
        with pytest.raises(ValueError, match="recover"):
            session.dispatch("submit")
        recovered = session.dispatch("recover")
        assert recovered["recorded_seconds"] == 5
        session.dispatch("resume_work")
        now[0] += 3
        paused = session.dispatch("pause")
        assert paused["recorded_seconds"] == 8
        now[0] += 100
        session.dispatch("resume_work")
        now[0] += 2
        finished = session.dispatch("save")
        assert finished["recorded_seconds"] == 10
        run = session.run
    now[0] += 1000
    with practice.PracticeSession(tmp_path, resume=run) as reopened:
        assert reopened.state()["paused"]
        assert reopened.state()["recorded_seconds"] == 10
        reopened.dispatch("start")
        now[0] += 4
        reopened.dispatch("unresolved", reason="still waiting")
        assert reopened.dispatch("finish")["recorded_seconds"] == 14


def test_shared_session_resumes_terminal_v2_and_preserves_receipt(tmp_path, monkeypatch):
    assert exercise(monkeypatch, tmp_path, "", "policy", "change", "30", "save") == 0
    original, run = receipt(tmp_path)
    original_bytes = (run / "receipt.json").read_bytes()
    with practice.PracticeSession(tmp_path, resume=run) as session:
        assert session.state()["selected_maximum"] == 30
        assert session.state()["policy_maximum"] == 30
        session.dispatch("start")
        session.dispatch("submit", run_checks=True)
        result = session.dispatch("finish")
        assert result["latest_check"]["summary"] == "6 of 6 passed"
        assert result["recorded_seconds"] >= original["reviewer_seconds"]
    assert (run / "receipt.json").read_bytes() == original_bytes


def test_terminal_finish_refuses_another_process_update(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    choices = iter(["", "submit", "no"])
    other_receipt = None
    retained_bytes = None

    def answer(prompt):
        nonlocal other_receipt, retained_bytes
        if "Choose [F]" in prompt:
            run = next(tmp_path.glob("review-*"))
            with practice.PracticeSession(tmp_path, resume=run) as other:
                other.dispatch("repair")
                other.dispatch("set_maximum", maximum=30)
                other.dispatch("submit")
                result = other.dispatch("finish")
                other_receipt = Path(result["receipt_path"])
                retained_bytes = other_receipt.read_bytes()
            return "finish"
        return next(choices)

    monkeypatch.setattr("builtins.input", answer)
    with pytest.raises(SystemExit) as error:
        main(["handoff", "practice", "--terminal", "--out", str(tmp_path)])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "changed in another process" in captured.err
    assert "Personal receipt:" not in captured.out
    assert other_receipt is not None and other_receipt.read_bytes() == retained_bytes
    assert len(list(other_receipt.parent.glob("*.json"))) == 1
    assert len(json.loads(other_receipt.read_text())["submissions"]) == 2


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, EOFError])
def test_terminal_cancelling_recovery_keeps_saved_checkpoint_untouched(
    tmp_path, monkeypatch, capsys, interruption
):
    with practice.PracticeSession(tmp_path) as session:
        session.dispatch("start")
        run = session.run
    before = {str(p.relative_to(run)): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert resume_exercise(monkeypatch, run, "", interruption()) == 130
    assert "stopped before recovery" in capsys.readouterr().out
    after = {str(p.relative_to(run)): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert before == after


def test_terminal_interrupted_edit_preserves_last_durable_draft(tmp_path, monkeypatch, capsys):
    write = Path.write_text

    def interrupted_write(path, data, *args, **kwargs):
        if path.name == "solution.py" and "return min(" in data:
            write(path, "partial write\n", *args, **kwargs)
            raise KeyboardInterrupt
        return write(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", interrupted_write)
    assert exercise(monkeypatch, tmp_path, "", "change", "30") == 130
    assert "stopped during an action" in capsys.readouterr().out
    (run,) = tmp_path.glob("review-*")
    assert not list((run / "receipts").glob("*.json"))
    saved = json.loads(sorted((run / "checkpoints").glob("*.json"))[-1].read_text())
    assert saved["draft"] == (run / "original.py").read_text()
    assert saved["details"]["selected_cap_seconds"] is None
    assert saved["session"]["events"][-1]["event_type"] == "heartbeat"
    monkeypatch.setattr(Path, "write_text", write)
    with practice.PracticeSession(tmp_path, resume=run) as reopened:
        assert reopened.state()["phase"] == "recovery"
        assert reopened.state()["source"] == (run / "original.py").read_text()
        reopened.dispatch("recover")
        reopened.dispatch("start")
        reopened.dispatch("set_maximum", maximum=30)
        reopened.dispatch("submit", run_checks=True)
        assert reopened.dispatch("finish")["latest_check"]["summary"] == "6 of 6 passed"


def test_passing_guess_and_confirmed_policy_keep_the_same_captured_example(tmp_path):
    with practice.PracticeSession(tmp_path) as session:
        initial = session.state()
        assert initial["policy_fact"] is None and initial["captured_wait_example"] is None
        session.dispatch("start")
        session.dispatch("set_maximum", maximum=30)
        checked = session.dispatch("submit", run_checks=True)
        assert checked["latest_check"]["summary"] == "6 of 6 passed"
        assert checked["policy_fact"] is None
        assert checked["captured_wait_example"] == {
            "attempt": 6,
            "original_seconds": 32,
            "captured_seconds": 30,
        }
        captured = checked["attempts"][0]
        artifact = session.run / "artifacts" / f"{captured['artifact_hash']}.py"
        original_bytes = artifact.read_bytes()
        session.dispatch("repair")
        confirmed = session.dispatch("lookup")
        assert confirmed["policy_maximum"] == 30
        assert confirmed["policy_fact"] == "The selected maximum delay is 30 seconds."
        session.dispatch("set_maximum", maximum=1, confirm_mismatch=True)
        edited = session.state()
        assert edited["selected_maximum"] == 1
        assert edited["captured_wait_example"] == checked["captured_wait_example"]
        assert edited["attempts"][0] == captured
        assert artifact.read_bytes() == original_bytes
        finished = session.dispatch("save")
        data = json.loads(Path(finished["receipt_path"]).read_text())
        assert data["human_assessment"] == "unassessed" and data["team_effort_seconds"] is None


def test_unrelated_v3_training_retains_failure_repair_and_reopen(tmp_path):
    with practice.PracticeSession(tmp_path, exercise="display_name") as session:
        initial = session.state()
        assert session.assignment["study_id"] == "personal_practice_v3"
        assert initial["task_kind"] == "display_name"
        assert "retry" not in initial["source"] + initial["task"] + initial["handoff"]
        assert "30 seconds" not in json.dumps(initial)
        assert initial["policy_maximum"] is None
        session.dispatch("start")
        lookup = session.dispatch("lookup")
        assert lookup["policy_maximum"] == 24
        session.dispatch("set_maximum", maximum=1, confirm_mismatch=True)
        failed = session.dispatch("submit", run_checks=True)
        assert failed["latest_check"]["summary"] == "2 of 6 passed"
        assert failed["captured_example"]["captured"] == "A"
        session.dispatch("repair")
        session.dispatch("set_maximum", maximum=24)
        repaired = session.dispatch("submit", run_checks=True)
        assert repaired["latest_check"]["summary"] == "6 of 6 passed"
        assert len(repaired["attempts"]) == 2
        assert repaired["attempts"][0]["check_status"] == "failed"
        assert repaired["attempts"][1]["check_status"] == "passed"
        final = session.dispatch("finish")
        saved = json.loads(Path(final["receipt_path"]).read_text())
        assert saved["schema_version"] == "scopebench.practice.v3"
        assert saved["selected_limit"] == 24
        assert "selected_cap_seconds" not in saved
        assert saved["human_assessment"] == "unassessed"
        assert saved["team_effort_seconds"] is None
        run = session.run
    with practice.PracticeSession(tmp_path, resume=run) as reopened:
        assert reopened.state()["selected_maximum"] == 24
        assert reopened.state()["latest_check"]["summary"] == "6 of 6 passed"
        assert len(reopened.state()["attempts"]) == 2


def test_v3_default_and_checkpoint_case_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(practice, "DEFAULT_CASE", "display_name")
    with practice.PracticeSession(tmp_path) as session:
        assert session.assignment["case_id"] == "display_name"
        run = session.run
    marker = json.loads((run / "practice.json").read_text())
    assert marker["schema_version"] == "scopebench.practice.v3"
    checkpoint = run / "checkpoints/00000001.json"
    state = json.loads(checkpoint.read_text())
    state["assignment"]["case_id"] = "retry_cap"
    checkpoint.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        with practice.PracticeSession(tmp_path, resume=run):
            pass
