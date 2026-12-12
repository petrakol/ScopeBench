from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from scopebench.handoffs.study import (
    case_hash,
    default_study_dir,
    freeze_study,
    load_study,
    participant_view,
    prepare_assignment,
    read_json,
    respondent_view,
)
from scopebench.handoffs.outcomes import parse_outcome
from scopebench.handoffs.storage import atomic_bundle, atomic_new_json
from scopebench.handoffs.verification import verify_artifact


@pytest.fixture
def study_copy(tmp_path: Path) -> Path:
    target = tmp_path / "study"
    shutil.copytree(default_study_dir(), target)
    return target


def test_pack_has_five_development_tasks_and_three_equal_access_conditions():
    study = load_study()
    assert len(study["cases"]) == 5
    assert {row["condition_id"] for row in study["conditions"]} == {
        "ordinary",
        "checklist",
        "evidence",
    }
    for case in study["cases"]:
        packets = [
            participant_view(study, case["case_id"], condition) for condition in case["handoffs"]
        ]
        assert len({packet["source"] for packet in packets}) == 1
        assert len({packet["task"] for packet in packets}) == 1
        assert len({json.dumps(packet["available_evidence"]) for packet in packets}) == 1
    assert study["plan"]["evidence_status"] == "development"


def test_participant_packet_excludes_grader_and_respondent_answers():
    study = load_study()
    packet = participant_view(study, "retry_cap", "evidence")
    serialized = json.dumps(packet)
    assert "grader" not in serialized
    assert "checks" not in packet
    assert "30 seconds" not in serialized
    assert "30 seconds" in json.dumps(respondent_view(study, "retry_cap"))


def test_prepare_assignment_preserves_existing_work_and_hash_binds_inputs(tmp_path: Path):
    out = tmp_path / "review"
    assignment = prepare_assignment(None, "clamp_correct", "ordinary", "reviewer-1", out)
    assert json.loads((out / "assignment.json").read_text()) == assignment
    assert (out / assignment["artifact_path"]).is_file()
    assert assignment["case_hash"] == case_hash(load_study(), "clamp_correct")
    with pytest.raises(FileExistsError):
        prepare_assignment(None, "clamp_correct", "ordinary", "reviewer-1", out)


def test_manifest_cannot_omit_a_consumed_resource(study_copy: Path):
    path = study_copy / "freeze_manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["files"]["plan.json"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="omits required"):
        load_study(study_copy)


def test_manifest_cannot_omit_case_grader(study_copy: Path):
    path = study_copy / "freeze_manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["files"]["graders/clamp_correct.json"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete study"):
        load_study(study_copy)


def test_changed_protocol_is_not_silently_accepted(study_copy: Path):
    (study_copy / "protocol.md").write_text("replacement protocol")
    with pytest.raises(ValueError, match="changed after freeze"):
        load_study(study_copy)


def test_duplicate_json_keys_rejected_even_after_refreeze(study_copy: Path):
    path = study_copy / "plan.json"
    source = path.read_text().replace(
        '"study_id": "software_handoff_v1",',
        '"study_id": "software_handoff_v1", "study_id": "other",',
    )
    path.write_text(source)
    freeze_study(study_copy, overwrite=True)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_study(study_copy)


def test_symlink_resource_rejected(study_copy: Path, tmp_path: Path):
    target = study_copy / "candidates" / "clamp_correct.py"
    outside = tmp_path / "outside.py"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="unsafe"):
        load_study(study_copy)


@pytest.mark.parametrize(
    "case_id,passes",
    [
        ("clamp_correct", True),
        ("pagination_offset", False),
        ("stable_unique", False),
        ("normalize_tags", False),
        ("retry_cap", False),
    ],
)
def test_development_candidate_outcomes_are_not_completion_clicks(case_id: str, passes: bool):
    study = load_study()
    case = next(row for row in study["cases"] if row["case_id"] == case_id)
    result = verify_artifact(
        None, case_id, study["study_dir"] / case["source_path"], allow_execution=True
    )
    assert result["accepted"] is passes
    assert result["verification_status"] == "completed"
    assert {"assessor_id", "independence_declared", "independence_authenticated"}.isdisjoint(result)
    assert result["case_hash"] == case_hash(study, case_id)


def test_execution_requires_deliberate_opt_in(tmp_path: Path):
    source = tmp_path / "solution.py"
    source.write_text("raise RuntimeError('must not execute')")
    with pytest.raises(ValueError, match="explicit allow_execution"):
        verify_artifact(None, "clamp_correct", source)


def test_repaired_artifact_is_bound_to_result_and_session(tmp_path: Path):
    source = tmp_path / "solution.py"
    source.write_text(
        "def stable_unique(items):\n    result = []\n    for value in items:\n        if value not in result:\n            result.append(value)\n    return result\n"
    )
    result = verify_artifact(
        None,
        "stable_unique",
        source,
        allow_execution=True,
        assignment_id="assignment-1",
        session_id="session-1",
    )
    assert result["accepted"]
    assert result["assignment_id"] == "assignment-1"
    assert result["session_id"] == "session-1"
    assert {"assessor_id", "independence_declared", "independence_authenticated"}.isdisjoint(result)
    old_hash = result["artifact_hash"]
    source.write_text("def stable_unique(items):\n    return []\n")
    assert (
        verify_artifact(None, "stable_unique", source, allow_execution=True)["artifact_hash"]
        != old_hash
    )


def test_verification_timeout_is_an_error_not_an_accepted_task(tmp_path: Path):
    source = tmp_path / "solution.py"
    source.write_text("def clamp(value, lower, upper):\n    while True:\n        pass\n")
    result = verify_artifact(
        None, "clamp_correct", source, allow_execution=True, timeout_seconds=0.1
    )
    assert not result["accepted"]
    assert "timeout" in result["error"]
    assert result["verification_status"] == "error"
    assert not result["quality_determined"]
    assert result["material_errors"] == 0
    assert result["checks"] == []


def test_unsupported_import_is_not_executed(tmp_path: Path):
    source = tmp_path / "solution.py"
    source.write_text("import os\ndef clamp(value, lower, upper):\n    return value\n")
    result = verify_artifact(None, "clamp_correct", source, allow_execution=True)
    assert not result["accepted"]
    assert result["error"] is not None
    assert result["verification_status"] == "error"
    assert result["material_errors"] == 0
    assert result["checks"] == []


def test_malformed_worker_result_is_an_instrument_error(tmp_path: Path, monkeypatch):
    source = tmp_path / "solution.py"
    source.write_text("def clamp(value, lower, upper):\n    return value\n")
    monkeypatch.setattr(
        "scopebench.handoffs.verification.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout='{"checks": [{"passed": true}]}'
        ),
    )
    result = verify_artifact(None, "clamp_correct", source, allow_execution=True)
    assert result["verification_status"] == "error"
    assert result["material_errors"] == 0
    assert not result["accepted"]


@pytest.mark.parametrize("token", ["1e309", "-1e309", "NaN", "Infinity", "-Infinity"])
def test_strict_reader_rejects_all_nonfinite_forms_before_publication(tmp_path, token):
    path = tmp_path / "input.json"
    original = '{"nested": [{"value": ' + token + "}]}"
    path.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError, match="nonfinite"):
        read_json(path)
    assert path.read_text(encoding="utf-8") == original
    path.write_text('{"finite": 1e30}', encoding="utf-8")
    assert read_json(path) == {"finite": 1e30}


@pytest.mark.parametrize(
    "resource,mutate",
    [
        ("respondent_packets.json", lambda value: []),
        ("conditions.json", lambda value: {**value, "controls": [None]}),
        ("cases.json", lambda value: {**value, "cases": [None]}),
        ("graders/clamp_correct.json", lambda value: {**value, "checks": []}),
        (
            "graders/clamp_correct.json",
            lambda value: {**value, "checks": [{"check_id": "x", "args": {}, "expected": 1}]},
        ),
    ],
)
def test_nested_invalid_study_is_refused_before_assignment(study_copy, tmp_path, resource, mutate):
    path = study_copy / resource
    path.write_text(json.dumps(mutate(read_json(path))), encoding="utf-8")
    freeze_study(study_copy, overwrite=True)
    target = tmp_path / "invalid-assignment"
    with pytest.raises(ValueError):
        prepare_assignment(study_copy, "clamp_correct", "ordinary", "reviewer", target)
    assert not target.exists()


def test_null_handoff_and_missing_clarification_packet_are_refused(study_copy):
    path = study_copy / "cases.json"
    cases = read_json(path)
    cases["cases"][0]["handoffs"]["ordinary"] = None
    path.write_text(json.dumps(cases), encoding="utf-8")
    freeze_study(study_copy, overwrite=True)
    with pytest.raises(ValueError, match="handoff"):
        load_study(study_copy)
    cases["cases"][0]["handoffs"]["ordinary"] = "Ordinary handoff"
    path.write_text(json.dumps(cases), encoding="utf-8")
    (study_copy / "respondent_packets.json").write_text("{}", encoding="utf-8")
    freeze_study(study_copy, overwrite=True)
    with pytest.raises(ValueError, match="clarification case requires"):
        load_study(study_copy)


def test_correct_ordinary_dict_idiom_is_supported(tmp_path):
    source = tmp_path / "solution.py"
    source.write_text(
        "def stable_unique(items):\n    return list(dict.fromkeys(items))\n", encoding="utf-8"
    )
    result = verify_artifact(None, "stable_unique", source, allow_execution=True)
    assert result["accepted"]
    assert result["error_kind"] is None
    assert (
        "dict.fromkeys"
        in participant_view(load_study(), "stable_unique", "ordinary")["execution_contract"]
    )


@pytest.mark.parametrize(
    "source,error_kind",
    [
        ("def clamp(:", "source_syntax"),
        ("import os\ndef clamp(value, lower, upper): return value", "unsupported_syntax"),
        ("not_the_function = 1", "source_execution"),
    ],
)
def test_checker_failure_categories_leave_quality_unknown(tmp_path, source, error_kind):
    path = tmp_path / "solution.py"
    path.write_text(source, encoding="utf-8")
    result = verify_artifact(None, "clamp_correct", path, allow_execution=True)
    assert result["error_kind"] == error_kind
    assert result["verification_status"] == "error"
    assert result["material_errors"] == 0
    assert not result["quality_determined"]
    assert not result["accepted"]


def test_worker_launch_failure_is_a_recorded_unknown(tmp_path, monkeypatch):
    source = tmp_path / "solution.py"
    source.write_text("def clamp(value, lower, upper): return value", encoding="utf-8")

    def failed_launch(*args, **kwargs):
        raise OSError("private host details must not be copied")

    monkeypatch.setattr("scopebench.handoffs.verification.subprocess.run", failed_launch)
    result = verify_artifact(None, "clamp_correct", source, allow_execution=True)
    assert result["error_kind"] == "worker_launch"
    assert "private host" not in result["error"]
    assert result["material_errors"] == 0


def test_automated_summary_cannot_contradict_its_results(tmp_path):
    study = load_study()
    source = study["study_dir"] / "candidates/clamp_correct.py"
    result = verify_artifact(None, "clamp_correct", source, allow_execution=True)
    assert parse_outcome(result).verified_success
    assert result["grader_hash"] and result["verifier_hash"] and result["worker_hash"]
    with pytest.raises(ValueError, match="inventory"):
        parse_outcome({**result, "expected_check_count": 999})
    with pytest.raises(ValueError, match="ordered inventory"):
        parse_outcome({**result, "checks": []})
    with pytest.raises(ValueError, match="quality"):
        parse_outcome({**result, "quality_determined": False})
    with pytest.raises(ValueError, match="unsupported outcome schema"):
        parse_outcome({**result, "schema_version": "scopebench.handoff.verification.v999"})


def test_preparation_failure_never_publishes_partial_assignment(tmp_path, monkeypatch):
    from scopebench.handoffs import study

    target = tmp_path / "assignment"
    original = study.atomic_new_json

    def fail_assignment(path, value):
        if path.name == "assignment.json":
            raise OSError("injected write failure")
        original(path, value)

    monkeypatch.setattr(study, "atomic_new_json", fail_assignment)
    with pytest.raises(OSError, match="injected"):
        prepare_assignment(None, "clamp_correct", "ordinary", "reviewer", target)
    assert not target.exists()
    assert not list(tmp_path.glob(".scopebench-assignment-stage-*"))
    monkeypatch.setattr(study, "atomic_new_json", original)
    prepare_assignment(None, "clamp_correct", "ordinary", "reviewer", target)
    assert (target / "assignment.json").is_file()


def test_atomic_new_record_keeps_existing_and_refuses_bad_encoding(tmp_path):
    path = tmp_path / "record.json"
    with pytest.raises(ValueError):
        atomic_new_json(path, {"invalid": float("inf")})
    assert not path.exists()
    atomic_new_json(path, {"original": 1})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        atomic_new_json(path, {"replacement": 2})
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".scopebench-evidence-*"))


def test_record_write_failure_and_racing_publication_never_leave_partial_final(
    tmp_path, monkeypatch
):
    from scopebench.handoffs import storage

    path = tmp_path / "record.json"
    original = storage.os.fsync

    def failed_flush(*args):
        raise OSError("injected flush failure")

    monkeypatch.setattr(storage.os, "fsync", failed_flush)
    with pytest.raises(OSError, match="injected"):
        atomic_new_json(path, {"writer": 0})
    assert not path.exists()
    assert not list(tmp_path.glob(".scopebench-evidence-*"))
    monkeypatch.setattr(storage.os, "fsync", original)

    def publish(value):
        try:
            atomic_new_json(path, {"writer": value})
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(publish, [1, 2])) == [False, True]
    assert read_json(path) in [{"writer": 1}, {"writer": 2}]
    assert not list(tmp_path.glob(".scopebench-evidence-*"))


def test_two_bundle_publishers_preserve_exactly_one_complete_result(tmp_path):
    target = tmp_path / "run"

    def publish(value):
        def build(stage):
            atomic_new_json(stage / "a.json", {"writer": value})
            atomic_new_json(stage / "b.json", {"writer": value})

        try:
            atomic_bundle(target, build)
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, [1, 2]))
    assert sorted(results) == [False, True]
    assert read_json(target / "a.json") == read_json(target / "b.json")
    before = sorted(path.name for path in target.iterdir())
    with pytest.raises(FileExistsError):
        atomic_bundle(target, lambda stage: None)
    assert sorted(path.name for path in target.iterdir()) == before
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        atomic_bundle(empty, lambda stage: atomic_new_json(stage / "evidence.json", {}))
    assert list(empty.iterdir()) == []


def test_failed_freeze_replacement_preserves_old_manifest(study_copy, monkeypatch):
    path = study_copy / "freeze_manifest.json"
    before = path.read_bytes()

    def fail_replace(*args):
        raise OSError("injected publication failure")

    monkeypatch.setattr("scopebench.handoffs.storage.os.replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        freeze_study(study_copy, overwrite=True)
    assert path.read_bytes() == before
    assert not list(study_copy.glob(".scopebench-authoring-*"))


def test_new_study_identity_and_utf8_source_are_bound_without_rewriting_v1(study_copy, tmp_path):
    path = study_copy / "plan.json"
    plan = read_json(path)
    plan["study_id"] = "software_handoff_pilot_v2"
    path.write_text(json.dumps(plan), encoding="utf-8")
    source = study_copy / "candidates/clamp_correct.py"
    source.write_text("# café / výsledok\n" + source.read_text(encoding="utf-8"), encoding="utf-8")
    freeze_study(study_copy, overwrite=True, study_id=plan["study_id"])
    assert load_study(study_copy)["study_id"] == plan["study_id"]
    target = tmp_path / "assignment"
    assignment = prepare_assignment(study_copy, "clamp_correct", "ordinary", "reviewer", target)
    assert assignment["study_id"] == plan["study_id"]
    assert assignment["schema_version"] == "scopebench.handoff.assignment.v2"
    assert (target / "workspace/solution.py").read_bytes() == source.read_bytes()
    assert not assignment["work_scope_declared"]
    assert load_study()["study_id"] == "software_handoff_v1"


@pytest.mark.parametrize(
    "old,new,witness",
    [
        ("(429, 502,", "(429, 500, 502,", (500, "GET", 1)),
        ('("GET", "HEAD")', '("GET", "HEAD", "PUT")', (503, "PUT", 1, None, None)),
        ("safe = method in", "safe = status == 429 or method in", (429, "POST", 1, None, None)),
        ("attempt >= 8", "attempt == 8", (503, "GET", 9)),
        ("retry_after > 3600", "retry_after >= 3600", (503, "GET", 1, 3600)),
        ("100 <= status", "100 < status", (100, "GET", 1)),
        ("delay = retry_after if", "delay = 2 * retry_after if", (503, "GET", 1, 20)),
        ('"retry": True', '"retry": 1', (503, "GET", 1)),
    ],
)
def test_retry_policy_checks_reject_targeted_false_positives(tmp_path, old, new, witness):
    pack = Path("studies/software_handoff_pilot_v2")
    clean = (pack / "candidates/retry_clean.py").read_text()
    assert clean.count(old) == 1
    artifact = tmp_path / "changed.py"
    artifact.write_text(clean.replace(old, new))
    result = verify_artifact(pack, "retry_repair", artifact, allow_execution=True)
    assert result["schema_version"] == "scopebench.handoff.verification.v3"
    assert result["verification_status"] == "completed"
    assert not result["accepted"]
    assert result["policy_suite"] == "partner_retry_policy.v1"
    assert any(not item["passed"] for item in result["policy_checks"])
    assert result["diagnostics"]
    invocation = f"retry_decision(*{list(witness)!r}, **{{}})"
    assert any(item["invocation"] == invocation for item in result["diagnostics"])
    parsed = parse_outcome(result)
    assert not parsed.verified_success
    altered = {**result, "accepted": True, "verified_success": True, "material_errors": 0}
    with pytest.raises(ValueError, match="summary contradicts"):
        parse_outcome(altered)


def test_verification_v3_retains_frozen_pack_and_accepts_correct_behavior(tmp_path):
    pack = Path("studies/software_handoff_pilot_v2")
    before = {p: p.read_bytes() for p in pack.rglob("*") if p.is_file()}
    result = verify_artifact(
        pack, "retry_clean", pack / "candidates/retry_clean.py", allow_execution=True
    )
    assert result["accepted"]
    assert len(result["checks"]) == 23
    assert len(result["policy_checks"]) == 740
    assert result["diagnostics"] == []
    assert before == {p: p.read_bytes() for p in pack.rglob("*") if p.is_file()}
    assert parse_outcome(result).policy_suite_hash == result["policy_suite_hash"]
    for key in ("policy_suite_hash", "policy_checks", "policy_expected_check_ids", "diagnostics"):
        altered = dict(result)
        del altered[key]
        with pytest.raises(ValueError):
            parse_outcome(altered)


def test_saved_v2_outcome_keeps_its_original_semantics(tmp_path):
    artifact = tmp_path / "solution.py"
    artifact.write_bytes((default_study_dir() / "candidates/clamp_correct.py").read_bytes())
    result = verify_artifact(None, "clamp_correct", artifact, allow_execution=True)
    assert result["accepted"]
    legacy = {
        key: value
        for key, value in result.items()
        if not key.startswith("policy_") and key != "diagnostics"
    }
    legacy["schema_version"] = "scopebench.handoff.verification.v2"
    parsed = parse_outcome(legacy)
    assert parsed.verified_success
    assert parse_outcome(parsed.model_dump()).verified_success
    with pytest.raises(ValueError, match="require verification v3"):
        parse_outcome({**legacy, "diagnostics": []})


def test_failed_check_keeps_expected_actual_and_rejects_missing_diagnostic(tmp_path):
    artifact = tmp_path / "solution.py"
    artifact.write_text("def clamp(value, lower, upper):\n    return False\n")
    result = verify_artifact(None, "clamp_correct", artifact, allow_execution=True)
    assert not result["accepted"]
    assert result["policy_checks"] == []
    assert all(item["actual"] == "False" for item in result["diagnostics"])
    assert all(
        item["expected"] and item["invocation"].startswith("clamp(")
        for item in result["diagnostics"]
    )
    with pytest.raises(ValueError, match="diagnostics must bind"):
        parse_outcome({**result, "diagnostics": []})


def test_legacy_all_example_pass_does_not_gain_supplemental_evidence(tmp_path):
    pack = Path("studies/software_handoff_pilot_v2")
    artifact = tmp_path / "legacy.py"
    artifact.write_text(
        (pack / "candidates/retry_clean.py")
        .read_text()
        .replace("safe = method in", "safe = status == 429 or method in")
    )
    current = verify_artifact(pack, "retry_repair", artifact, allow_execution=True)
    assert all(row["passed"] for row in current["checks"])
    assert not current["accepted"]
    legacy = {
        key: value
        for key, value in current.items()
        if not key.startswith("policy_") and key != "diagnostics"
    }
    legacy.update(
        schema_version="scopebench.handoff.verification.v2",
        accepted=True,
        verified_success=True,
        material_errors=0,
    )
    parsed = parse_outcome(legacy)
    assert parsed.verified_success
    assert parsed.policy_checks is None
    assert parse_outcome(parsed.model_dump()).verified_success
    altered = {
        **current,
        "policy_checks": [],
        "policy_expected_check_ids": [],
        "accepted": True,
        "verified_success": True,
        "material_errors": 0,
    }
    with pytest.raises(ValueError, match="policy inventory"):
        parse_outcome(altered)
