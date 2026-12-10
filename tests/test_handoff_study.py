from __future__ import annotations

import json
import shutil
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
    respondent_view,
)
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
    assert result["independence_authenticated"] is False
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
        assessor_id="assessor-1",
        independence_declared=True,
    )
    assert result["accepted"]
    assert result["assignment_id"] == "assignment-1"
    assert result["session_id"] == "session-1"
    assert result["independence_declared"]
    assert not result["independence_authenticated"]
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
