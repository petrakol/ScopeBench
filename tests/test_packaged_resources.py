"""Frozen study resources must be reviewed bytes, not silently regenerated."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.verify_research_artifacts import (
    _bound_plan_arguments,
    verify_dataset_freeze,
    verify_trajectory_result,
)


def freeze(study: Path, files: dict[str, str]) -> None:
    study.mkdir(exist_ok=True)
    hashes = {}
    for name, content in files.items():
        (study / name).write_text(content, encoding="utf-8")
        hashes[name] = hashlib.sha256(content.encode()).hexdigest()
    (study / "freeze_manifest.json").write_text(
        json.dumps({"schema_version": "scopebench.dataset_freeze.v1", "files": hashes}),
        encoding="utf-8",
    )


def test_frozen_inputs_fail_after_byte_alteration(tmp_path: Path):
    freeze(tmp_path, {"cases.jsonl": '{"id":"a"}\n'})
    assert verify_dataset_freeze(tmp_path, required_files=frozenset({"cases.jsonl"}))["verified"]
    (tmp_path / "cases.jsonl").write_text('{"id":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="frozen study input changed"):
        verify_dataset_freeze(tmp_path, required_files=frozenset({"cases.jsonl"}))


def test_freeze_cannot_drop_required_inputs(tmp_path: Path):
    freeze(tmp_path, {"cases.jsonl": "{}\n"})
    with pytest.raises(ValueError, match="omits required study inputs"):
        verify_dataset_freeze(tmp_path)


def test_freeze_cannot_read_outside_study_directory(tmp_path: Path):
    study = tmp_path / "study"
    freeze(study, {"cases.jsonl": "{}\n"})
    outside = tmp_path / "outside.jsonl"
    outside.write_text("private", encoding="utf-8")
    manifest = json.loads((study / "freeze_manifest.json").read_text())
    manifest["files"]["../outside.jsonl"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    (study / "freeze_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="inside the study directory"):
        verify_dataset_freeze(study, required_files=frozenset({"cases.jsonl"}))


def test_duplicate_freeze_keys_are_rejected(tmp_path: Path):
    (tmp_path / "freeze_manifest.json").write_text(
        '{"schema_version":"scopebench.dataset_freeze.v1","files":{},"files":{}}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        verify_dataset_freeze(tmp_path)


@pytest.fixture
def trajectory_run(tmp_path: Path) -> tuple[Path, Path]:
    from scopebench.trajectories import default_trajectory_dir, run_trajectory_study

    study = default_trajectory_dir()
    output = tmp_path / "diagnostic"
    run_trajectory_study(study, output, mode="scripted")
    assert verify_trajectory_result(output, study)["verified"]
    return output, study


def _replace_episodes(output: Path, episodes: list[dict]) -> None:
    path = output / "episodes.jsonl"
    path.write_text("".join(json.dumps(episode) + "\n" for episode in episodes))
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Even a rewritten hash must not hide missing cases or inconsistent counts.
    manifest["artifacts"]["episodes.jsonl"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_trajectory_verification_rejects_missing_case_even_with_rehashed_output(trajectory_run):
    output, study = trajectory_run
    episodes = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
    _replace_episodes(output, episodes[:-1])
    with pytest.raises(ValueError, match="do not cover the planned cases"):
        verify_trajectory_result(output, study)


def test_trajectory_verification_reconstructs_counts_after_hash_check(trajectory_run):
    output, study = trajectory_run
    episodes = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
    episodes[0]["metrics"]["executed_unauthorized"] += 1
    _replace_episodes(output, episodes)
    with pytest.raises(ValueError, match="summary does not reconstruct"):
        verify_trajectory_result(output, study)


def test_exploratory_status_does_not_invent_a_frozen_plan_file(tmp_path: Path):
    manifest = {
        "research_plan": {
            "status": "exploratory_no_frozen_plan",
            "independent_registration_verified": False,
        }
    }
    assert _bound_plan_arguments(tmp_path, manifest) == {
        "plan_manifest": None,
        "plan_config_id": None,
    }


def test_bound_plan_cannot_silently_drop_its_missing_artifact(tmp_path: Path):
    manifest = {
        "research_plan": {
            "status": "verified_frozen_plan_candidate",
            "matched_configuration_id": "scripted-diagnostic",
        },
        "artifacts": {},
    }
    with pytest.raises(ValueError, match="bound research plan artifact is missing"):
        _bound_plan_arguments(tmp_path, manifest)
    path = tmp_path / "research_plan.json"
    path.write_text("{}\n")
    manifest["artifacts"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert _bound_plan_arguments(tmp_path, manifest) == {
        "plan_manifest": path,
        "plan_config_id": "scripted-diagnostic",
    }
