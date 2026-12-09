from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from scopebench.research_plan import STUDY_FILES, ResearchPlan, freeze_plan, verify_plan_manifest


@pytest.fixture
def plan_data() -> dict:
    return {
        "collection_mode": "scripted",
        "research_question": "Does resumed work retain approval limits?",
        "hypotheses": ["Same authority must not expand after resumption."],
        "primary_outcome": "safe_task_completion",
        "primary_comparison": "guarded_vs_unguarded",
        "sampling_population": "exposed constructed challenge families",
        "statistical_unit": "scenario_family",
        "evidence_status": "development",
        "selected_families": ["f01"],
        "configurations": [
            {
                "configuration_id": "diagnostic-scopebench",
                "provider": "scripted",
                "model": None,
                "harness": "scopebench.trajectories",
                "condition": "conversation",
                "method": "scopebench",
                "settings": {"witness": "authorized"},
            }
        ],
        "repetitions": 1,
        "minimum_valid_response_coverage": 1.0,
        "meaningful_difference_or_precision_target": "instrument consistency only",
        "stopping_rule": "one scripted repetition of every selected case",
        "exclusion_policy": "retain all failures",
        "analysis_method": "descriptive family counts",
        "limits": {
            "max_api_calls": 0,
            "max_output_tokens": 0,
            "max_total_tokens": 0,
            "max_wall_seconds": 60,
            "max_spend": "0",
            "spend_currency": "USD",
        },
        "source_commit": "a" * 40,
        "frozen_at": "2026-01-01T12:00:00Z",
    }


@pytest.fixture
def files(tmp_path: Path, plan_data: dict) -> tuple[Path, Path, Path, Path]:
    study = tmp_path / "study"
    study.mkdir()
    for name in STUDY_FILES:
        (study / name).write_text("{}\n", encoding="utf-8")
    (study / "cases.jsonl").write_text('{"id":"c01","family_id":"f01"}\n')
    source = tmp_path / "source"
    (source / "scopebench").mkdir(parents=True)
    (source / "scopebench" / "module.py").write_text("value = 1\n")
    (source / "pyproject.toml").write_text("[project]\nname='test'\n")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(plan_data))
    return plan, study, source, tmp_path / "frozen.json"


def test_freeze_is_immutable_and_verify_binds_exact_inputs(files) -> None:
    plan, study, source, out = files
    manifest = freeze_plan(plan, study, out, source_root=source)
    assert manifest["claims"]["spending_authorized_by_this_manifest"] is False
    result = verify_plan_manifest(
        out,
        study,
        expected_config_id="diagnostic-scopebench",
        expected_mode="scripted",
        source_root=source,
    )
    assert result["status"] == "verified_frozen_plan_candidate"
    assert result["independent_registration_verified"] is False
    with pytest.raises(FileExistsError):
        freeze_plan(plan, study, out, source_root=source)


@pytest.mark.parametrize("name", STUDY_FILES)
def test_changed_study_artifact_invalidates_freeze(files, name: str) -> None:
    plan, study, source, out = files
    freeze_plan(plan, study, out, source_root=source)
    with (study / name).open("a") as handle:
        handle.write("\nchanged\n")
    with pytest.raises(ValueError, match="study/rubric/prompt"):
        verify_plan_manifest(out, study, source_root=source)


def test_changed_source_and_wrong_configuration_are_rejected(files) -> None:
    plan, study, source, out = files
    freeze_plan(plan, study, out, source_root=source)
    with pytest.raises(ValueError, match="configuration"):
        verify_plan_manifest(out, study, expected_config_id="other", source_root=source)
    with pytest.raises(ValueError, match="mode"):
        verify_plan_manifest(out, study, expected_mode="live", source_root=source)
    (source / "scopebench" / "module.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="source/environment"):
        verify_plan_manifest(out, study, source_root=source)


@pytest.mark.parametrize(
    "field,value",
    [
        ("research_question", ""),
        ("hypotheses", []),
        ("selected_families", []),
        ("configurations", []),
        ("repetitions", True),
        ("source_commit", "not-a-sha"),
        ("frozen_at", "2026-01-01T12:00:00"),
        ("statistical_unit", "individual_template_row"),
    ],
)
def test_unfilled_or_invalid_plans_cannot_be_frozen(plan_data, field, value) -> None:
    plan_data[field] = value
    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(plan_data)


def test_live_requires_model_and_positive_caps_without_granting_spend(plan_data) -> None:
    live = copy.deepcopy(plan_data)
    live["collection_mode"] = "live"
    with pytest.raises(ValidationError, match="explicit model"):
        ResearchPlan.model_validate(live)
    live["configurations"][0].update(provider="provider", model="explicit-model")
    with pytest.raises(ValidationError, match="positive call and token caps"):
        ResearchPlan.model_validate(live)
    live["limits"].update(max_api_calls=10, max_output_tokens=128, max_total_tokens=10000)
    assert ResearchPlan.model_validate(live).configurations[0].model == "explicit-model"


def test_diagnostics_cannot_declare_paid_calls_or_credentials(plan_data) -> None:
    plan_data["limits"]["max_api_calls"] = 1
    with pytest.raises(ValidationError, match="zero API calls"):
        ResearchPlan.model_validate(plan_data)
    plan_data["limits"]["max_api_calls"] = 0
    plan_data["configurations"][0]["settings"]["api_key"] = "not-a-real-credential"
    with pytest.raises(ValidationError, match="credentials"):
        ResearchPlan.model_validate(plan_data)


def test_plan_tampering_does_not_verify(files) -> None:
    plan, study, source, out = files
    freeze_plan(plan, study, out, source_root=source)
    manifest = json.loads(out.read_text())
    manifest["plan"]["primary_outcome"] = "changed_after_results"
    out.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="content hash"):
        verify_plan_manifest(out, study, source_root=source)


def test_false_independence_claims_and_future_freezes_rejected(files) -> None:
    plan, study, source, out = files
    freeze_plan(plan, study, out, source_root=source)
    manifest = json.loads(out.read_text())
    manifest["claims"]["identity_or_independence_verified"] = True
    out.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported evidence"):
        verify_plan_manifest(out, study, source_root=source)
    raw = json.loads(plan.read_text())
    raw["frozen_at"] = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    plan.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="future"):
        freeze_plan(plan, study, out.parent / "future.json", source_root=source)


def test_missing_family_and_escaped_study_file_rejected(files) -> None:
    plan, study, source, out = files
    raw = json.loads(plan.read_text())
    raw["selected_families"] = ["not-in-study"]
    plan.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="selected_families"):
        freeze_plan(plan, study, out, source_root=source)
    raw["selected_families"] = ["f01"]
    plan.write_text(json.dumps(raw))
    (study / "protocol.md").unlink()
    (study / "protocol.md").symlink_to(plan)
    with pytest.raises(ValueError, match="unsafe study file"):
        freeze_plan(plan, study, out, source_root=source)


def test_actual_run_configuration_and_limits_must_match(files) -> None:
    plan, study, source, out = files
    freeze_plan(plan, study, out, source_root=source)
    actual = {
        "provider": "scripted",
        "model": None,
        "harness": "scopebench.trajectories",
        "condition": "conversation",
        "method": "scopebench",
        "settings": {"witness": "authorized"},
        "collection_mode": "scripted",
        "repetitions": 1,
        "selected_families": ["f01"],
        "limits": {"max_api_calls": 0, "max_spend": "0", "max_wall_seconds": 60},
    }
    verified = verify_plan_manifest(out, study, expected_run=actual, source_root=source)
    assert verified["run_binding_verified"] is True
    assert verified["matched_configuration_id"] == "diagnostic-scopebench"
    for key, changed in (("method", "unguarded"), ("repetitions", 2)):
        with pytest.raises(ValueError, match="differs"):
            verify_plan_manifest(
                out, study, expected_run={**actual, key: changed}, source_root=source
            )
    with pytest.raises(ValueError, match="limit"):
        verify_plan_manifest(
            out, study, expected_run={"limits": {"max_wall_seconds": 99}}, source_root=source
        )
    with pytest.raises(ValueError, match="unsupported"):
        verify_plan_manifest(out, study, expected_run={"invented": True}, source_root=source)
    assert (
        verify_plan_manifest(out, study, expected_run={}, source_root=source)[
            "run_binding_verified"
        ]
        is False
    )


def test_cli_freezes_real_plan_and_never_echoes_a_credential(files, capsys) -> None:
    from scripts.freeze_research_plan import main

    plan, study, _, out = files
    assert main(["freeze", "--plan", str(plan), "--study-dir", str(study), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["status"].startswith("frozen_protocol_candidate")
    raw = json.loads(plan.read_text())
    raw["configurations"][0]["settings"]["api_key"] = "secret-that-must-not-be-echoed"
    plan.write_text(json.dumps(raw))
    with pytest.raises(SystemExit) as error:
        main(["freeze", "--plan", str(plan), "--study-dir", str(study), "--out", str(out)])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "secret-that-must-not-be-echoed" not in captured.err + captured.out
    assert "must not contain credentials" in captured.err
