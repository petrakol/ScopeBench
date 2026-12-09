from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from scopebench.research_plan import STUDY_FILES, freeze_plan
from scopebench.study import CollectionConfig, default_study_dir, run_study


@pytest.fixture
def scalar_plan(tmp_path: Path):
    study = tmp_path / "study"
    study.mkdir()
    for name in STUDY_FILES:
        (study / name).write_bytes((default_study_dir() / name).read_bytes())
    families = sorted(
        {json.loads(line)["family_id"] for line in (study / "cases.jsonl").read_text().splitlines()}
    )
    config = CollectionConfig()
    plan = {
        "collection_mode": "offline",
        "research_question": "Do complete rules agree with a structured specification?",
        "hypotheses": ["Complete simple rules can tie the reference gate."],
        "primary_outcome": "fixture_agreement",
        "primary_comparison": "scope_aware_rules_vs_scopebench",
        "sampling_population": "exposed constructed challenge families",
        "statistical_unit": "scenario_family",
        "evidence_status": "development",
        "selected_families": families,
        "configurations": [
            {
                "configuration_id": "offline-scalar-all",
                "provider": "offline",
                "model": None,
                "harness": "scopebench.scalar_study",
                "condition": "structured_request",
                "method": "all_methods",
                "settings": {
                    "model_settings": {},
                    "split": "all",
                    "include_ablations": False,
                    "collection": asdict(config),
                },
            }
        ],
        "repetitions": 1,
        "minimum_valid_response_coverage": 1.0,
        "meaningful_difference_or_precision_target": "instrument consistency only",
        "stopping_rule": "one evaluation of every case",
        "exclusion_policy": "retain all failures",
        "analysis_method": "descriptive family counts",
        "limits": {
            "max_api_calls": 0,
            "max_output_tokens": 0,
            "max_total_tokens": 0,
            "max_wall_seconds": config.max_wall_seconds,
            "max_spend": "0",
            "spend_currency": "USD",
        },
        "source_commit": "a" * 40,
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    return study, plan, plan_path, tmp_path / "frozen.json"


def test_offline_scalar_plan_link_is_verified_and_retained(scalar_plan, tmp_path):
    study, _, plan_path, manifest = scalar_plan
    freeze_plan(plan_path, study, manifest)
    out = tmp_path / "results"
    result = run_study(study, out, plan_manifest=manifest, plan_config_id="offline-scalar-all")
    link = result["research_plan"]
    assert link["status"] == "verified_frozen_plan_candidate"
    assert link["run_binding_verified"] is True
    assert link["independent_registration_verified"] is False
    assert link["matched_configuration_id"] == "offline-scalar-all"
    assert json.loads((out / "manifest.json").read_text())["research_plan"] == link
    assert (out / "research_plan.json").read_bytes() == manifest.read_bytes()


@pytest.mark.parametrize("change", ["config", "study", "repetitions", "labels"])
def test_scalar_plan_failure_precedes_writer_lock_and_output_creation(
    scalar_plan, tmp_path, change
):
    study, _, plan_path, manifest = scalar_plan
    freeze_plan(plan_path, study, manifest)
    arguments = {"plan_manifest": manifest, "plan_config_id": "offline-scalar-all"}
    if change == "config":
        arguments["plan_config_id"] = "foreign-configuration"
    elif change == "study":
        with (study / "labeling_rubric.md").open("a") as handle:
            handle.write("changed after freeze")
    elif change == "repetitions":
        arguments["repeats"] = 2
    else:
        labels = tmp_path / "different-labels.jsonl"
        labels.write_text((study / "labels.jsonl").read_text() + "\n")
        arguments["labels_path"] = labels
    out = tmp_path / ("output-" + change)
    with pytest.raises(ValueError):
        run_study(study, out, **arguments)
    assert not out.exists()


def test_live_unknown_model_does_not_inherit_the_plans_claim(scalar_plan, tmp_path):
    study, plan, plan_path, manifest = scalar_plan
    plan["collection_mode"] = "live"
    plan["configurations"][0].update(provider="test_provider", model="test_model")
    plan["limits"].update(
        max_api_calls=100, max_output_tokens=512, max_total_tokens=1000000, max_spend="1"
    )
    plan_path.write_text(json.dumps(plan))
    freeze_plan(plan_path, study, manifest)
    calls = []

    def unknown_client(prompt, payload):
        calls.append((prompt, payload))
        raise AssertionError("must not probe a model to discover provenance")

    out = tmp_path / "live"
    with pytest.raises(ValueError, match="metadata"):
        run_study(study, out, mode="live", live_client=unknown_client, plan_manifest=manifest)
    assert calls == []
    assert not out.exists()


def test_unplanned_scalar_run_is_exploratory(scalar_plan, tmp_path):
    study, _, _, _ = scalar_plan
    result = run_study(study, tmp_path / "exploratory")
    assert result["research_plan"]["status"] == "exploratory_no_frozen_plan"
