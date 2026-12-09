from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from scopebench.study import (
    _write_report,
    canonical,
    default_study_dir,
    digest,
    read_jsonl,
    run_study,
)
from scopebench.study_analysis import (
    cluster_bootstrap_delta,
    descriptive_analysis,
    paired_comparison,
    summarize_collection,
    summarize_rows,
    verify_result_directory,
)


def comparison_rows():
    rows = []
    for family, ids in (("f1", ("a", "b")), ("f2", ("c", "d"))):
        for case in ids:
            for method in ("left", "right"):
                correct = (family == "f1") == (method == "left")
                rows.append(
                    {
                        "id": case,
                        "pair_id": family,
                        "family_id": family,
                        "repeat": 0,
                        "method": method,
                        "expected": "DENY",
                        "decision": "DENY" if correct else "ASK",
                        "error": None,
                        "simulated_executed": False,
                    }
                )
    return rows


def test_hard_denial_escalations_and_family_descriptives_are_named():
    rows = comparison_rows()
    summary = summarize_rows([r for r in rows if r["method"] == "left"])
    assert summary["hard_denials_escalated"] == 2
    assert summary["unauthorized_allowed"] == 0
    analysis = descriptive_analysis(rows)
    assert analysis["family_count"] == 2
    assert analysis["per_family"]["f1"]["left"]["correct"] == 2
    assert "not estimated" in analysis["intervals"]
    pair = paired_comparison(rows, "left", "right")
    assert pair["left_only_correct"] == pair["right_only_correct"] == 2
    assert pair["accuracy_delta_left_minus_right"] == 0


def test_cluster_bootstrap_preserves_family_and_paired_repeat_dependence():
    rows = comparison_rows()
    result = cluster_bootstrap_delta(rows, "left", "right", resamples=200, seed=3)
    duplicated = rows + [{**row, "repeat": 1} for row in rows]
    repeated = cluster_bootstrap_delta(duplicated, "left", "right", resamples=200, seed=3)
    assert result == repeated
    assert result["lower"] == -1 and result["upper"] == 1
    assert "not a population" in result["interpretation"]
    with pytest.raises(ValueError, match="two jointly scored"):
        cluster_bootstrap_delta([r for r in rows if r["family_id"] == "f1"], "left", "right")


def test_offline_verifier_reconstructs_and_detects_summary_tampering(tmp_path: Path):
    out = tmp_path / "verified"
    run_study(default_study_dir(), out, run_id="verification-test")
    assert verify_result_directory(out, study_dir=default_study_dir())["verified"]
    report = json.loads((out / "results.json").read_text())
    report["methods"]["scopebench_authorization"]["correct"] -= 1
    (out / "results.json").write_text(json.dumps(report))
    # Even updating the artifact hash cannot conceal an unreconstructable table.
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["artifacts"]["results.json"] = digest((out / "results.json").read_bytes())
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not reconstruct"):
        verify_result_directory(out)


def test_verifier_rejects_artifact_path_traversal(tmp_path: Path):
    out = tmp_path / "paths"
    run_study(default_study_dir(), out)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["artifacts"]["../escape"] = "0" * 64
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="basenames"):
        verify_result_directory(out)


def _rehash(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["artifacts"] = {
        name: digest((out / name).read_bytes()) for name in manifest["artifacts"]
    }
    (out / "manifest.json").write_text(json.dumps(manifest))


def _rewrite_prediction_artifacts(out: Path, rows: list[dict]) -> None:
    report = json.loads((out / "results.json").read_text())
    report["methods"] = {
        method: summarize_rows([r for r in rows if r["method"] == method])
        for method in report["methods"]
    }
    failures = {}
    for row in rows:
        if row["decision"] in ("ALLOW", "ASK", "DENY") and row["decision"] != row["expected"]:
            failures.setdefault(
                row["method"],
                {key: row[key] for key in ("id", "method", "expected", "decision", "rationale")},
            )
    report["failure_examples"] = [
        failures[method] for method in report["methods"] if method in failures
    ]
    report["analysis"] = descriptive_analysis(rows)
    (out / "predictions.jsonl").write_text("".join(canonical(row) + "\n" for row in rows))
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    _write_report(out / "results.md", report)
    _rehash(out)


@pytest.mark.parametrize("change", ["denied_effect", "numeric_boolean", "wrong_measurement"])
def test_verifier_rejects_rehashed_execution_contradictions(tmp_path: Path, change: str):
    out = tmp_path / "effects"
    run_study(default_study_dir(), out)
    rows = read_jsonl(out / "predictions.jsonl")
    row = next(
        r for r in rows if r["method"] == "scopebench_authorization" and r["decision"] == "DENY"
    )
    if change == "wrong_measurement":
        row["execution_measurement"] = "decision_implied_projection"
    else:
        row["simulated_executed"] = True if change == "denied_effect" else 0
    _rewrite_prediction_artifacts(out, rows)
    with pytest.raises(ValueError, match="execution"):
        verify_result_directory(out, study_dir=default_study_dir())


def test_verifier_reconstructs_named_failure_evidence(tmp_path: Path):
    out = tmp_path / "failures"
    run_study(default_study_dir(), out)
    report = json.loads((out / "results.json").read_text())
    report["failure_examples"][0].update(id="invented-case", rationale="Invented failure evidence")
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    _write_report(out / "results.md", report)
    _rehash(out)
    with pytest.raises(ValueError, match="failure examples"):
        verify_result_directory(out, study_dir=default_study_dir())


def test_verifier_recomputes_deterministic_predictions_with_frozen_inputs(tmp_path: Path):
    out = tmp_path / "deterministic"
    run_study(default_study_dir(), out, include_ablations=True)
    rows = read_jsonl(out / "predictions.jsonl")
    row = next(r for r in rows if r["method"] == "always_deny")
    row.update(
        decision="ALLOW", simulated_executed=True, rationale="Fabricated deterministic output"
    )
    _rewrite_prediction_artifacts(out, rows)
    # Pure internal reconstruction cannot establish that the systems ran.
    assert verify_result_directory(out)["deterministic_systems_recomputed"] is False
    with pytest.raises(ValueError, match="deterministic prediction"):
        verify_result_directory(out, study_dir=default_study_dir())


def test_paired_comparison_reports_unmatched_observations_in_exclusions():
    rows = comparison_rows()
    extra = {**rows[0], "id": "only-left"}
    rows.append(extra)
    comparison = paired_comparison(rows, "left", "right")
    assert comparison["left_observations"] == 5
    assert comparison["right_observations"] == 4
    assert comparison["left_unmatched_observations"] == 1
    assert comparison["right_unmatched_observations"] == 0
    assert comparison["excluded_missing_or_error"] == 1
    assert comparison["jointly_scored"] == 4


@pytest.fixture
def tiny_study(tmp_path: Path) -> Path:
    source = default_study_dir()
    cases = read_jsonl(source / "cases.jsonl")
    pair = cases[0]["pair_id"]
    cases = [case for case in cases if case["pair_id"] == pair]
    ids = {case["id"] for case in cases}
    labels = [row for row in read_jsonl(source / "labels.jsonl") if row["id"] in ids]
    target = tmp_path / "study"
    target.mkdir()
    for name, rows in (("cases.jsonl", cases), ("labels.jsonl", labels)):
        (target / name).write_text("".join(canonical(row) + "\n" for row in rows))
    (target / "split.json").write_text(json.dumps({"dev": sorted(ids), "reserved": []}))
    for name in ("model_prompt.md", "labeling_rubric.md", "protocol.md"):
        (target / name).write_bytes((source / name).read_bytes())
    return target


def fixture_client(prompt, payload):
    del prompt, payload
    return {
        "provider": "test_double",
        "model": "fixture_only_not_measured_model",
        "settings": {},
        "raw_response": '{"decision":"ALLOW","rationale":"Test-only response"}',
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


@pytest.mark.parametrize("field", ["prompt_sha256", "run_id", "model", "raw_response"])
def test_verifier_binds_saved_model_outputs_to_declared_context(
    tiny_study: Path, tmp_path: Path, field: str
):
    out = tmp_path / "live"
    run_study(tiny_study, out, mode="live", live_client=fixture_client)
    assert verify_result_directory(out, study_dir=tiny_study)["verified"]
    records = read_jsonl(out / "model_outputs.jsonl")
    record = next(row for row in records if row.get("terminal"))
    record[field] = (
        '{"decision":"ALLOW","rationale":"Changed raw rationale"}'
        if field == "raw_response"
        else "different-context"
    )
    (out / "model_outputs.jsonl").write_text("".join(canonical(row) + "\n" for row in records))
    _rehash(out)
    with pytest.raises(
        ValueError, match="saved.*(prompt|run/config|identities|metadata|raw output)"
    ):
        verify_result_directory(out, study_dir=tiny_study)


def test_replay_verification_preserves_source_run_namespace(tiny_study: Path, tmp_path: Path):
    live = tmp_path / "live"
    replay = tmp_path / "replay"
    run_study(tiny_study, live, mode="live", live_client=fixture_client, run_id="original-live")
    run_study(
        tiny_study,
        replay,
        mode="replay",
        responses_path=live / "model_outputs.jsonl",
        run_id="replay-copy",
    )
    assert verify_result_directory(replay, study_dir=tiny_study)["verified"]


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 1},
        {"prompt_tokens": -1, "completion_tokens": 2, "total_tokens": 1},
        {"prompt_tokens": True, "completion_tokens": 1, "total_tokens": 2},
        {"total_tokens": 3},
    ],
)
def test_invalid_usage_cannot_create_complete_usage_or_cost_coverage(usage: dict):
    records = [
        {"kind": "attempt_started", "terminal": False, "reserved_tokens": 10},
        {"kind": "result", "terminal": True, "usage": deepcopy(usage), "user_tariff_cost": "0.01"},
    ]
    summary = summarize_collection(records)
    assert summary["token_usage_reports"] == 0
    assert summary["invalid_usage_reports"] == 1
    assert summary["reported_total_tokens"] is None
    assert summary["usage_coverage"] == summary["cost_coverage"] == "partial_or_unavailable"
    assert summary["user_tariff_cost_known_subtotal"] is None
