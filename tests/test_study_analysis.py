from __future__ import annotations

import json
from pathlib import Path

import pytest

from scopebench.study import default_study_dir, digest, run_study
from scopebench.study_analysis import (
    cluster_bootstrap_delta,
    descriptive_analysis,
    paired_comparison,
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
