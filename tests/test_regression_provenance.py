from __future__ import annotations

from scopebench.bench.dataset import default_cases_path, load_cases
from scopebench.redteam.generate import generate_cases


def test_legacy_annotations_are_explicit_regression_material() -> None:
    cases_dir = default_cases_path().parent
    for path in (cases_dir / "examples.jsonl", cases_dir / "redteam.jsonl"):
        for case in load_cases(path):
            assert case.expected_rationale.startswith(case.expected_decision + ":")
            assert case.annotation_provenance is not None
            assert case.annotation_provenance["independent_review"] is False


def test_generated_redteam_vectors_are_real_regression_snapshots() -> None:
    for case in generate_cases(count=50):
        assert case.annotation_provenance["decision"] == "evaluator_snapshot"
        assert any(
            value > 0
            for vector in case.expected_step_vectors
            for key, value in vector.items()
            if key != "step_id"
        )
