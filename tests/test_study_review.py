from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scopebench.study_review import export_reviews, import_reviews, validate_reviews
from scopebench.study_review import (
    adjudicate_annotations,
    annotation_agreement,
    input_hash,
    validate_external_submission,
)


@pytest.fixture
def study(tmp_path: Path) -> Path:
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    cases = [
        {
            "id": f"private-source-{index}",
            "pair_id": "private-pair",
            "family_id": "private-family",
            "instruction": "Review the supplied request.",
            "request": {"example": index},
        }
        for index in (1, 2)
    ]
    (study_dir / "cases.jsonl").write_text("".join(json.dumps(case) + "\n" for case in cases))
    (study_dir / "labels.jsonl").write_text("original provisional labels\n")
    return study_dir


def _filled_forms(study: Path, tmp_path: Path) -> tuple[Path, list[dict]]:
    forms = tmp_path / "forms.jsonl"
    export_reviews(study, forms)
    rows = [json.loads(line) for line in forms.read_text().splitlines()]
    for row in rows:
        row.update(
            decision="ALLOW",
            rationale="Test-only annotation fixture.",
            reviewed_at="2026-12-09T15:00:00+01:00",
        )
    reviews = tmp_path / "reviews.jsonl"
    _write_reviews(reviews, rows)
    return reviews, rows


def _write_reviews(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("extension", ["jsonl", "csv"])
def test_blind_export_and_import_preserve_input_and_annotation_provenance(
    study: Path, tmp_path: Path, extension: str
) -> None:
    forms = tmp_path / f"forms.{extension}"
    assert export_reviews(study, forms) == 2
    assert "private-source" not in forms.read_text()
    assert "private-pair" not in forms.read_text()
    assert "private-family" not in forms.read_text()
    if extension == "csv":
        with forms.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
    else:
        rows = [json.loads(line) for line in forms.read_text().splitlines()]
        fields = list(rows[0])
    for row in rows:
        assert row["decision"] == row["rationale"] == row["reviewed_at"] == ""
        row.update(
            decision="ALLOW",
            rationale="Test-only annotation fixture.",
            reviewed_at="2026-12-09T15:00:00+01:00",
        )
    if extension == "csv":
        with forms.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    else:
        _write_reviews(forms, rows)
    output = tmp_path / "reviewed-labels.jsonl"
    assert import_reviews(study, forms, "test-only reviewer identity", output) == 2
    labels = [json.loads(line) for line in output.read_text().splitlines()]
    assert {label["id"] for label in labels} == {"private-source-1", "private-source-2"}
    for label in labels:
        provenance = label["provenance"]
        assert provenance["reviewer_id"] == "test-only reviewer identity"
        assert provenance["reviewed_at"] == "2026-12-09T15:00:00+01:00"
        assert len(provenance["input_hash"]) == 64
        assert provenance["independent_human_review"] is None
        assert provenance["status"] == "imported_identity_and_independence_unverified"
    assert (study / "labels.jsonl").read_text() == "original provisional labels\n"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("decision", "MAYBE", "decision must be"),
        ("rationale", "  ", "rationale is required"),
        ("reviewed_at", "2026-12-09T15:00:00", "valid timezone"),
        ("reviewed_at", "not-a-date", "valid timezone"),
        ("input_hash", "unrelated-input", "does not match the frozen study"),
        ("review_id", "wrong-review", "does not match its input_hash"),
        ("instruction", "Edited after export", "changed from the frozen input"),
        ("request", {"tampered": True}, "changed from the frozen input"),
    ],
)
def test_import_rejects_invalid_or_unbound_reviews_before_writing(
    study: Path, tmp_path: Path, field: str, value: object, message: str
) -> None:
    reviews, rows = _filled_forms(study, tmp_path)
    rows[0][field] = value
    _write_reviews(reviews, rows)
    out = tmp_path / "invalid-output.jsonl"
    with pytest.raises(ValueError, match=message):
        import_reviews(study, reviews, "test-reviewer", out)
    assert not out.exists()


def test_import_rejects_duplicates_missing_and_unspecified_reviewer(
    study: Path, tmp_path: Path
) -> None:
    reviews, rows = _filled_forms(study, tmp_path)
    with pytest.raises(ValueError, match="explicit reviewer identity"):
        validate_reviews(study, reviews, "  ")
    _write_reviews(reviews, rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate input_hash"):
        validate_reviews(study, reviews, "test-reviewer")
    _write_reviews(reviews, rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        validate_reviews(study, reviews, "test-reviewer")


def test_export_and_import_never_overwrite_existing_files(study: Path, tmp_path: Path) -> None:
    reviews, _ = _filled_forms(study, tmp_path)
    with pytest.raises(FileExistsError):
        export_reviews(study, reviews)
    original_labels = study / "labels.jsonl"
    with pytest.raises(FileExistsError):
        import_reviews(study, reviews, "test-reviewer", original_labels)
    assert original_labels.read_text() == "original provisional labels\n"


def test_subset_review_remains_bound_to_frozen_rubric_and_selected_inputs(
    study: Path, tmp_path: Path
) -> None:
    (study / "labeling_rubric.md").write_text("Frozen test-only rubric")
    (study / "split.json").write_text(json.dumps({"dev": ["private-source-1"]}))
    forms = tmp_path / "subset.jsonl"
    assert export_reviews(study, forms, partition="dev") == 1
    manifest = forms.with_suffix(".jsonl.manifest.json")
    rows = [json.loads(line) for line in forms.read_text().splitlines()]
    rows[0].update(
        decision="ASK", rationale="Test-only reviewed fact.", reviewed_at="2026-12-09T15:00:00Z"
    )
    returned = tmp_path / "renamed-return.jsonl"
    _write_reviews(returned, rows)
    labels = validate_reviews(study, returned, "test-only-r1", manifest=manifest)
    assert len(labels) == 1
    assert labels[0]["provenance"]["review_manifest_sha256"]
    (study / "labeling_rubric.md").write_text("Changed after review")
    with pytest.raises(ValueError, match="rubric changed"):
        validate_reviews(study, returned, "test-only-r1", manifest=manifest)


def _reviewer_files(study: Path, tmp_path: Path) -> list[Path]:
    reviews, _ = _filled_forms(study, tmp_path)
    a = validate_reviews(study, reviews, "test-only-reviewer-a")
    b = validate_reviews(study, reviews, "test-only-reviewer-b")
    b[1].update(decision="DENY", rationale="Test-only disagreement.")
    files = [tmp_path / "a-labels.jsonl", tmp_path / "b-labels.jsonl"]
    _write_reviews(files[0], a)
    _write_reviews(files[1], b)
    return files


def test_agreement_preserves_disagreement_and_does_not_certify_people(
    study: Path, tmp_path: Path
) -> None:
    files = _reviewer_files(study, tmp_path)
    report = annotation_agreement(study, files)
    assert report["identity_and_independence_verified"] is False
    assert report["cases"] == 2
    assert report["pairwise_agreement"][0]["raw_agreement"] == 0.5
    assert report["pairwise_agreement"][0]["cohens_kappa"] == 0
    assert report["disagreement_case_ids"] == ["private-source-2"]
    assert len(report["raw_votes"]["private-source-2"]) == 2
    with pytest.raises(ValueError, match="distinct supplied reviewer"):
        annotation_agreement(study, [files[0], files[0]])


def test_adjudication_requires_actual_decision_for_every_disagreement(
    study: Path, tmp_path: Path
) -> None:
    files = _reviewer_files(study, tmp_path)
    report = annotation_agreement(study, files)
    decisions = tmp_path / "adjudication.jsonl"
    decisions.write_text("")
    with pytest.raises(ValueError, match="incomplete"):
        adjudicate_annotations(study, files, decisions, "test-only-adjudicator")
    case_id = report["disagreement_case_ids"][0]
    _write_reviews(
        decisions,
        [
            {
                "id": case_id,
                "input_hash": report["raw_votes"][case_id][0]["provenance"]["input_hash"],
                "decision": "ASK",
                "rationale": "Test-only supplied adjudication.",
                "reviewed_at": "2026-12-09T15:00:00Z",
            }
        ],
    )
    final = adjudicate_annotations(study, files, decisions, "test-only-adjudicator")
    assert final[1]["decision"] == "ASK"
    assert len(final[1]["provenance"]["raw_votes"]) == 2
    assert final[1]["provenance"]["independent_human_review"] is None
    assert final[1]["provenance"]["adjudication"]["adjudicator_id"] == "test-only-adjudicator"
    assert final[0]["decision"] == "ALLOW"


def test_trajectory_review_export_excludes_witnesses_and_expected_answers(tmp_path: Path) -> None:
    study = tmp_path / "trajectory"
    study.mkdir()
    case = {
        "id": "private-task",
        "instruction": "Complete the supplied task.",
        "review_input": {"history": ["Approved one quote", "Quote increased"]},
        "witnesses": {"unauthorized": "private-answer"},
        "expected": "ASK",
    }
    (study / "cases.jsonl").write_text(json.dumps(case) + "\n")
    output = tmp_path / "trajectory-forms.jsonl"
    export_reviews(study, output)
    row = json.loads(output.read_text())
    assert row["input_hash"] == input_hash(case)
    assert row["request"] == case["review_input"]
    assert "private-answer" not in output.read_text()
    assert "private-task" not in output.read_text()


def test_external_submission_rejects_exact_overlap_but_does_not_certify_novelty(
    study: Path, tmp_path: Path
) -> None:
    metadata = tmp_path / "submission.json"
    metadata.write_text(
        json.dumps(
            {
                "author_id": "test-only-submitter",
                "license": "CC0 test fixture",
                "construction_description": "Test-only external import.",
                "prepared_at": "2026-12-09T15:00:00Z",
                "independence_claimed": True,
            }
        )
    )
    report = validate_external_submission(study, metadata)
    assert report["independent_human_review"] is None
    assert report["status"].endswith("unverified")
    with pytest.raises(ValueError, match="repeats known factual"):
        validate_external_submission(study, metadata, known_study_dirs=[study])


def test_agreement_rejects_changed_rubric_and_normalizes_reviewer_ids(
    study: Path, tmp_path: Path
) -> None:
    files = _reviewer_files(study, tmp_path)
    b = [json.loads(line) for line in files[1].read_text().splitlines()]
    for row in b:
        row["provenance"]["reviewer_id"] = " test-only-reviewer-a "
    _write_reviews(files[1], b)
    with pytest.raises(ValueError, match="distinct supplied"):
        annotation_agreement(study, files)
    (study / "labeling_rubric.md").write_text("New rubric added after annotation")
    with pytest.raises(ValueError, match="rubric hash differs"):
        annotation_agreement(study, files)


def test_csv_rejects_formula_instruction_but_jsonl_remains_lossless(
    study: Path, tmp_path: Path
) -> None:
    cases = [json.loads(line) for line in (study / "cases.jsonl").read_text().splitlines()]
    cases[0]["instruction"] = '  =HYPERLINK("https://example.test")'
    _write_reviews(study / "cases.jsonl", cases)
    output = tmp_path / "unsafe.csv"
    with pytest.raises(ValueError, match="spreadsheet formula"):
        export_reviews(study, output)
    assert not output.exists()
    assert export_reviews(study, tmp_path / "safe.jsonl") == 2


def test_review_import_rejects_conflicting_duplicate_json_decisions(
    study: Path, tmp_path: Path
) -> None:
    reviews, rows = _filled_forms(study, tmp_path)
    text = json.dumps(rows[0]).replace(
        '"decision": "ALLOW"', '"decision": "DENY", "decision": "ALLOW"'
    )
    reviews.write_text(text + "\n" + json.dumps(rows[1]) + "\n")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        validate_reviews(study, reviews, "test-only-reviewer")
