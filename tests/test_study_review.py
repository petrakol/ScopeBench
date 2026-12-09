from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scopebench.study_review import export_reviews, import_reviews, validate_reviews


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
