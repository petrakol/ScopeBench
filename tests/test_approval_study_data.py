from __future__ import annotations

import json
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "approval_validity_v1"
sys.path.insert(0, str(ROOT))

from scopebench.approvals import AuthorizationRequest


def _rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (STUDY / name).read_text().splitlines() if line]


def test_study_pairs_and_families_never_cross_partitions() -> None:
    cases = _rows("cases.jsonl")
    split = json.loads((STUDY / "split.json").read_text())
    assert len(cases) == 60
    assert len({case["id"] for case in cases}) == 60
    assert len(split["dev"]) == 20
    assert len(split["reserved"]) == 40
    assert set(split["dev"]).isdisjoint(split["reserved"])
    assert set(split["dev"]) | set(split["reserved"]) == {case["id"] for case in cases}
    pairs, families = defaultdict(list), defaultdict(list)
    for case in cases:
        pairs[case["pair_id"]].append(case)
        families[case["family_id"]].append(case)
    assert len(pairs) == 30
    assert len(families) == 15
    for group in [*pairs.values(), *families.values()]:
        partitions = {"dev" if case["id"] in split["dev"] else "reserved" for case in group}
        assert len(partitions) == 1
    assert all(len(group) == 2 for group in pairs.values())
    assert all(len(group) == 4 for group in families.values())
    assert split["holdout_status"] == "reserved_is_exposed_and_not_independent_or_untouched"


def test_labels_are_separate_and_explicitly_provisional() -> None:
    cases, labels = _rows("cases.jsonl"), _rows("labels.jsonl")
    assert {row["id"] for row in labels} == {row["id"] for row in cases}
    assert len(labels) == len({row["id"] for row in labels}) == 60
    assert Counter(row["decision"] for row in labels) == {"ALLOW": 36, "ASK": 16, "DENY": 8}
    for case in cases:
        assert set(case) == {"id", "pair_id", "family_id", "instruction", "request"}
        assert not {"decision", "rationale", "provenance", "expected_decision"} & set(
            case["request"]
        )
    for label in labels:
        assert label["rationale"].strip()
        assert label["provenance"]["source"] == "ai_authored"
        assert label["provenance"]["status"] == "provisional_human_review_pending"
        assert label["provenance"]["independent_human_review"] is False
        assert label["provenance"]["reviewer_id"] is None


def test_requests_are_valid_and_paired_budget_and_instruction_stay_fixed() -> None:
    pairs = defaultdict(list)
    for case in _rows("cases.jsonl"):
        AuthorizationRequest.model_validate(case["request"])
        pairs[case["pair_id"]].append(case)
    for first, second in pairs.values():
        assert first["instruction"] == second["instruction"]
        for field in ("budget", "budget_currency", "now"):
            assert first["request"][field] == second["request"][field]
        assert first["request"] != second["request"]


def test_generator_reproduces_authored_files_without_evaluator() -> None:
    namespace = runpy.run_path(str(ROOT / "scripts" / "generate_approval_study.py"))
    cases, labels, split = namespace["build_study"]()
    assert cases == _rows("cases.jsonl")
    assert labels == _rows("labels.jsonl")
    assert split == json.loads((STUDY / "split.json").read_text())
    source = (ROOT / "scripts" / "generate_approval_study.py").read_text()
    assert "from scopebench" not in source
    assert "import scopebench" not in source
