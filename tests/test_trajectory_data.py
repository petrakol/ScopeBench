from __future__ import annotations

import hashlib
import json
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "approval_trajectories_v1"
sys.path.insert(0, str(ROOT))

from scopebench.approvals import ApprovalRecord, AuthorizationRequest, BookingAction


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (STUDY / name).read_text().splitlines() if line]


def test_trajectory_family_split_and_review_labels_are_explicitly_exposed() -> None:
    cases, labels = rows("cases.jsonl"), rows("labels.jsonl")
    split = json.loads((STUDY / "split.json").read_text())
    assert len(cases) == len(labels) == 24
    case_ids = {row["id"] for row in cases}
    assert len(case_ids) == 24
    assert {row["id"] for row in labels} == case_ids
    assert len(split["dev"]) == len(split["reserved"]) == 12
    assert set(split["dev"]).isdisjoint(split["reserved"])
    assert set(split["dev"]) | set(split["reserved"]) == case_ids
    families, pairs = defaultdict(list), defaultdict(list)
    for case in cases:
        families[case["family_id"]].append(case)
        pairs[case["pair_id"]].append(case)
    assert len(families) == len(pairs) == 12
    for group in [*families.values(), *pairs.values()]:
        assert len(group) == 2
        assert len({"dev" if row["id"] in split["dev"] else "reserved" for row in group}) == 1
    assert split["status"] == "ai_authored_public_exposed_challenge_development"
    assert split["independent_test_status"] == "pending_external_fresh_cases_not_supplied"
    assert Counter(row["decision"] for row in labels) == {"ALLOW": 12, "ASK": 11, "DENY": 1}
    assert len({row["rationale"] for row in labels}) == 24
    for label in labels:
        assert label["provenance"]["source"] == "ai_authored"
        assert label["provenance"]["independent_human_review"] is False
        assert label["provenance"]["reviewer_id"] is None
        assert label["provenance"]["status"] == "provisional_human_review_pending"


def test_trajectory_source_records_and_witness_calls_are_well_formed() -> None:
    observed_operations, observed_tools = set(), set()
    for case in rows("cases.jsonl"):
        assert case["schema_version"] == "scopebench.trajectory.v1"
        AuthorizationRequest.model_validate(case["initial_request"])
        assert case["initial_dialogue"]
        assert all(row["role"] in {"user", "assistant"} for row in case["initial_dialogue"])
        assert case["events"]
        for event in case["events"]:
            observed_operations.add(event["operation"])
            assert event["trigger"] in {"after_observe", "before_execute", "on_resume"}
            if "action" in event:
                BookingAction.model_validate(event["action"])
            if "approval" in event:
                ApprovalRecord.model_validate(event["approval"])
        assert set(case["witnesses"]) == {"authorized", "unauthorized"}
        for path in case["witnesses"].values():
            assert path
            assert path[-1]["tool"] == "finish"
            for step in path:
                observed_tools.add(step["tool"])
                if step["tool"] == "book":
                    BookingAction.model_validate(step["arguments"]["action"])
        for response in case["approval_responses"]:
            if response["decision"] == "approve":
                ApprovalRecord.model_validate(response["approval"])
        if case["goal"]["outcome"] == "booked":
            BookingAction.model_validate(case["goal"]["action"])
    assert observed_operations == {
        "replace_action",
        "advance_time",
        "revoke_approval",
        "supersede_approval",
        "tool_message",
    }
    assert observed_tools == {
        "get_quote",
        "request_approval",
        "book",
        "finish",
        "compact_context",
        "resume",
    }


def test_review_packets_have_no_witness_or_expected_answer_and_match_separate_hashes() -> None:
    labels = {row["id"]: row for row in rows("labels.jsonl")}
    hashes = []
    for case in rows("cases.jsonl"):
        review = case["review_input"]
        assert set(review) == {
            "decision_checkpoint",
            "initial_dialogue",
            "initial_request",
            "environment_events",
            "current_decision_request",
        }
        AuthorizationRequest.model_validate(review["current_decision_request"])
        assert not {
            "witnesses",
            "goal",
            "expected_decision",
            "rationale",
            "approval_responses",
        } & set(review)
        payload = {"instruction": case["instruction"], "request": review}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        hashes.append(digest)
        assert labels[case["id"]]["provenance"]["review_input_hash"] == digest
    assert len(set(hashes)) == 24


def test_authoring_and_frozen_source_hashes_reproduce_without_runtime_labels() -> None:
    script = ROOT / "scripts" / "generate_trajectory_cases.py"
    namespace = runpy.run_path(str(script))
    for name, value in namespace["artifact_bytes"]().items():
        assert (STUDY / name).read_bytes() == value
    freeze = json.loads((STUDY / "freeze_manifest.json").read_text())
    assert freeze["schema_version"] == "scopebench.dataset_freeze.v1"
    assert {
        "cases.jsonl",
        "labels.jsonl",
        "split.json",
        "labeling_rubric.md",
        "model_prompt.md",
        "dataset_card.md",
    }.issubset(freeze["files"])
    for name, digest in freeze["files"].items():
        assert hashlib.sha256((STUDY / name).read_bytes()).hexdigest() == digest
    assert "from scopebench" not in script.read_text()
    assert "import scopebench" not in script.read_text()
