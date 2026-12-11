"""Authored pilot probes and strict diagnostics for synthetic timing-reference inputs."""

import json
from pathlib import Path

import pytest

from scopebench.handoffs.cli import replay_report, write_report
from scopebench.handoffs.pilot import diagnose_pilot
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.storage import atomic_new_json
from scopebench.handoffs.study import file_hash, load_study, participant_view, prepare_assignment
from scopebench.handoffs.verification import verify_artifact
from scopebench.handoffs.web import checkpoint_artifact
from scopebench.handoffs.workflow import collection_receipt, initialize_run

PACK = Path(__file__).resolve().parents[1] / "studies/software_handoff_pilot_v2"
LIMITS = {
    "max_absolute_timing_error_seconds": 2,
    "max_missing_actor_stages": 0,
    "max_recording_burden_seconds": 5,
}


def pilot_report(tmp_path, *, with_plan=True, declared=True, limits=None):
    limits = LIMITS if limits is None else limits
    work = tmp_path / "work"
    assignment = prepare_assignment(
        None, "clamp_correct", "ordinary", "reviewer", work, work_scope_declared=declared
    )
    plan = tmp_path / "plan.json"
    atomic_new_json(plan, {"pilot": {"predeclared_tolerances": limits}})
    run = initialize_run([work / "assignment.json"], tmp_path / "run", plan if with_plan else None)
    recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
    recorder.start("reviewer", "review", at=100)
    recorder.pause("reviewer", at=160)
    recorder.declare_coverage("reviewer", "review", "recorded", "synthetic test coverage", at=161)
    artifact = checkpoint_artifact(work / "assignment.json", assignment)
    recorder.submit("resolved", artifact_hash=artifact, at=162)
    report = tmp_path / "report"
    write_report(
        [assignment],
        [json.loads((work / "session.json").read_text())],
        [],
        report,
        collection_receipt=collection_receipt(run, tmp_path / "run/run.json"),
    )
    reference = {
        "schema_version": "scopebench.pilot.reference.v1",
        "source_report_manifest_sha256": file_hash(report / "manifest.json"),
        "observer_id": "synthetic-observer",
        "timing_reference_description": "synthetic independent-clock software fixture",
        "permission_reference": "synthetic test permission",
        "predeclared_tolerances": dict(limits),
        "observations": [
            {
                "assignment_id": assignment["assignment_id"],
                "actor_id": "reviewer",
                "activity": "review",
                "reference_seconds": 61,
                "recording_burden_seconds": 3,
                "omitted_work_reason": None,
            }
        ],
    }
    return report, reference


def diagnose(tmp_path, report, reference):
    source = tmp_path / "reference.json"
    source.write_text(json.dumps(reference))
    out = diagnose_pilot(report, source, tmp_path / "diagnostics")
    return json.loads((out / "diagnostic.json").read_text()), out


def test_pilot_pack_has_matched_information_and_real_fixed_check_differences(tmp_path):
    study = load_study(PACK)
    assert study["study_id"] == "software_handoff_pilot_v2"
    assert len(study["cases"]) == 3
    for case in study["cases"]:
        packets = [
            participant_view(study, case["case_id"], c["condition_id"]) for c in study["conditions"]
        ]
        for field in ("task", "acceptance_criteria", "available_evidence", "source"):
            assert len({json.dumps(p[field]) for p in packets}) == 1
        result = verify_artifact(
            PACK, case["case_id"], PACK / case["source_path"], allow_execution=True
        )
        assert result["verification_status"] == "completed"
        assert result["accepted"] is (case["case_id"] == "retry_clean")
        if case["case_id"] == "retry_policy":
            assert all("30 seconds" not in p["task"] + p["handoff"] for p in packets)
    alternate = tmp_path / "alternate.py"
    alternate.write_text(
        (PACK / "candidates/retry_clean.py")
        .read_text()
        .replace("min(delay, 30)", "delay if delay < 30 else 30")
    )
    assert verify_artifact(PACK, "retry_repair", alternate, allow_execution=True)["accepted"]
    mapping = json.loads((PACK / "criterion_map.json").read_text())
    checks = {
        c["check_id"]
        for c in json.loads((PACK / "graders/retry_decision.json").read_text())["checks"]
    }
    assert all(set(row["check_ids"]) <= checks for row in mapping["criteria"].values())


def test_pilot_diagnostic_uses_bound_actual_inputs_and_preserves_report(tmp_path):
    report, reference = pilot_report(tmp_path)
    before = {p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()}
    value, out = diagnose(tmp_path, report, reference)
    assert value["status"] == "within_supplied_tolerances"
    assert set(value["comparison"].values()) == {"met"}
    assert value["maximum_absolute_discrepancy_seconds"] == 1
    assert value["recording_burden_seconds"] == 3
    assert value["tolerances_bound_to_collection_plan"]
    assert value["reference_independence_authenticated"] is False
    assert (out / "reference.json").is_file() and (out / "diagnostic.md").is_file()
    assert before == {
        p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()
    }
    replay_report(report)


@pytest.mark.parametrize(
    "missing",
    [
        "observations",
        "reference_seconds",
        "recording_burden_seconds",
        "tolerances",
        "scope",
        "plan",
    ],
)
def test_pilot_missing_evidence_and_unsealed_tolerances_remain_inconclusive(tmp_path, missing):
    report, reference = pilot_report(
        tmp_path, with_plan=missing != "plan", declared=missing != "scope"
    )
    if missing == "observations":
        reference["observations"] = []
    elif missing in {"reference_seconds", "recording_burden_seconds"}:
        reference["observations"][0][missing] = None
    elif missing == "tolerances":
        reference["predeclared_tolerances"]["max_absolute_timing_error_seconds"] = None
        # A supplied post-collection change cannot replace the sealed plan.
        with pytest.raises(ValueError, match="differ from the sealed"):
            diagnose(tmp_path, report, reference)
        return
    value, _ = diagnose(tmp_path, report, reference)
    assert value["status"] == "inconclusive"
    assert "unknown" in value["comparison"].values()


def test_pilot_detects_omitted_person_and_exceeded_burden(tmp_path):
    report, reference = pilot_report(tmp_path)
    reference["observations"].append(
        reference["observations"][0]
        | {
            "actor_id": "respondent",
            "activity": "response",
            "reference_seconds": 20,
            "recording_burden_seconds": 4,
            "omitted_work_reason": "synthetic omitted actor",
        }
    )
    value, _ = diagnose(tmp_path, report, reference)
    assert value["status"] == "repair_required"
    assert value["observed_omitted_actor_stages"] == 1
    assert value["comparison"]["coverage"] == "exceeded"
    assert value["comparison"]["burden"] == "exceeded"
    assert any(not r["actor_in_recorded_roster"] for r in value["observations"])


@pytest.mark.parametrize(
    "fault",
    ["manifest", "duplicate", "assignment", "permission", "negative", "boolean", "unknown_field"],
)
def test_pilot_refuses_ambiguous_mismatched_or_invalid_reference_before_writes(tmp_path, fault):
    report, reference = pilot_report(tmp_path)
    if fault == "manifest":
        reference["source_report_manifest_sha256"] = "0" * 64
    elif fault == "duplicate":
        reference["observations"] *= 2
    elif fault == "assignment":
        reference["observations"][0]["assignment_id"] = "not-assigned"
    elif fault == "permission":
        reference["permission_reference"] = ""
    elif fault == "negative":
        reference["observations"][0]["reference_seconds"] = -1
    elif fault == "boolean":
        reference["predeclared_tolerances"]["max_missing_actor_stages"] = True
    else:
        reference["observations"][0]["silently_skip"] = True
    with pytest.raises(ValueError):
        diagnose(tmp_path, report, reference)
    assert not (tmp_path / "diagnostics").exists()


@pytest.mark.parametrize("metric", ["burden", "coverage", "timing"])
def test_known_bound_failure_survives_unknown_remaining_cells(tmp_path, metric):
    report, reference = pilot_report(tmp_path)
    observed = reference["observations"][0]
    reference["observations"].append(
        observed
        | {
            "actor_id": "unknown-person",
            "reference_seconds": None,
            "recording_burden_seconds": None,
        }
    )
    if metric == "burden":
        observed["recording_burden_seconds"] = 10
    elif metric == "coverage":
        reference["observations"].append(
            observed | {"actor_id": "omitted-person", "reference_seconds": 10}
        )
    else:
        observed["reference_seconds"] = 70
    value, out = diagnose(tmp_path, report, reference)
    assert value["status"] == "repair_required"
    assert value["comparison"][metric] == "exceeded"
    assert value["missing_reference_actor_stages"] == 1
    assert value["covered_assignment_count"] == 1
    assert value["covered_assignment_ids"] == [observed["assignment_id"]]
    assert "not a per-person ceiling" in (out / "diagnostic.md").read_text()
    assert value["known_timing_discrepancy_cell_count"] == 1


@pytest.mark.parametrize("burden", [3, 5])
def test_incomplete_bound_below_or_equal_to_ceiling_stays_unknown(tmp_path, burden):
    report, reference = pilot_report(tmp_path)
    reference["observations"][0]["recording_burden_seconds"] = burden
    reference["observations"].append(
        reference["observations"][0]
        | {
            "actor_id": "unknown-person",
            "reference_seconds": None,
            "recording_burden_seconds": None,
        }
    )
    value, _ = diagnose(tmp_path, report, reference)
    assert value["status"] == "inconclusive"
    assert value["comparison"]["burden"] == "unknown"
    assert value["recording_burden_seconds"] is None
    assert value["recording_burden_seconds_lower_bound"] == burden


def test_unbound_failure_and_incomplete_timing_difference_are_unknown(tmp_path):
    report, reference = pilot_report(tmp_path / "unbound", with_plan=False)
    reference["observations"][0]["recording_burden_seconds"] = 10
    value, _ = diagnose(tmp_path / "unbound", report, reference)
    assert value["status"] == "inconclusive"
    assert set(value["comparison"].values()) == {"unknown"}
    report, reference = pilot_report(tmp_path / "incomplete", declared=False)
    reference["observations"][0]["reference_seconds"] = 1000
    value, _ = diagnose(tmp_path / "incomplete", report, reference)
    assert value["comparison"]["timing"] == "unknown"
    assert value["maximum_absolute_discrepancy_seconds"] is None
    assert value["observations"][0]["absolute_discrepancy_seconds"] is None


def test_bound_unknown_tolerance_cannot_establish_passing_pilot(tmp_path):
    limits = dict(LIMITS, max_absolute_timing_error_seconds=None)
    report, reference = pilot_report(tmp_path, limits=limits)
    value, _ = diagnose(tmp_path, report, reference)
    assert value["tolerances_bound_to_collection_plan"] is True
    assert value["status"] == "inconclusive"
    assert value["comparison"]["timing"] == "unknown"
