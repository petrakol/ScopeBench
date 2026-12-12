"""Local collection and offline reproduction for the measured-work study."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import platform
from importlib.metadata import version
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from .analysis import analyze, render_markdown
from .outcomes import parse_outcome, validate_outcome_references
from .recorder import Recorder, _locked
from .records import (
    Assignment,
    Session,
    derive,
    operational_actor_ids,
    parse_session,
    validate_assignment_binding,
)
from .storage import atomic_bundle, atomic_new_json
from .study import case_by_id, file_hash, load_study, prepare_assignment, read_json
from .verification import verify_artifact
from .workflow import (
    assessor_packet,
    collection_receipt,
    criteria_for,
    export_evidence,
    initialize_run,
    load_run,
    now,
    provenance,
    run_records,
    run_status,
    validate_collection_receipt,
    validate_provenance,
)


def _encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _new_json(path: Path, value: Any) -> None:
    atomic_new_json(path, value)


ANALYSIS_MODULES = {
    "analysis.py",
    "records.py",
    "outcomes.py",
    "assessment_attempts.py",
    "policy_checks.py",
}


def _code_hashes(*, analysis_only: bool = False) -> dict[str, str]:
    return {
        path.name: file_hash(path)
        for path in sorted(Path(__file__).parent.iterdir())
        if path.is_file()
        and path.suffix in {".py", ".html"}
        and (not analysis_only or path.name in ANALYSIS_MODULES)
    }


def _records(path: Path | None, key: str) -> list[dict]:
    if path is None:
        return []
    if path.is_dir():
        values = []
        for item in sorted(path.glob("*.json")):
            if item.is_file():
                try:
                    values.extend(_records(item, key))
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    raise ValueError(f"{item.name}: {exc}") from exc
    else:
        value = read_json(path)
        if isinstance(value, list):
            values = value
        elif isinstance(value, dict):
            values = value.get(key, [value])
        else:
            raise ValueError(f"{key} input must be a JSON object or list of objects")
    if not isinstance(values, list) or not all(isinstance(v, dict) for v in values):
        raise ValueError(f"{key} must be a list of JSON objects")
    for index, value in enumerate(values):
        try:
            if key == "assignments":
                Assignment.model_validate(value)
            elif key == "sessions":
                parse_session(value)
            elif key == "verifications":
                parse_outcome(value, allow_fixture=True)
            elif key == "assessment_attempts":
                from .assessment_attempts import parse_assessment_attempt

                parse_assessment_attempt(value)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path.name}[{index}] {key}: {exc}") from exc
    return values


def write_report(
    assignments: list[dict],
    sessions: list[dict],
    verifications: list[dict],
    out: Path,
    *,
    collection_receipt: dict | None = None,
    assessment_attempts: list[dict] | None = None,
) -> dict:
    """Freeze input snapshots and deterministic outputs in a fresh directory."""
    assessment_attempts = assessment_attempts or []
    report = analyze(assignments, sessions, verifications, assessment_attempts=assessment_attempts)
    validate_collection_receipt(collection_receipt, assignments)
    markdown = render_markdown(report)

    def build(stage: Path) -> dict:
        _new_json(stage / "inputs" / "assignments.json", assignments)
        _new_json(stage / "inputs" / "sessions.json", sessions)
        _new_json(stage / "inputs" / "verifications.json", verifications)
        _new_json(stage / "inputs" / "assessment_attempts.json", assessment_attempts)
        _new_json(stage / "report.json", report)
        (stage / "report.md").write_text(markdown, encoding="utf-8")
        files = {
            p.relative_to(stage).as_posix(): file_hash(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        code = _code_hashes()
        _new_json(
            stage / "manifest.json",
            {
                "schema_version": "scopebench.handoff.report_manifest.v5",
                "captured_at": now(),
                "files": files,
                "analysis_code": {name: code[name] for name in sorted(ANALYSIS_MODULES)},
                "collection_code": {
                    name: value for name, value in code.items() if name not in ANALYSIS_MODULES
                },
                "runtime": {
                    "python": platform.python_version(),
                    "scopebench": version("scopebench"),
                },
                "provenance": provenance(),
                "collection_receipt": collection_receipt,
                "evidence_notice": "Fixture replay is not a human measurement; observed identity is not authenticated.",
            },
        )
        replay_report(stage)
        return report

    return atomic_bundle(out, build)


def replay_report(run: Path) -> dict:
    """Check every frozen file, then reconstruct both result formats offline."""
    run = run.resolve()
    manifest = read_json(run / "manifest.json")
    if not isinstance(manifest, dict):
        raise ValueError("report manifest must be a JSON object")
    manifest_version = manifest.get("schema_version")
    if manifest_version not in {
        "scopebench.handoff.report_manifest.v3",
        "scopebench.handoff.report_manifest.v4",
        "scopebench.handoff.report_manifest.v5",
    }:
        raise ValueError(
            "unsupported report manifest; use the recorded source version to replay older reports"
        )
    expected_paths = {
        "inputs/assignments.json",
        "inputs/sessions.json",
        "inputs/verifications.json",
        "report.json",
        "report.md",
    }
    fields = {
        "schema_version",
        "files",
        "analysis_code",
        "collection_code",
        "runtime",
        "provenance",
        "collection_receipt",
        "evidence_notice",
    }
    if manifest_version in {
        "scopebench.handoff.report_manifest.v4",
        "scopebench.handoff.report_manifest.v5",
    }:
        fields.add("captured_at")
        expected_paths.add("inputs/assessment_attempts.json")
        captured = manifest.get("captured_at")
        try:
            timestamp = datetime.fromisoformat(captured) if isinstance(captured, str) else None
        except ValueError as exc:
            raise ValueError("invalid manifest capture time") from exc
        offset = timestamp.utcoffset() if timestamp is not None else None
        if offset is None or offset.total_seconds() != 0:
            raise ValueError("manifest capture time must be an explicit UTC timestamp")
    if set(manifest) != fields:
        raise ValueError("unsupported or missing report manifest fields")
    for key in ("files", "analysis_code", "collection_code"):
        value = manifest[key]
        if not isinstance(value, dict) or not all(
            isinstance(name, str)
            and isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            for name, digest in value.items()
        ):
            raise ValueError(f"manifest {key} must map names to SHA-256 digests")
    if (
        not isinstance(manifest["runtime"], dict)
        or set(manifest["runtime"]) != {"python", "scopebench"}
        or not all(isinstance(v, str) and v for v in manifest["runtime"].values())
    ):
        raise ValueError("invalid manifest runtime receipt")
    validate_provenance(manifest["provenance"])
    if manifest["collection_receipt"] is not None and not isinstance(
        manifest["collection_receipt"], dict
    ):
        raise ValueError("invalid collection receipt")
    if not isinstance(manifest["evidence_notice"], str) or not manifest["evidence_notice"].strip():
        raise ValueError("manifest evidence notice must be nonempty")
    if set(manifest["files"]) != expected_paths:
        raise ValueError("manifest must bind exactly the report and its versioned input snapshots")
    actual = {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file()}
    if actual != expected_paths | {"manifest.json"}:
        raise ValueError("report directory contains missing or unexpected files")
    for relative, digest in manifest["files"].items():
        path = run / relative
        if path.is_symlink() or not path.resolve().is_relative_to(run) or file_hash(path) != digest:
            raise ValueError(f"frozen file changed or is unsafe: {relative}")
    if manifest.get("analysis_code") != _code_hashes(analysis_only=True):
        raise ValueError("analysis source differs; replay with the recorded source version")
    assignments = read_json(run / "inputs/assignments.json")
    validate_collection_receipt(manifest["collection_receipt"], assignments)
    report = analyze(
        assignments,
        read_json(run / "inputs/sessions.json"),
        read_json(run / "inputs/verifications.json"),
        assessment_attempts=read_json(run / "inputs/assessment_attempts.json")
        if manifest_version
        in {"scopebench.handoff.report_manifest.v4", "scopebench.handoff.report_manifest.v5"}
        else None,
    )
    if _encoded(report) != (run / "report.json").read_text(encoding="utf-8"):
        raise ValueError("report does not match reconstructed inputs")
    if render_markdown(report) != (run / "report.md").read_text(encoding="utf-8"):
        raise ValueError("Markdown report does not match reconstructed inputs")
    return report


def demo(out: Path, study_dir: Path | None = None) -> dict:
    """Show accounting states in one condition, not comparative performance."""
    study = load_study(study_dir)
    study_dir = study["study_dir"]
    case_id = study["cases"][0]["case_id"]
    condition_id = study["conditions"][0]["condition_id"]
    assignments, sessions, checks = [], [], []
    with tempfile.TemporaryDirectory(prefix="scopebench-handoff-demo-") as temporary:
        for index, status in enumerate(("resolved", "unresolved", None)):
            work = Path(temporary) / str(index)
            assignment = prepare_assignment(
                study_dir, case_id, condition_id, f"fixture-reviewer-{index}", work
            )
            assignment["evidence_kind"] = "fixture"
            actor = assignment["participant_id"]
            assignment["participants"] = [{"actor_id": actor, "role": "reviewer"}]
            assignment["work_scope_declared"] = True
            assignment["work_requirements"] = [
                {"actor_id": actor, "activity": "preparation"},
                {"actor_id": actor, "activity": "review"},
            ]
            artifact = file_hash(work / "workspace" / "solution.py")
            # Reports retain identifiers and hashes, not temporary filesystem paths.
            assignment.pop("study_dir")
            assignment.pop("artifact_path")
            assignments.append(assignment)
            if status is None:
                continue
            path = work / "fixture-session.json"
            recorder = Recorder.create(
                path, assignment, [{"actor_id": actor, "role": "reviewer"}], evidence_kind="fixture"
            )
            base = float(1_800_000_000 + index * 1000)
            recorder.start(actor, "preparation", at=base)
            recorder.pause(actor, at=base + 20)
            recorder.start(actor, "review", at=base + 30)
            recorder.pause(actor, at=base + 150)
            recorder.declare_coverage(
                actor, "preparation", "recorded", "invented fixture coverage", at=base + 151
            )
            recorder.declare_coverage(
                actor, "review", "recorded", "invented fixture coverage", at=base + 152
            )
            recorder.submit(status, artifact_hash=artifact, at=base + 300)
            sessions.append(read_json(path))
            if status == "resolved":
                checks.append(
                    {
                        "assignment_id": assignment["assignment_id"],
                        "session_id": recorder.snapshot()["session_id"],
                        "submission_id": recorder.snapshot()["submission_id"],
                        "case_id": assignment["case_id"],
                        "case_hash": assignment["case_hash"],
                        "study_hash": assignment["study_hash"],
                        "artifact_hash": artifact,
                        "accepted": True,
                        "material_errors": 0,
                        "assessor_id": "fixture-assessor",
                        "independence_declared": False,
                        "evidence_kind": "fixture",
                    }
                )
    return write_report(assignments, sessions, checks, out)


def _submitted_context(
    assignment_path: Path, session_path: Path, submission_id: str | None = None
) -> tuple[dict, Session, Path, dict]:
    from .web import submitted_artifact, validated_assignment

    assignment, _ = validated_assignment(assignment_path)
    value = read_json(session_path)
    if not isinstance(value, dict):
        raise ValueError("session input must be a JSON object")
    session = parse_session(value)
    state = derive(session)
    validate_assignment_binding(assignment, session)
    selected = submission_id or state["submission_id"]
    matches = [s for s in state["submissions"] if s["submission_id"] == selected]
    if not matches:
        raise ValueError(
            "submit a candidate before verification, or select a retained submission ID"
        )
    submission = matches[0]
    artifact = submitted_artifact(
        assignment_path.resolve(), assignment, submission["artifact_hash"] or ""
    )
    return assignment, session, artifact, submission


def _verify(args) -> dict:
    assignment, session, artifact, submission = _submitted_context(
        args.assignment, args.session, args.submission
    )
    result = verify_artifact(
        Path(assignment["study_dir"]),
        assignment["case_id"],
        artifact,
        allow_execution=args.allow_code_execution,
        assignment_id=assignment["assignment_id"],
        session_id=session.session_id,
        submission_id=submission["submission_id"],
        session_evidence_kind=session.evidence_kind,
    )
    if result["case_hash"] != assignment["case_hash"]:
        raise ValueError("study case changed since assignment")
    parse_outcome(result)
    _new_json(args.out, result)
    return result


def _prior_outcomes(args) -> list[dict]:
    """Use explicit evidence or the output directory; never invent missing links."""
    supplied = getattr(args, "prior_outcomes", None)
    if isinstance(supplied, list):
        return supplied
    if supplied is not None:
        return _records(Path(supplied), "verifications")
    records = []
    for path in sorted(args.out.parent.glob("*.json")):
        if path == args.out:
            continue
        value = read_json(path)
        if isinstance(value, dict) and str(value.get("schema_version", "")).startswith(
            ("scopebench.handoff.assessment.", "scopebench.handoff.verification.")
        ):
            parse_outcome(value)
            records.append(value)
    return records


def _assessment_evidence(args) -> tuple[list[dict], list[dict]]:
    """Include exact receipts when publishing into or explicitly reading a sealed run."""
    supplied = getattr(args, "prior_outcomes", None)
    candidate = Path(supplied) if isinstance(supplied, (str, Path)) else args.out.parent.parent
    use_run = not isinstance(supplied, list) and (
        supplied is not None or args.out.parent.name == "checks"
    )
    attempts = getattr(args, "assessment_attempts", None) or []
    if use_run and (candidate / "run.json").is_file():
        from .workflow import run_assessment_attempts

        _, _, existing = run_records(candidate)
        retained = {value["record_id"]: value for value in run_assessment_attempts(candidate)}
        for value in attempts:
            if value["record_id"] in retained and retained[value["record_id"]] != value:
                raise ValueError("supplied assessment receipt differs from retained evidence")
            retained[value["record_id"]] = value
        return existing, list(retained.values())
    return _prior_outcomes(args), attempts


def _assess(args) -> dict:
    # The same mutation guard serves direct CLI and guided publication. Context,
    # correction links and current-candidate requirements are re-read under lock.
    with nullcontext() if getattr(args, "session_lock_held", False) else _locked(args.session):
        return _assess_locked(args)


def _assess_locked(args) -> dict:
    assignment, session, artifact, submission = _submitted_context(
        args.assignment, args.session, args.submission
    )
    if getattr(args, "require_current_submission", False) and (
        submission["submission_id"] != derive(session)["submission_id"]
    ):
        raise ValueError("the current submission changed; resume the exact retained assessment")
    if not args.rationale.strip() or args.material_errors < 0:
        raise ValueError("assessment needs a rationale and nonnegative material-error count")
    if args.accepted and args.material_errors:
        raise ValueError("acceptance cannot contain material errors")
    if args.independent and args.assessor in operational_actor_ids(session):
        raise ValueError("an operational participant cannot declare independent assessment")
    if args.assessment_seconds is not None and any(
        interval["actor_id"] == args.assessor and interval["activity"] == "measurement"
        for interval in derive(session)["active"]
    ):
        raise ValueError(
            "assessment work has an active measurement interval; pause it before declaring a separate duration"
        )
    if not args.assessor.strip():
        raise ValueError("assessment requires a named assessor")
    case = case_by_id(load_study(Path(assignment["study_dir"])), assignment["case_id"])
    expected = {c["criterion_id"] for c in criteria_for(case)}
    criteria = read_json(args.criteria) if args.criteria is not None else []
    if not isinstance(criteria, list) or not all(isinstance(c, dict) for c in criteria):
        raise ValueError("assessment criteria must be a list of actual criterion findings")
    if (
        session.evidence_kind == "observed"
        and {c.get("criterion_id") for c in criteria} != expected
    ):
        raise ValueError(
            "assess every task criterion from the assessor packet; no verdict is inferred"
        )
    record_id = getattr(args, "record_id", None) or uuid4().hex
    attempt_id = getattr(args, "assessment_attempt_id", None)
    result = {
        "schema_version": "scopebench.handoff.assessment.v3"
        if attempt_id
        else "scopebench.handoff.assessment.v2",
        "record_id": record_id,
        "assessment_id": record_id,
        "assignment_id": assignment["assignment_id"],
        "session_id": session.session_id,
        "submission_id": submission["submission_id"],
        "case_id": assignment["case_id"],
        "case_hash": assignment["case_hash"],
        "study_hash": assignment["study_hash"],
        "artifact_hash": file_hash(artifact),
        "accepted": args.accepted,
        "verified_success": args.accepted,
        "material_errors": args.material_errors,
        "rationale": args.rationale,
        "assessor_id": args.assessor,
        "independence_declared": args.independent,
        "evidence_kind": "human_assessment",
        "session_evidence_kind": session.evidence_kind,
        "identity_and_independence_authenticated": False,
        "criteria": criteria,
        "assessment_seconds": args.assessment_seconds,
        "measurement_kind": "study_only",
        "assessed_at": now(),
        "supersedes": args.supersedes,
        "supersession_reason": args.supersession_reason,
        "adjudicates": args.adjudicates,
    }
    if attempt_id is not None:
        result["assessment_attempt_id"] = attempt_id
    existing, attempts = _assessment_evidence(args)
    validated = [parse_outcome(value) for value in existing] + [parse_outcome(result)]
    validate_outcome_references(validated)
    relevant = [
        value for value in existing if value["assignment_id"] == assignment["assignment_id"]
    ]
    analyze(
        [assignment],
        [session.model_dump()],
        relevant + [result],
        assessment_attempts=[
            value for value in attempts if value["assignment_id"] == assignment["assignment_id"]
        ],
    )
    _new_json(args.out, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure human handoff work through verified outcomes."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser(
        "practice", help="Review a retry policy and see your personal receipt."
    )
    command.add_argument("--out", type=Path, default=Path(".scopebench-runs/practice"))
    command.add_argument("--resume", type=Path, help="Continue the saved personal exercise.")
    interface = command.add_mutually_exclusive_group()
    interface.add_argument(
        "--browser", action="store_true", help="Open the guided local browser workspace."
    )
    interface.add_argument("--terminal", action="store_true", help="Use terminal prompts.")
    command.add_argument(
        "--no-open", action="store_true", help="Print the browser workspace address."
    )
    command.add_argument("--new", action="store_true", help="Start a fresh browser exercise.")
    command = sub.add_parser("workspace", help="Open the local workspace and saved reviews.")
    command.add_argument("--out", type=Path, default=Path(".scopebench-runs"))
    command.add_argument("--no-open", action="store_true")
    command = sub.add_parser(
        "quickstart", help="Create, replay and open a clearly labeled synthetic demo."
    )
    command.add_argument(
        "--out",
        type=Path,
        default=Path(".scopebench-runs/demo"),
        help="Parent directory for a fresh demo; existing runs are kept.",
    )
    command.add_argument(
        "--no-open", action="store_true", help="Save the preview without opening a browser."
    )
    command = sub.add_parser(
        "demo", help="Create an offline fixture-only report; no observed human data."
    )
    command.add_argument("--out", type=Path, default=Path("handoff-demo"))
    command.add_argument("--study", type=Path)
    command = sub.add_parser("record", help="Plan or resume a local software review.")
    command.add_argument(
        "--out",
        type=Path,
        default=Path(".scopebench-runs/record"),
        help="Parent directory for a fresh recording.",
    )
    command.add_argument(
        "--no-open",
        action="store_true",
        help="Print the local recorder address without opening the browser.",
    )
    command.add_argument("--resume", type=Path, help="Continue an existing recording directory.")
    command.add_argument("--study", type=Path, help="Use a separately versioned task pack.")
    command.add_argument("--case", help="Task identifier from that pack.")
    command.add_argument("--condition", help="Handoff condition identifier.")
    command.add_argument("--plan", type=Path, help="Actual participants and required work stages.")
    command.add_argument(
        "--confirmed-plan",
        action="store_true",
        help="Start the bound plan after the assigned reviewer has explicitly chosen local recording.",
    )
    for name, description in (
        ("finish", "Inspect a recording and continue checks or assessment."),
        ("guided-assess", "Record an actual assessor's criterion findings."),
    ):
        command = sub.add_parser(name, help=description)
        command.add_argument("directory", type=Path)
        interface = command.add_mutually_exclusive_group()
        interface.add_argument(
            "--browser", action="store_true", help="Continue in the local browser."
        )
        interface.add_argument("--terminal", action="store_true", help="Use terminal prompts.")
        command.add_argument("--no-open", action="store_true")
    command = sub.add_parser("plan", help="Prepare a private pilot plan in the local browser.")
    command.add_argument("--out", type=Path, default=Path(".scopebench-runs/pilot-plans"))
    command.add_argument("--resume", type=Path)
    command.add_argument("--no-open", action="store_true")
    command = sub.add_parser("reference", help="Record the observer reference for an exact report.")
    command.add_argument("report", type=Path)
    command.add_argument("--out", type=Path, default=Path(".scopebench-runs/pilot-references"))
    command.add_argument("--resume", type=Path)
    command.add_argument("--no-open", action="store_true")
    command = sub.add_parser("summary", help="Open a readable summary of saved report evidence.")
    command.add_argument("report", type=Path)
    command.add_argument(
        "--run", type=Path, help="Link captured submissions from the matching sealed run."
    )
    command.add_argument(
        "--out", type=Path, help="Create a new HTML file outside the evidence bundle."
    )
    command.add_argument("--no-open", action="store_true")
    command = sub.add_parser(
        "pilot-diagnose", help="Compare a pilot report with its supplied timing reference."
    )
    command.add_argument("report", type=Path)
    command.add_argument("--reference", required=True, type=Path)
    command.add_argument("--out", required=True, type=Path)
    command = sub.add_parser(
        "prepare", help="Prepare one development task without exposing grader answers."
    )
    command.add_argument("--study", type=Path, default=None)
    command.add_argument("--case", required=True)
    command.add_argument("--condition", required=True)
    command.add_argument("--participant", required=True)
    command.add_argument(
        "--work-plan",
        type=Path,
        help="Fixed participants, work scope and stage requirements; defaults stay undeclared.",
    )
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "review", help="Open a loopback-only recorder for a prepared assignment."
    )
    command.add_argument("--assignment", type=Path, required=True)
    command.add_argument("--session", type=Path)
    command.add_argument("--respondent")
    command.add_argument("--port", type=int, default=8765)
    command = sub.add_parser(
        "verify", help="Run task checks only after explicit code-execution opt-in."
    )
    command.add_argument("--assignment", type=Path, required=True)
    command.add_argument("--session", type=Path, required=True)
    command.add_argument(
        "--submission",
        help="A retained submission ID; defaults to the current submitted candidate.",
    )
    command.add_argument("--allow-code-execution", action="store_true")
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "assess", help="Record actual human acceptance assessment without executing code."
    )
    command.add_argument("--assignment", type=Path, required=True)
    command.add_argument("--session", type=Path, required=True)
    command.add_argument("--submission")
    command.add_argument("--assessor", required=True)
    command.add_argument(
        "--independent", action="store_true", help="Declare independence; not authenticated."
    )
    verdict = command.add_mutually_exclusive_group(required=True)
    verdict.add_argument("--accepted", action="store_true")
    verdict.add_argument("--rejected", action="store_true")
    command.add_argument("--material-errors", type=int, default=0)
    command.add_argument("--rationale", required=True)
    command.add_argument(
        "--criteria",
        type=Path,
        help="Actual criterion findings from the assessor packet; required for observed work.",
    )
    command.add_argument(
        "--assessment-seconds",
        type=float,
        help="Actual blind study-only assessment time; absent remains unknown.",
    )
    command.add_argument("--supersedes")
    command.add_argument("--supersession-reason")
    command.add_argument("--adjudicates", action="append", default=[])
    command.add_argument(
        "--prior-outcomes",
        type=Path,
        help="Existing outcome file/directory or sealed run for correction/adjudication; defaults to output siblings or their sealed run.",
    )
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "report", help="Freeze all assigned attempts, sessions and checks into one report."
    )
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--assignments", type=Path)
    source.add_argument(
        "--run", type=Path, help="Use the complete sealed roster and run/checks evidence."
    )
    command.add_argument("--sessions", type=Path)
    command.add_argument("--verifications", type=Path)
    command.add_argument("--assessment-attempts", type=Path)
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "run-init", help="Seal all intended prepared assignments before recorded collection."
    )
    command.add_argument("--assignment", type=Path, action="append", required=True)
    command.add_argument("--plan", type=Path)
    command.add_argument("--out", type=Path, required=True)
    for name in ("status", "continue"):
        command = sub.add_parser(
            name, help="Show every sealed assignment and its safe next action; execute nothing."
        )
        command.add_argument("run", type=Path)
    command = sub.add_parser(
        "assessor-packet",
        help="Create a blinded packet and empty criterion template for an actual assessor.",
    )
    command.add_argument("--assignment", type=Path, required=True)
    command.add_argument("--session", type=Path, required=True)
    command.add_argument("--submission")
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "export", help="Export permitted outcome artifacts and task evidence; publish nothing."
    )
    command.add_argument("--report", type=Path, required=True)
    command.add_argument("--work-root", type=Path)
    command.add_argument(
        "--summary-only",
        action="store_true",
        help="Export explicitly permitted condition aggregates without private records.",
    )
    command.add_argument("--permission", type=Path)
    command.add_argument("--out", type=Path, required=True)
    for name in ("coverage", "reopen"):
        command = sub.add_parser(
            name, help="Record an explicit bound operational declaration or continuation."
        )
        command.add_argument("--assignment", type=Path, required=True)
        command.add_argument("--session", type=Path, required=True)
        command.add_argument("--actor", required=True)
        command.add_argument("--reason", required=True)
        if name == "coverage":
            command.add_argument("--activity", required=True)
            command.add_argument(
                "--coverage", choices=["recorded", "not_applicable", "unknown"], required=True
            )
    command = sub.add_parser(
        "replay", help="Verify frozen file hashes and regenerate report offline."
    )
    command.add_argument("run", type=Path)
    command = sub.add_parser("validate-study", help="Validate frozen development study resources.")
    command.add_argument("--study", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "workspace":
            from .workspace import workspace

            return workspace(args.out, open_browser=not args.no_open)
        if args.command == "practice":
            from .practice import practice

            if args.browser:
                from .practice_browser import browser_practice

                if args.new and args.resume is not None:
                    raise ValueError("choose a fresh exercise or an existing resume path")
                return browser_practice(
                    args.out, resume=args.resume, open_browser=not args.no_open, start_new=args.new
                )
            if args.no_open or args.new:
                raise ValueError(
                    "--no-open and --new apply to the browser workspace; add --browser"
                )
            return practice(args.out, resume=args.resume)
        if args.command == "plan":
            from .planning import plan

            return plan(args.out, resume=args.resume, open_browser=not args.no_open)
        if args.command == "reference":
            from .reference import reference

            return reference(
                args.report, args.out, resume=args.resume, open_browser=not args.no_open
            )
        if args.command in {"finish", "guided-assess"}:
            if args.browser:
                from .assessment_browser import browser_follow_up

                return browser_follow_up(
                    args.directory,
                    action="assess" if args.command == "guided-assess" else "choose",
                    open_browser=not args.no_open,
                )
            if args.no_open:
                raise ValueError("--no-open requires --browser")
            from .assessment_flow import follow_up

            return follow_up(
                args.directory, action="assess" if args.command == "guided-assess" else "choose"
            )
        if args.command == "summary":
            from .quickstart import open_local
            from .summary import write_summary

            target = write_summary(args.report, args.out, run_dir=args.run)
            print(f"Summary saved to {target}")
            if not args.no_open and not open_local(target):
                print("Open the saved HTML file in your browser.")
            return 0
        if args.command == "pilot-diagnose":
            from .pilot import diagnose_pilot

            target = diagnose_pilot(args.report, args.reference, args.out)
            print(f"Pilot diagnostics saved to {target}")
            return 0
        if args.command == "quickstart":
            from .quickstart import quickstart

            quickstart(args.out, open_browser=not args.no_open)
        elif args.command == "demo":
            demo(args.out, args.study)
            print(
                f"Fixture-only demonstration saved to {args.out}; no human measurements or model runs."
            )
        elif args.command == "record":
            if all(
                value is None
                for value in (args.resume, args.study, args.case, args.condition, args.plan)
            ):
                if args.confirmed_plan:
                    raise ValueError("A reviewed plan is required for a confirmed-plan launch.")
                from .planning import plan

                print("Prepare and review the task, format and people before recording.")
                return plan(args.out.parent / "pilot-plans", open_browser=not args.no_open)
            from .record import record

            return record(
                args.out,
                open_browser=not args.no_open,
                resume=args.resume,
                study=args.study,
                case_id=args.case,
                condition_id=args.condition,
                plan=args.plan,
                confirmed_plan=args.confirmed_plan,
            )
        elif args.command == "prepare":
            work_plan = read_json(args.work_plan) if args.work_plan is not None else {}
            if not isinstance(work_plan, dict) or set(work_plan) - {
                "participants",
                "work_scope_declared",
                "work_requirements",
            }:
                raise ValueError(
                    "work plan must contain only participants, work_scope_declared and work_requirements"
                )
            prepare_assignment(
                args.study, args.case, args.condition, args.participant, args.out, **work_plan
            )
            print(args.out / "assignment.json")
        elif args.command == "review":
            from .record import serve_review

            if not 1024 <= args.port <= 65535:
                raise ValueError("choose an unprivileged port between 1024 and 65535")
            serve_review(args.assignment, args.session, args.respondent, port=args.port)
        elif args.command == "verify":
            result = _verify(args)
            print(
                f"Automated task checks status={result['verification_status']} quality_determined={result['quality_determined']} accepted={result['accepted']}; saved {args.out}. Human assessment remains separate."
            )
            if result["verification_status"] == "error":
                print(f"Unknown task quality: {result['error_kind']}: {result['error']}")
                return 3
        elif args.command == "assess":
            _assess(args)
            print(
                "Human assessment recorded as supplied; identity and independence are not authenticated."
            )
        elif args.command == "report":
            receipt = None
            assessment_attempts = []
            if args.run is not None:
                if (
                    args.sessions is not None
                    or args.verifications is not None
                    or args.assessment_attempts is not None
                ):
                    raise ValueError(
                        "--run uses its sealed locations and checks; do not combine manual evidence paths"
                    )
                assignments, sessions, checks = run_records(args.run)
                from .workflow import run_assessment_attempts

                assessment_attempts = run_assessment_attempts(args.run)
                run = load_run(args.run)
                receipt = collection_receipt(run, args.run / "run.json")
            else:
                if args.sessions is None:
                    raise ValueError("supply --sessions with --assignments, or use --run")
                assignments, sessions, checks = (
                    _records(args.assignments, "assignments"),
                    _records(args.sessions, "sessions"),
                    _records(args.verifications, "verifications"),
                )
                assessment_attempts = _records(args.assessment_attempts, "assessment_attempts")
            write_report(
                assignments,
                sessions,
                checks,
                args.out,
                collection_receipt=receipt,
                assessment_attempts=assessment_attempts,
            )
            print(args.out / "report.md")
        elif args.command == "run-init":
            initialize_run(args.assignment, args.out, args.plan)
            print(
                f"Local roster sealed at {args.out / 'run.json'}; this is not independent preregistration. Save checks in {args.out / 'checks'}."
            )
        elif args.command in {"status", "continue"}:
            print(_encoded(run_status(args.run)), end="")
        elif args.command == "assessor-packet":
            assignment, session, artifact, submission = _submitted_context(
                args.assignment, args.session, args.submission
            )
            assessor_packet(
                assignment, session, artifact, args.out, submission_id=submission["submission_id"]
            )
            print(
                f"Assessor packet saved to {args.out}; fill criteria.template.json only after actual assessment. No verdict supplied."
            )
        elif args.command == "export":
            replay_report(args.report)
            print(
                _encoded(
                    export_evidence(
                        args.report,
                        args.work_root,
                        args.permission,
                        args.out,
                        summary_only=args.summary_only,
                    )
                ),
                end="",
            )
        elif args.command in {"coverage", "reopen"}:
            from .web import validated_assignment

            assignment, _ = validated_assignment(args.assignment)
            recorder = Recorder(args.session, assignment=assignment)
            if args.command == "coverage":
                recorder.declare_coverage(args.actor, args.activity, args.coverage, args.reason)
            else:
                recorder.reopen(args.actor, args.reason)
            print(f"Recorded {args.command}; declarations do not authenticate timing or identity.")
        elif args.command == "replay":
            replay_report(args.run)
            print(
                "Frozen inputs and report reproduce exactly; this is not a second human performance."
            )
        else:
            load_study(args.study)
            print("Frozen development study resources verified.")
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"handoff: {exc}\n")
