"""Local collection and offline reproduction for the measured-work study."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
import tempfile
from pathlib import Path
from typing import Any

from .analysis import analyze, render_markdown
from .recorder import Recorder
from .records import Session, derive, parse_session
from .study import file_hash, load_study, prepare_assignment, read_json
from .verification import verify_artifact


def _encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _new_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(_encoded(value))


ANALYSIS_MODULES = {"analysis.py", "records.py"}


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
        values = [read_json(p) for p in sorted(path.glob("*.json")) if p.is_file()]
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
    return values


def write_report(
    assignments: list[dict], sessions: list[dict], verifications: list[dict], out: Path
) -> dict:
    """Freeze input snapshots and deterministic outputs in a fresh directory."""
    report = analyze(assignments, sessions, verifications)
    markdown = render_markdown(report)
    out.mkdir(parents=True, exist_ok=False)
    _new_json(out / "inputs" / "assignments.json", assignments)
    _new_json(out / "inputs" / "sessions.json", sessions)
    _new_json(out / "inputs" / "verifications.json", verifications)
    _new_json(out / "report.json", report)
    (out / "report.md").write_text(markdown, encoding="utf-8")
    files = {str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()}
    code = _code_hashes()
    _new_json(
        out / "manifest.json",
        {
            "schema_version": "scopebench.handoff.report_manifest.v2",
            "files": files,
            "analysis_code": {name: code[name] for name in sorted(ANALYSIS_MODULES)},
            "collection_code": {
                name: digest for name, digest in code.items() if name not in ANALYSIS_MODULES
            },
            "runtime": {"python": platform.python_version(), "scopebench": version("scopebench")},
            "evidence_notice": "Fixture replay is not a human measurement; observed identity is not authenticated.",
        },
    )
    return report


def replay_report(run: Path) -> dict:
    """Check every frozen file, then reconstruct both result formats offline."""
    run = run.resolve()
    manifest = read_json(run / "manifest.json")
    if not isinstance(manifest, dict):
        raise ValueError("report manifest must be a JSON object")
    if manifest.get("schema_version") != "scopebench.handoff.report_manifest.v2":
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
    if set(manifest.get("files", {})) != expected_paths:
        raise ValueError("manifest must bind exactly the report and its three input snapshots")
    actual = {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file()}
    if actual != expected_paths | {"manifest.json"}:
        raise ValueError("report directory contains missing or unexpected files")
    for relative, digest in manifest["files"].items():
        path = run / relative
        if path.is_symlink() or not path.resolve().is_relative_to(run) or file_hash(path) != digest:
            raise ValueError(f"frozen file changed or is unsafe: {relative}")
    if manifest.get("analysis_code") != _code_hashes(analysis_only=True):
        raise ValueError("analysis source differs; replay with the recorded source version")
    report = analyze(
        read_json(run / "inputs/assignments.json"),
        read_json(run / "inputs/sessions.json"),
        read_json(run / "inputs/verifications.json"),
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
            artifact = file_hash(work / "workspace" / "solution.py")
            # Reports retain identifiers and hashes, not temporary filesystem paths.
            assignment.pop("study_dir")
            assignment.pop("artifact_path")
            assignments.append(assignment)
            if status is None:
                continue
            path = work / "fixture-session.json"
            actor = assignment["participant_id"]
            recorder = Recorder.create(
                path, assignment, [{"actor_id": actor, "role": "reviewer"}], evidence_kind="fixture"
            )
            base = float(1_800_000_000 + index * 1000)
            recorder.start(actor, "preparation", at=base)
            recorder.pause(actor, at=base + 20)
            recorder.start(actor, "review", at=base + 30)
            recorder.pause(actor, at=base + 150)
            recorder.submit(status, artifact_hash=artifact, at=base + 300)
            sessions.append(read_json(path))
            if status == "resolved":
                checks.append(
                    {
                        "assignment_id": assignment["assignment_id"],
                        "session_id": recorder.snapshot()["session_id"],
                        "case_hash": assignment["case_hash"],
                        "artifact_hash": artifact,
                        "accepted": True,
                        "material_errors": 0,
                        "assessor_id": "fixture-assessor",
                        "independence_declared": False,
                        "evidence_kind": "fixture",
                    }
                )
    return write_report(assignments, sessions, checks, out)


def _submitted_context(assignment_path: Path, session_path: Path) -> tuple[dict, Session, Path]:
    from .web import submitted_artifact, validated_assignment

    assignment, _ = validated_assignment(assignment_path)
    value = read_json(session_path)
    if not isinstance(value, dict):
        raise ValueError("session input must be a JSON object")
    session = parse_session(value)
    state = derive(session)
    for key in (
        "assignment_id",
        "case_id",
        "condition_id",
        "case_hash",
        "condition_hash",
        "source_hash",
        "study_hash",
        "evidence_kind",
    ):
        if getattr(session, key) != assignment[key]:
            raise ValueError("session is not bound to the supplied assignment")
    if session.reviewer_id != assignment["participant_id"]:
        raise ValueError("session reviewer is not bound to the supplied assignment")
    if state["status"] == "in_progress":
        raise ValueError("submit the session before verification or assessment")
    artifact = submitted_artifact(
        assignment_path.resolve(), assignment, state["submitted_artifact_hash"] or ""
    )
    return assignment, session, artifact


def _verify(args) -> dict:
    assignment, session, artifact = _submitted_context(args.assignment, args.session)
    result = verify_artifact(
        Path(assignment["study_dir"]),
        assignment["case_id"],
        artifact,
        allow_execution=args.allow_code_execution,
        assignment_id=assignment["assignment_id"],
        session_id=session.session_id,
    )
    if result["case_hash"] != assignment["case_hash"]:
        raise ValueError("study case changed since assignment")
    result["session_evidence_kind"] = session.evidence_kind
    _new_json(args.out, result)
    return result


def _assess(args) -> dict:
    assignment, session, artifact = _submitted_context(args.assignment, args.session)
    if not args.rationale.strip() or args.material_errors < 0:
        raise ValueError("assessment needs a rationale and nonnegative material-error count")
    if args.accepted and args.material_errors:
        raise ValueError("acceptance cannot contain material errors")
    if args.independent and args.assessor in {p.actor_id for p in session.participants}:
        raise ValueError("a participant cannot declare independent assessment")
    result = {
        "schema_version": "scopebench.handoff.assessment.v1",
        "assignment_id": assignment["assignment_id"],
        "session_id": session.session_id,
        "case_hash": assignment["case_hash"],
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
    }
    _new_json(args.out, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure human handoff work through verified outcomes."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser(
        "demo", help="Create an offline fixture-only report; no observed human data."
    )
    command.add_argument("--out", type=Path, default=Path("handoff-demo"))
    command.add_argument("--study", type=Path)
    command = sub.add_parser(
        "prepare", help="Prepare one development task without exposing grader answers."
    )
    command.add_argument("--study", type=Path, default=None)
    command.add_argument("--case", required=True)
    command.add_argument("--condition", required=True)
    command.add_argument("--participant", required=True)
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
    command.add_argument("--allow-code-execution", action="store_true")
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "assess", help="Record actual human acceptance assessment without executing code."
    )
    command.add_argument("--assignment", type=Path, required=True)
    command.add_argument("--session", type=Path, required=True)
    command.add_argument("--assessor", required=True)
    command.add_argument(
        "--independent", action="store_true", help="Declare independence; not authenticated."
    )
    verdict = command.add_mutually_exclusive_group(required=True)
    verdict.add_argument("--accepted", action="store_true")
    verdict.add_argument("--rejected", action="store_true")
    command.add_argument("--material-errors", type=int, default=0)
    command.add_argument("--rationale", required=True)
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "report", help="Freeze all assigned attempts, sessions and checks into one report."
    )
    command.add_argument("--assignments", type=Path, required=True)
    command.add_argument("--sessions", type=Path, required=True)
    command.add_argument("--verifications", type=Path)
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser(
        "replay", help="Verify frozen file hashes and regenerate report offline."
    )
    command.add_argument("run", type=Path)
    command = sub.add_parser("validate-study", help="Validate frozen development study resources.")
    command.add_argument("--study", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            demo(args.out, args.study)
            print(
                f"Fixture-only demonstration saved to {args.out}; no human measurements or model runs."
            )
        elif args.command == "prepare":
            prepare_assignment(args.study, args.case, args.condition, args.participant, args.out)
            print(args.out / "assignment.json")
        elif args.command == "review":
            import uvicorn
            from .web import create_app

            if not 1024 <= args.port <= 65535:
                raise ValueError("choose an unprivileged port between 1024 and 65535")
            app = create_app(args.assignment, args.session, args.respondent)
            print(f"Review task: http://127.0.0.1:{args.port}/ (keep this terminal running)")
            uvicorn.run(app, host="127.0.0.1", port=args.port)
        elif args.command == "verify":
            result = _verify(args)
            print(
                f"Automated task checks accepted={result['accepted']}; human assessment remains separate."
            )
        elif args.command == "assess":
            _assess(args)
            print(
                "Human assessment recorded as supplied; identity and independence are not authenticated."
            )
        elif args.command == "report":
            write_report(
                _records(args.assignments, "assignments"),
                _records(args.sessions, "sessions"),
                _records(args.verifications, "verifications"),
                args.out,
            )
            print(args.out / "report.md")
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
