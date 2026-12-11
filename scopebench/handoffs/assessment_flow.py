"""Guided checks and actual assessor findings for a saved local recording."""

from __future__ import annotations

import shlex
import sys
import time
from argparse import Namespace
from pathlib import Path
from uuid import uuid4

from .recorder import Recorder, _locked
from .records import derive, operational_actor_ids, parse_session
from .storage import atomic_new_json
from .study import IDENTIFIER, read_json
from .web import checkpoint_artifact
from .workflow import assessor_packet, run_records


def _context(directory: Path):
    from .cli import _submitted_context

    assignments, sessions, checks = run_records(directory / "run")
    if len(assignments) != 1:
        raise ValueError("choose a single recorded assignment for this guided flow")
    assignment_path = directory / "work/assignment.json"
    if read_json(assignment_path) != assignments[0]:
        raise ValueError("the workspace differs from the sealed assignment")
    if not sessions:
        raise ValueError("record and submit a candidate before opening checks or assessment")
    context = _submitted_context(assignment_path, directory / "work/session.json")
    if derive(context[1])["active"]:
        raise ValueError("pause the recorded people before opening checks or assessment")
    return (*context, checks)


def _current(directory: Path, submission_id: str) -> None:
    if _context(directory)[3]["submission_id"] != submission_id:
        raise ValueError("the submitted candidate changed; reopen this flow for the current result")


def _required(prompt: str) -> str:
    value = input(prompt).strip()
    if not value:
        raise ValueError("a finding and its reason must be supplied before saving")
    return value


def _yes(prompt: str) -> bool:
    value = input(prompt).strip().lower()
    if value not in {"y", "yes", "n", "no", ""}:
        raise ValueError("answer yes or no explicitly")
    return value in {"y", "yes"}


def _publish(directory: Path) -> None:
    from .record import publish_report

    publish_report(directory)


def _verify(directory: Path) -> int:
    from .cli import _verify as verify

    assignment, session, artifact, submission, _ = _context(directory)
    print("The local checks execute the captured Python function in a bounded worker.")
    if not _yes("Run these checks on code you trust here? [y/N] "):
        return 0
    actor = _required("Your planned operator ID for this verification: ")
    allowed = {
        p.actor_id
        for p in session.participants
        if p.role not in {"assessor", "observer", "measurement_operator"}
    }
    if actor not in allowed:
        raise ValueError("the operator must belong to the recorded operational roster")
    _current(directory, submission["submission_id"])
    recorder = Recorder(directory / "work/session.json", assignment)
    recorder.reopen(
        actor,
        "Ordinary verification of the captured candidate",
        expected_revision=len(session.events),
    )
    recorder.start(actor, "verification")
    output = directory / "run/checks" / f"automatic-{uuid4().hex}.json"
    args = Namespace(
        assignment=directory / "work/assignment.json",
        session=directory / "work/session.json",
        submission=submission["submission_id"],
        allow_code_execution=True,
        out=output,
    )
    try:
        result = verify(args)
        print(
            f"Checks passed {sum(c['passed'] for c in result['checks'])} of {len(result['checks'])}."
        )
        if result["error"]:
            print(f"Task quality remains unknown. {result['error']}")
        input("Press Enter when you have reviewed the check result. ")
    finally:
        state = recorder.snapshot()
        if any(active["actor_id"] == actor for active in state["active"]):
            recorder.pause(actor)
    ready = _yes("Submit this checked candidate for independent assessment? [y/N] ")
    if ready:
        fingerprint = checkpoint_artifact(directory / "work/assignment.json", assignment)
        if fingerprint != submission["artifact_hash"]:
            raise ValueError(
                "the workspace changed during checking; resume review before submitting"
            )
        recorder.submit("resolved", fingerprint, reason="Operator completed ordinary verification")
        # A new operational submission has a new identifier. Check its captured
        # bytes through the existing owner instead of relabeling the earlier outcome.
        args.submission = recorder.snapshot()["submission_id"]
        args.out = directory / "run/checks" / f"automatic-{uuid4().hex}.json"
        result = verify(args)
    else:
        print("The assignment is open for further review or repair. Earlier checks are retained.")
    _publish(directory)
    return 3 if result["error"] else 0


def _assessment(directory: Path) -> int:
    from .cli import _assess

    assignment, session, artifact, submission, checks = _context(directory)
    print("This records an extra study-only acceptance audit of the captured submission.")
    if not _yes("Begin an assessment you will perform yourself? [y/N] "):
        return 0
    actor = _required("Your assessor ID: ")
    if not IDENTIFIER.fullmatch(actor):
        raise ValueError("choose an assessor ID using letters, digits, dots, dashes or underscores")
    independent = _yes(
        "Are you independent of the people who prepared, reviewed or repaired it? [y/N] "
    )
    if independent and actor in operational_actor_ids(session):
        raise ValueError("an operational participant cannot declare independent assessment")

    previous = [
        c
        for c in checks
        if c.get("evidence_kind") == "human_assessment"
        and c.get("submission_id") == submission["submission_id"]
        and c.get("assessor_id") == actor
    ]
    supersedes = None
    supersession_reason = None
    if previous:
        print("Your earlier judgments for this captured submission are retained.")
        for row in previous:
            print(f"{row['record_id']} accepted={row['accepted']}")
        supersedes = (
            input("Earlier record ID to correct, or Enter to add a separate judgment: ").strip()
            or None
        )
        if supersedes is not None:
            if supersedes not in {row["record_id"] for row in previous}:
                raise ValueError("choose one of your earlier judgments for this exact submission")
            supersession_reason = _required("Why is that earlier judgment being corrected? ")

    packet_dir = directory / "assessments" / uuid4().hex
    packet = assessor_packet(
        assignment, session, artifact, packet_dir, submission_id=submission["submission_id"]
    )
    started = time.monotonic()
    print(f"\n{packet['title']}\n{packet['task']}\n")
    print((packet_dir / "submitted_solution.py").read_text(encoding="utf-8"))
    print(f"Captured code and criteria are saved at {packet_dir}")
    criteria = []
    for criterion in packet["criteria"]:
        print(f"\n{criterion['requirement']}")
        answer = _required("Criterion satisfied? [yes/no/unknown] ").lower()
        if answer not in {"yes", "no", "unknown"}:
            raise ValueError("each criterion needs a yes, no or unknown finding")
        criteria.append(
            {
                "criterion_id": criterion["criterion_id"],
                "satisfied": {"yes": True, "no": False, "unknown": None}[answer],
                "rationale": _required("Your finding and supporting reason: "),
            }
        )
        atomic_new_json(packet_dir / f"finding-{len(criteria)}.json", criteria[-1])
    if any(row["satisfied"] is None for row in criteria):
        print(
            "The assessment remains unfinished. Record the missing findings before saving a judgment."
        )
        atomic_new_json(packet_dir / "incomplete-findings.json", criteria)
        return 0
    accepted = _yes("Do you accept this submitted result for its stated task? [y/N] ")
    material = _required("Number of material errors you found (including zero): ")
    if not material.isascii() or not material.isdecimal() or len(material) > 8:
        raise ValueError("material errors must be a nonnegative integer")
    rationale = _required("Overall judgment and rationale: ")
    seconds = time.monotonic() - started
    # A separately timed measurement interval already accounts for this assessor.
    timed = any(
        i["actor_id"] == actor and i["activity"] == "measurement"
        for i in derive(session)["intervals"]
    )
    findings = packet_dir / "findings.json"
    atomic_new_json(findings, criteria)
    args = Namespace(
        assignment=directory / "work/assignment.json",
        session=directory / "work/session.json",
        submission=submission["submission_id"],
        assessor=actor,
        independent=independent,
        criteria=findings,
        accepted=accepted,
        material_errors=int(material),
        rationale=rationale,
        assessment_seconds=None if timed else seconds,
        supersedes=supersedes,
        supersession_reason=supersession_reason,
        adjudicates=[],
        out=directory / "run/checks" / f"human-{uuid4().hex}.json",
    )
    # The session lock covers the final stale-candidate check and outcome write.
    with _locked(directory / "work/session.json"):
        _current(directory, submission["submission_id"])
        _assess(args)
    print(f"Assessment saved at {args.out}")
    _publish(directory)
    return 0


def follow_up(directory: Path, *, action: str = "choose") -> int:
    """Follow the actual saved state without inferring a verdict or identity."""
    directory = directory.expanduser().resolve()
    if action == "choose":
        _, sessions, _ = run_records(directory / "run")
        state = derive(parse_session(sessions[0])) if sessions else None
        if state is None or state["status"] == "in_progress" or state["active"]:
            print("The recorded assignment still needs review or explicit timer recovery.")
            resume = shlex.join(
                [
                    sys.executable,
                    "-m",
                    "scopebench.cli",
                    "handoff",
                    "record",
                    "--resume",
                    str(directory),
                ]
            )
            print(f"Resume the same recording with {resume}")
            return 0
    _context(directory)
    print(f"Saved recording {directory}")
    if action == "choose":
        action = (
            input("[V] Run ordinary verification  [A] Record an assessor audit  [Enter] Leave: ")
            .strip()
            .lower()
        )
        action = {"v": "verify", "a": "assess", "": "leave"}.get(action, action)
    try:
        if action == "verify":
            return _verify(directory)
        if action == "assess":
            return _assessment(directory)
        if action == "leave":
            return 0
        raise ValueError("choose verification, assessment or leave")
    except (KeyboardInterrupt, EOFError):
        print("\nFollow-up stopped. Existing recording and completed results are retained.")
        return 130
