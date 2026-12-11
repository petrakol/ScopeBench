"""A local rehearsal of one handoff, with a personal receipt."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from .recorder import Recorder
from .storage import atomic_bundle, atomic_new_json, validate_run_parent
from .study import case_by_id, load_study, prepare_assignment, read_json, respondent_view
from .verification import verify_artifact
from .web import checkpoint_artifact, submitted_artifact

REVIEWER = "local-reviewer"
CASE = "retry_cap"


def _review(recorder: Recorder, work: Path, assignment: dict, packet: dict, receipt: dict) -> None:
    path = work / assignment["artifact_path"]
    source = packet["source"]
    recorder.start(REVIEWER, "review")
    print(
        "\nA retry is another try after a request fails. The waits double: 1, 2, 4, 8, 16, 32 seconds…"
    )
    print(f"\n{packet['title']}\n\n{packet['task']}\n\nHandoff: {packet['handoff']}\n\n{source}")
    while True:
        action = (
            input(
                "\n[P] Look up policy  [C] Change the cap  [S] Submit  [U] Leave unresolved  "
                "[B] Take a break\nChoose: "
            )
            .strip()
            .lower()
        )
        if action in {"p", "policy"}:
            facts = respondent_view(load_study(Path(assignment["study_dir"])), CASE)["facts"]
            receipt["policy_lookup"] = facts[0]
            print(f"Saved policy for this exercise: {facts[0]}")
        elif action in {"c", "change"}:
            recorder.append_batch(
                [
                    {"event_type": "pause", "actor_id": REVIEWER},
                    {"event_type": "start", "actor_id": REVIEWER, "activity": "repair"},
                ]
            )
            cap = input("Maximum delay in whole seconds (Enter to keep current code): ").strip()
            if cap:
                if cap.isascii() and cap.isdecimal() and len(cap) <= 9 and int(cap) > 0:
                    expression = "2 ** (attempt - 1)"
                    original_line = f"    return {expression}\n"
                    if not source.endswith(original_line):
                        raise ValueError("the practice edit no longer matches the frozen candidate")
                    updated = source.removesuffix(original_line) + (
                        f"    return min({expression}, {int(cap)})\n"
                    )
                    path.write_text(updated, encoding="utf-8")
                    receipt["selected_cap_seconds"] = int(cap)
                    print(f"Updated candidate:\n\n{updated}")
                else:
                    print("Enter a positive whole number of up to nine digits to change the cap.")
            recorder.append_batch(
                [
                    {"event_type": "pause", "actor_id": REVIEWER},
                    {"event_type": "start", "actor_id": REVIEWER, "activity": "review"},
                ]
            )
        elif action in {"b", "break"}:
            recorder.pause(REVIEWER)
            input("Timer paused. Press Enter to resume reviewing.")
            recorder.start(REVIEWER, "review")
        elif action in {"s", "submit", "u", "unresolved"}:
            unresolved = action in {"u", "unresolved"}
            reason = input("What remains unresolved? ").strip() if unresolved else None
            if unresolved and not reason:
                print("Give a reason so your receipt captures the blocker.")
                continue
            fingerprint = checkpoint_artifact(work / "assignment.json", assignment)
            recorder.append_batch(
                [
                    {"event_type": "pause", "actor_id": REVIEWER},
                    {
                        "event_type": "submit",
                        "status": "unresolved" if unresolved else "resolved",
                        "artifact_hash": fingerprint,
                        "text": reason,
                    },
                ]
            )
            return
        else:
            print("Choose P, C, S, U or B.")


def practice(out: Path) -> int:
    if not sys.stdin.isatty():
        print(
            "Practice needs an interactive terminal. For a saved example, run "
            "scopebench handoff quickstart --no-open.",
            file=sys.stderr,
        )
        return 2
    print(
        "Practice a software handoff\n\n"
        "Review a retry policy, decide whether to change the code, then check your decision. "
        "Starting the exercise times your work and saves a personal receipt locally. "
        "Press B during review to pause."
    )
    try:
        while answer := input("Press Enter to begin, or Q to leave: ").strip().lower():
            if answer in {"q", "quit"}:
                return 0
            print("Press Enter to start the timer.")
    except (EOFError, KeyboardInterrupt):
        return 0

    parent = validate_run_parent(out.expanduser())
    run = parent / f"review-{uuid4().hex}"
    # A rehearsal uses actual recorder intervals. Only a practice receipt and code leave
    # this temporary directory, so the rehearsal cannot be imported as a study assignment.
    with tempfile.TemporaryDirectory(prefix="scopebench-practice-") as directory:
        work = Path(directory) / "task"
        assignment = prepare_assignment(None, CASE, "ordinary", REVIEWER, work)
        packet = read_json(work / "participant.json")
        recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
        receipt: dict[str, Any] = {
            "schema_version": "scopebench.practice.v1",
            "case_id": CASE,
            "study_hash": assignment["study_hash"],
            "source_hash": assignment["source_hash"],
            "handoff": packet["handoff"],
            "policy_lookup": None,
            "team_effort_seconds": None,
            "selected_cap_seconds": None,
            "human_assessment": "unassessed",
        }
        check = None
        interrupted = False
        try:
            _review(recorder, work, assignment, packet, receipt)
            state = recorder.snapshot()
            if state["status"] == "resolved" and input(
                "Run the local Python checks on this submitted code? [y/N] "
            ).strip().lower() in {"y", "yes"}:
                check = verify_artifact(
                    Path(assignment["study_dir"]),
                    CASE,
                    submitted_artifact(
                        work / "assignment.json", assignment, state["submitted_artifact_hash"]
                    ),
                    allow_execution=True,
                    assignment_id=assignment["assignment_id"],
                    session_id=state["session_id"],
                    submission_id=state["submission_id"],
                    session_evidence_kind=state["evidence_kind"],
                )
        except (KeyboardInterrupt, EOFError):
            interrupted = True
            if recorder.snapshot()["active"]:
                recorder.pause(REVIEWER)
            print("\nPractice stopped. Saving the available record.")
        state = recorder.snapshot()
        # The captured submission survives an interruption after the submit operation.
        candidate = None
        if state["submitted_artifact_hash"]:
            candidate = submitted_artifact(
                work / "assignment.json", assignment, state["submitted_artifact_hash"]
            )
        intervals = state["intervals"]
        seconds = sum(interval["duration_seconds"] for interval in intervals)
        decision = {
            "resolved": "Submitted for checking",
            "unresolved": "Left unresolved",
            "in_progress": "Stopped before submission",
        }[state["status"]]
        check_summary = "Skipped"
        example = None
        if check is not None:
            if check["error"]:
                check_summary = f"Unknown ({check['error']})"
            else:
                passed = sum(c["passed"] for c in check["checks"])
                check_summary = f"{passed} of {len(check['checks'])} passed"
                failed = next((row for row in check["checks"] if not row["passed"]), None)
                if failed:
                    # Reveal the public practice example only after submitting and running checks.
                    study = load_study(Path(assignment["study_dir"]))
                    case = case_by_id(study, CASE)
                    grader = read_json(study["study_dir"] / case["grader_path"])
                    spec = next(c for c in grader["checks"] if c["check_id"] == failed["check_id"])
                    expected = (
                        f"raise {spec['raises']}"
                        if "raises" in spec
                        else f"return {spec['expected']} seconds"
                    )
                    example = f"At attempt {spec['args'][0]}, the code should {expected}."

        receipt.update(
            decision=decision,
            unresolved_reason=state["terminal_reason"],
            submitted_artifact_hash=state["submitted_artifact_hash"],
            intervals=intervals,
            reviewer_seconds=seconds,
            fixed_checks=check_summary,
            check_details=check["checks"] if check else None,
            first_failed_example=example,
        )

        def publish(stage: Path) -> None:
            (stage / "original.py").write_text(packet["source"], encoding="utf-8")
            if candidate is not None:
                (stage / "submitted.py").write_bytes(candidate.read_bytes())
            atomic_new_json(stage / "receipt.json", receipt)

        atomic_bundle(run, publish)
        print(f"\nPolicy lookup: {receipt['policy_lookup'] or 'Skipped'}")
        if candidate is not None:
            cap = receipt["selected_cap_seconds"]
            print(f"Selected limit: {str(cap) + ' seconds' if cap is not None else 'uncapped'}")
        if example:
            print(f"First failed check: {example}")
        if state["terminal_reason"]:
            print(f"Blocker: {state['terminal_reason']}")
        print(
            f"{decision}. Your recorded review and repair time: {seconds:.1f} s.\n"
            f"Fixed checks: {check_summary}. Independent acceptance: unassessed.\n"
            f"Total team effort: unknown. Your receipt and code: {run}"
        )
        return 130 if interrupted else 0
