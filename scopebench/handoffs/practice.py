"""A resumable personal rehearsal with immutable drafts, submissions and receipts."""

from __future__ import annotations

import hashlib
import re
import shlex
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from .recorder import Recorder
from .storage import atomic_bundle, atomic_new_bytes, atomic_new_json, validate_run_parent
from .study import case_by_id, load_study, prepare_assignment, read_json, respondent_view
from .verification import verify_artifact
from .web import checkpoint_artifact, submitted_artifact, validated_assignment

REVIEWER = "local-reviewer"
CASE = "retry_cap"


class SubmissionCaptureError(Exception):
    """The candidate could not be captured before a submission event was written."""


def _resume_command(run: Path) -> str:
    return shlex.join(
        [sys.executable, "-m", "scopebench.cli", "handoff", "practice", "--resume", str(run)]
    )


def _policy_maximum(details: dict) -> int | None:
    match = re.fullmatch(
        r"The selected maximum delay is ([0-9]+) seconds\.", details["policy_lookup"] or ""
    )
    return int(match[1]) if match else None


def _seconds(value: int) -> str:
    return f"{value} second" + ("" if value == 1 else "s")


def _candidate(source: str, maximum: int) -> str:
    expression = "2 ** (attempt - 1)"
    original_line = f"    return {expression}\n"
    if not source.endswith(original_line):
        raise ValueError("the practice edit no longer matches the frozen candidate")
    return source.removesuffix(original_line) + f"    return min({expression}, {maximum})\n"


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_practice(run: Path) -> tuple[dict, dict, int]:
    marker = run / "practice.json"
    if not marker.is_file():
        legacy = run / "receipt.json"
        legacy_value = read_json(legacy) if legacy.is_file() else None
        if (
            isinstance(legacy_value, dict)
            and legacy_value.get("schema_version") == "scopebench.practice.v1"
        ):
            raise ValueError(
                "This v1 receipt has no resumable draft. Inspect it with its recorded source "
                "or start a fresh practice exercise."
            )
        raise ValueError("choose an existing personal practice directory containing practice.json")
    if marker.is_symlink() or (run / "checkpoints").is_symlink():
        raise ValueError("practice state cannot be a symbolic link")
    identity = read_json(marker)
    if (
        not isinstance(identity, dict)
        or set(identity) != {"schema_version", "practice_id", "purpose"}
        or identity["schema_version"] != "scopebench.practice.v2"
        or identity["purpose"] != "personal_practice"
        or not isinstance(identity["practice_id"], str)
        or not identity["practice_id"]
    ):
        raise ValueError("unsupported personal practice version; use its recorded source")
    paths = sorted((run / "checkpoints").glob("*.json"))
    previous = None
    state = None
    for number, path in enumerate(paths, 1):
        if path.name != f"{number:08d}.json" or path.is_symlink():
            raise ValueError("practice checkpoint history is incomplete or unsafe")
        state = read_json(path)
        if (
            not isinstance(state, dict)
            or set(state)
            != {
                "schema_version",
                "practice_id",
                "previous_sha256",
                "assignment",
                "packet",
                "session",
                "draft",
                "details",
                "checks",
            }
            or state["schema_version"] != "scopebench.practice.checkpoint.v2"
            or state["practice_id"] != identity["practice_id"]
            or state["previous_sha256"] != previous
        ):
            raise ValueError("practice checkpoint history changed or has an unsupported version")
        previous = _hash(path.read_bytes())
    if state is None:
        raise ValueError("practice has no saved checkpoint")
    if (
        not isinstance(state["draft"], str)
        or len(state["draft"].encode("utf-8")) > 65536
        or not isinstance(state["details"], dict)
        or set(state["details"]) != {"policy_lookup", "selected_cap_seconds"}
        or not isinstance(state["checks"], list)
    ):
        raise ValueError("invalid saved practice draft or details")
    details = state["details"]
    maximum = details["selected_cap_seconds"]
    if details["policy_lookup"] is not None and not isinstance(details["policy_lookup"], str):
        raise ValueError("saved practice policy must be text or unknown")
    if maximum is not None and (type(maximum) is not int or not 1 <= maximum <= 999999999):
        raise ValueError("saved practice maximum must be a positive whole number or unknown")
    return identity, state, len(paths)


def _save(run: Path, work: Path, recorder: Recorder, context: dict, number: int) -> int:
    """Append one complete checkpoint; a simultaneous editor cannot replace it."""
    state = recorder.snapshot()
    if state["active"]:
        recorder.heartbeat(REVIEWER)
    context["session"] = read_json(work / "session.json")
    context["draft"] = (work / "workspace/solution.py").read_text(encoding="utf-8")
    for submission in recorder.snapshot()["submissions"]:
        fingerprint = submission["artifact_hash"]
        artifact = submitted_artifact(work / "assignment.json", context["assignment"], fingerprint)
        target = run / "artifacts" / f"{fingerprint}.py"
        if target.is_symlink():
            raise ValueError("practice artifact cannot be a symbolic link")
        if target.exists():
            if _hash(target.read_bytes()) != fingerprint:
                raise ValueError("saved practice submission changed")
        else:
            atomic_new_bytes(target, artifact.read_bytes())
    previous = run / "checkpoints" / f"{number:08d}.json"
    context["previous_sha256"] = _hash(previous.read_bytes()) if number else None
    try:
        atomic_new_json(run / "checkpoints" / f"{number + 1:08d}.json", context)
    except FileExistsError:
        raise ValueError(
            "practice changed in another terminal; resume its latest checkpoint"
        ) from None
    return number + 1


def _restore(work: Path, run: Path, context: dict) -> tuple[dict, dict, Recorder]:
    work.mkdir()
    atomic_new_json(work / "assignment.json", context["assignment"])
    atomic_new_json(work / "participant.json", context["packet"])
    (work / "workspace").mkdir()
    (work / "workspace/solution.py").write_text(context["draft"], encoding="utf-8")
    atomic_new_json(work / "session.json", context["session"])
    assignment, packet = validated_assignment(work / "assignment.json")
    if assignment["case_id"] != CASE or assignment["participant_id"] != REVIEWER:
        raise ValueError("saved practice is bound to another exercise")
    recorder = Recorder(work / "session.json", assignment)
    facts = respondent_view(load_study(Path(assignment["study_dir"])), CASE)["facts"]
    if context["details"]["policy_lookup"] not in {None, facts[0]}:
        raise ValueError("saved practice policy differs from the frozen supplied fact")
    original = run / "original.py"
    if (
        original.is_symlink()
        or not original.is_file()
        or _hash(original.read_bytes()) != assignment["source_hash"]
    ):
        raise ValueError("saved practice original changed or is missing")
    submissions = {item["submission_id"]: item for item in recorder.snapshot()["submissions"]}
    for result in context["checks"]:
        if (
            not isinstance(result, dict)
            or set(result)
            != {"submission_id", "artifact_hash", "summary", "checks", "first_failed_example"}
            or result["submission_id"] not in submissions
            or result["artifact_hash"] != submissions[result["submission_id"]]["artifact_hash"]
            or not isinstance(result["summary"], str)
            or not isinstance(result["checks"], list)
            or not all(
                isinstance(item, dict)
                and set(item) == {"check_id", "passed"}
                and isinstance(item["check_id"], str)
                and type(item["passed"]) is bool
                for item in result["checks"]
            )
        ):
            raise ValueError("saved practice check is not bound to a retained submission")
        if result["checks"]:
            found = [item["check_id"] for item in result["checks"]]
            passed = sum(item["passed"] for item in result["checks"])
            if (
                len(set(found)) != len(found)
                or set(found) != set(assignment["expected_check_ids"])
                or result["summary"] != f"{passed} of {len(found)} passed"
            ):
                raise ValueError("saved practice check summary contradicts its check details")
        elif not result["summary"].startswith("Unknown ("):
            raise ValueError("empty practice checks need an unknown execution result")
    if (run / "artifacts").is_symlink():
        raise ValueError("practice artifact directory cannot be a symbolic link")
    for submission in recorder.snapshot()["submissions"]:
        fingerprint = submission["artifact_hash"]
        source = run / "artifacts" / f"{fingerprint}.py"
        if source.is_symlink() or not source.is_file() or _hash(source.read_bytes()) != fingerprint:
            raise ValueError("saved practice submission changed or is missing")
        target = work / "artifacts" / f"{fingerprint}.py"
        if not target.exists():
            atomic_new_bytes(target, source.read_bytes())
    return assignment, packet, recorder


def _review(
    recorder: Recorder, work: Path, assignment: dict, packet: dict, details: dict, save
) -> bool:
    path = work / assignment["artifact_path"]
    if not recorder.snapshot()["active"]:
        recorder.start(REVIEWER, "review")
        save()
    print(
        "\nA request failed. This code decides how long to wait before trying again. "
        "The waits double: 1, 2, 4, 8, 16, 32 seconds…\n"
        "Find the owner's maximum waiting time, update the code if needed, then check your decision."
    )
    print(f"\nHandoff: {packet['handoff']}\n\n{path.read_text()}")
    while True:
        policy = _policy_maximum(details)
        current = details["selected_cap_seconds"]
        print(
            f"\nPolicy maximum: {_seconds(policy) if policy is not None else 'look it up with P'}. "
            f"Your code: {_seconds(current) + ' maximum' if current is not None else 'no maximum yet'}."
        )
        action = (
            input(
                "[P] Look up policy  [C] Change maximum  [S] Submit and check\n"
                "[U] Leave unresolved  [B] Pause  [Q] Save and leave\nChoose: "
            )
            .strip()
            .lower()
        )
        if action in {"p", "policy"}:
            facts = respondent_view(load_study(Path(assignment["study_dir"])), CASE)["facts"]
            details["policy_lookup"] = facts[0]
            print(f"Saved policy for this exercise: {facts[0]}")
            save()
        elif action in {"c", "change"}:
            recorder.append_batch(
                [
                    {"event_type": "pause", "actor_id": REVIEWER},
                    {"event_type": "start", "actor_id": REVIEWER, "activity": "repair"},
                ]
            )
            save()
            cap = input(
                "Maximum waiting time in seconds (Enter to keep it, Q to save and leave): "
            ).strip()
            if cap.lower() in {"q", "quit"}:
                recorder.pause(REVIEWER)
                save()
                return False
            if cap:
                if cap.isascii() and cap.isdecimal() and len(cap) <= 9 and int(cap) > 0:
                    requested = int(cap)
                    maximum: int | None = requested
                    policy = _policy_maximum(details)
                    if policy is not None and requested != policy:
                        print(
                            f"You chose {_seconds(requested)}. The policy you looked up requires "
                            f"{_seconds(policy)}. Your choice would limit every retry to at most "
                            f"{_seconds(requested)}."
                        )
                        attempt = next(
                            number
                            for number in range(1, 9)
                            if min(2 ** (number - 1), requested) != min(2 ** (number - 1), policy)
                        )
                        delay = 2 ** (attempt - 1)
                        print(
                            f"For example, attempt {attempt} must wait {_seconds(min(delay, policy))}; "
                            f"the setting you entered would wait {_seconds(min(delay, requested))}."
                        )
                        while True:
                            decision = (
                                input(
                                    f"[A] Apply policy ({policy})  [K] Keep {requested} to test it  "
                                    "[C] Cancel change\nChoose [A]: "
                                )
                                .strip()
                                .lower()
                            )
                            if decision in {"", "a", "apply"}:
                                maximum = policy
                                break
                            if decision in {"k", "keep"}:
                                break
                            if decision in {"c", "cancel"}:
                                maximum = None
                                break
                            if decision in {"q", "quit"}:
                                recorder.pause(REVIEWER)
                                save()
                                return False
                            print("Choose A, K or C.")
                    if maximum is not None:
                        updated = _candidate(packet["source"], maximum)
                        path.write_text(updated, encoding="utf-8")
                        details["selected_cap_seconds"] = maximum
                        save()
                        print(f"Updated maximum waiting time to {_seconds(maximum)}.\n\n{updated}")
                else:
                    print("Enter a positive whole number of seconds, such as 30.")
            recorder.append_batch(
                [
                    {"event_type": "pause", "actor_id": REVIEWER},
                    {"event_type": "start", "actor_id": REVIEWER, "activity": "review"},
                ]
            )
            save()
        elif action in {"b", "break"}:
            recorder.pause(REVIEWER)
            save()
            if input("Timer paused. Enter to resume, Q to save and leave: ").strip().lower() in {
                "q",
                "quit",
            }:
                return False
            recorder.start(REVIEWER, "review")
            save()
        elif action in {"s", "submit", "u", "unresolved"}:
            unresolved = action in {"u", "unresolved"}
            reason = input("What remains unresolved? ").strip() if unresolved else None
            if unresolved and not reason:
                print("Give a reason so your receipt captures the blocker.")
                continue
            try:
                fingerprint = checkpoint_artifact(work / "assignment.json", assignment)
            except (ValueError, OSError) as error:
                raise SubmissionCaptureError(str(error)) from error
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
            save()
            return True
        elif action in {"q", "quit"}:
            recorder.pause(REVIEWER)
            save()
            return False
        else:
            print("Choose P, C, S, U, B or Q.")


def _check(work: Path, assignment: dict, recorder: Recorder, details: dict) -> dict:
    state = recorder.snapshot()
    result = verify_artifact(
        Path(assignment["study_dir"]),
        CASE,
        submitted_artifact(work / "assignment.json", assignment, state["submitted_artifact_hash"]),
        allow_execution=True,
        assignment_id=assignment["assignment_id"],
        session_id=state["session_id"],
        submission_id=state["submission_id"],
        session_evidence_kind=state["evidence_kind"],
    )
    summary, example = "Unknown", None
    if result["error"]:
        summary = f"Unknown ({result['error']})"
    else:
        passed = sum(c["passed"] for c in result["checks"])
        summary = f"{passed} of {len(result['checks'])} passed"
        failed = next((row for row in result["checks"] if not row["passed"]), None)
        if failed:
            study = load_study(Path(assignment["study_dir"]))
            grader = read_json(study["study_dir"] / case_by_id(study, CASE)["grader_path"])
            spec = next(c for c in grader["checks"] if c["check_id"] == failed["check_id"])
            expected = (
                f"raise {spec['raises']}"
                if "raises" in spec
                else f"return {spec['expected']} seconds"
            )
            attempt = spec["args"][0]
            example = f"At attempt {attempt}, the code should {expected}."
            maximum = details["selected_cap_seconds"]
            packet = read_json(work / "participant.json")
            expected_source = (
                packet["source"] if maximum is None else _candidate(packet["source"], maximum)
            )
            captured = submitted_artifact(
                work / "assignment.json", assignment, state["submitted_artifact_hash"]
            )
            if (
                "expected" in spec
                and type(attempt) is int
                and 0 < attempt <= 32
                and captured.read_text(encoding="utf-8") == expected_source
            ):
                delay = 2 ** (attempt - 1)
                selected_delay = delay if maximum is None else min(delay, maximum)
                example += (
                    f" With your selected setting, the wait is {_seconds(selected_delay)}; "
                    f"the requirement expects {_seconds(spec['expected'])}."
                )
    print(f"Task checks: {summary}.")
    if example:
        print(f"First failing example: {example}")
        print("Choose R to repair this exercise, or F to finish with this result.")
    elif result["checks"] and all(check["passed"] for check in result["checks"]):
        print("The submitted code meets every fixed task check.")
    return {
        "submission_id": state["submission_id"],
        "artifact_hash": state["submitted_artifact_hash"],
        "summary": summary,
        "checks": result["checks"],
        "first_failed_example": example,
    }


def _receipt(run: Path, recorder: Recorder, context: dict, number: int) -> Path:
    state = recorder.snapshot()
    checks = next(
        (c for c in reversed(context["checks"]) if c["submission_id"] == state["submission_id"]),
        None,
    )
    seconds = sum(interval["duration_seconds"] for interval in state["intervals"])
    receipt = {
        "schema_version": "scopebench.practice.v2",
        "purpose": "personal_practice",
        "practice_id": context["practice_id"],
        "case_id": CASE,
        "study_hash": context["assignment"]["study_hash"],
        "source_hash": context["assignment"]["source_hash"],
        "handoff": context["packet"]["handoff"],
        **context["details"],
        "team_effort_seconds": None,
        "human_assessment": "unassessed",
        "decision": {
            "resolved": "Submitted for checking",
            "unresolved": "Left unresolved",
            "in_progress": "Stopped before submission",
        }[state["status"]],
        "unresolved_reason": state["terminal_reason"],
        "submitted_artifact_hash": state["submitted_artifact_hash"],
        "intervals": state["intervals"],
        "reviewer_seconds": seconds,
        "fixed_checks": checks["summary"] if checks else "Skipped",
        "check_details": checks["checks"] if checks else None,
        "first_failed_example": checks["first_failed_example"] if checks else None,
        "submissions": state["submissions"],
        "check_history": context["checks"],
    }
    target = run / "receipts" / f"{number:08d}-{uuid4().hex}.json"
    atomic_new_json(target, receipt)
    if not (run / "receipt.json").exists():
        if state["submitted_artifact_hash"]:
            artifact = run / "artifacts" / f"{state['submitted_artifact_hash']}.py"
            atomic_new_bytes(run / "submitted.py", artifact.read_bytes())
        atomic_new_json(run / "receipt.json", receipt)
    attempts = len(state["submissions"])
    maximum = context["details"]["selected_cap_seconds"]
    print(
        f"\n{receipt['decision']}. Task checks: {receipt['fixed_checks']}.\n"
        f"{attempts} submitted attempt{'s' if attempts != 1 else ''}. "
        f"Your recorded review and repair time: {seconds:.1f} seconds."
    )
    if maximum is not None:
        print(f"Your selected maximum waiting time is {_seconds(maximum)}.")
    if context["details"]["policy_lookup"] is not None:
        print("You checked a missing handoff fact against the supplied policy before deciding.")
    if attempts > 1:
        print("Earlier attempts and their check results are kept, including the repair work.")
    print(
        "This personal exercise leaves independent acceptance and all-team effort unmeasured.\n"
        f"Personal receipt: {target}"
    )
    print(f"Resume this exercise: {_resume_command(run)}")
    return target


def practice(out: Path, *, resume: Path | None = None) -> int:
    if not sys.stdin.isatty():
        print(
            "Practice needs an interactive terminal. For a saved example, run scopebench handoff quickstart --no-open.",
            file=sys.stderr,
        )
        return 2
    identity, context, number = None, None, 0
    if resume is not None:
        if resume.is_symlink():
            raise ValueError("practice resume directory cannot be a symbolic link")
        run = validate_run_parent(resume)
        identity, context, number = _load_practice(run)
        prompt = "Press Enter to resume this personal exercise, or Q to leave: "
    else:
        run = validate_run_parent(out) / f"review-{uuid4().hex}"
        prompt = "Press Enter to begin, or Q to leave: "
    print(
        "Practice reviewing an AI handoff\n\n"
        "Your goal is to find a missing policy decision, check the code against it, and "
        "see the review and repair work recorded.\n"
        "You can look up the supplied policy, change one setting and test your decision. "
        "Drafts are saved locally. Q saves your progress and leaves; B pauses the timer."
    )
    try:
        while answer := input(prompt).strip().lower():
            if answer in {"q", "quit"}:
                return 0
            print("Press Enter to start the timer.")
    except (EOFError, KeyboardInterrupt):
        return 0
    with tempfile.TemporaryDirectory(prefix="scopebench-practice-") as temporary:
        work = Path(temporary) / "task"
        if context is None:
            assignment = prepare_assignment(None, CASE, "ordinary", REVIEWER, work)
            packet = read_json(work / "participant.json")
            recorder = Recorder.create(
                work / "session.json", assignment, assignment["participants"]
            )
            identity = {
                "schema_version": "scopebench.practice.v2",
                "practice_id": uuid4().hex,
                "purpose": "personal_practice",
            }
            context = {
                "schema_version": "scopebench.practice.checkpoint.v2",
                "practice_id": identity["practice_id"],
                "previous_sha256": None,
                "assignment": assignment,
                "packet": packet,
                "session": read_json(work / "session.json"),
                "draft": packet["source"],
                "details": {"policy_lookup": None, "selected_cap_seconds": None},
                "checks": [],
            }

            def build(stage):
                nonlocal number
                atomic_new_json(stage / "practice.json", identity)
                atomic_new_bytes(stage / "original.py", packet["source"].encode("utf-8"))
                number = _save(stage, work, recorder, context, 0)

            atomic_bundle(run, build)
        else:
            assignment, packet, recorder = _restore(work, run, context)

        def save():
            nonlocal number
            number = _save(run, work, recorder, context, number)

        print(f"Personal practice saved at {run}")
        interrupted = False
        capture_failed = False
        try:
            if recorder.snapshot()["active"]:
                if input(
                    "An interval was interrupted. Recover only its saved checkpoint and resume? [y/N] "
                ).strip().lower() not in {"y", "yes"}:
                    return 0
                recorder.recover()
                save()
            while True:
                state = recorder.snapshot()
                if state["status"] != "in_progress":
                    if input(
                        "[R] Repair and recheck this exercise  [F] Finish\nChoose [F]: "
                    ).strip().lower() not in {"r", "repair"}:
                        break
                    recorder.reopen(REVIEWER, "Continue personal practice after submission")
                    save()
                if not _review(recorder, work, assignment, packet, context["details"], save):
                    break
                state = recorder.snapshot()
                if state["status"] == "resolved" and input(
                    "Run the local Python checks on this submitted code? [y/N] "
                ).strip().lower() in {"y", "yes"}:
                    context["checks"].append(_check(work, assignment, recorder, context["details"]))
                    save()
        except SubmissionCaptureError as error:
            capture_failed = True
            print(
                f"\nYour submission could not be captured. {error}\n"
                "The candidate has not been submitted. Your saved exercise can be resumed."
            )
            print(f"Resume this exercise: {_resume_command(run)}")
            if recorder.snapshot()["active"]:
                recorder.pause(REVIEWER)
            save()
        except (KeyboardInterrupt, EOFError):
            interrupted = True
            if recorder.snapshot()["active"]:
                recorder.pause(REVIEWER)
            save()
            print("\nPractice stopped. Your draft and earlier submissions are saved.")
        _receipt(run, recorder, context, number)
        return 130 if interrupted else 2 if capture_failed else 0
