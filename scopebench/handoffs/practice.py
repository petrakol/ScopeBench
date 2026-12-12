"""A resumable personal rehearsal with immutable drafts, submissions and receipts."""

from __future__ import annotations

import hashlib
import re
import shlex
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from .recorder import Recorder, _locked
from .storage import atomic_bundle, atomic_new_bytes, atomic_new_json, validate_run_parent
from .study import case_by_id, load_study, prepare_assignment, read_json, respondent_view
from .verification import verify_artifact
from .web import checkpoint_artifact, submitted_artifact, validated_assignment

REVIEWER = "local-reviewer"
CASE = "retry_cap"  # Historical v2 sessions retain the original retry exercise.
DEFAULT_CASE = "display_name"


def _practice_study_dir(case_id: str) -> Path | None:
    if case_id == CASE:
        return None
    if case_id != "display_name":
        raise ValueError("unsupported personal exercise")
    from .study import default_study_dir

    return default_study_dir().parent / "personal_practice_v3"


def _selection_key(details: dict) -> str:
    return "selected_limit" if "selected_limit" in details else "selected_cap_seconds"


def _maximum(details: dict) -> int | None:
    value = details[_selection_key(details)]
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError("saved practice maximum must be a whole number or unknown")
    return value


def _limit_text(value: int, details: dict) -> str:
    return (
        f"{value} character" + ("" if value == 1 else "s")
        if "selected_limit" in details
        else _seconds(value)
    )


class PracticeConflict(ValueError):
    """Saved practice changed or a write is uncertain; reopen its durable checkpoint."""


class SubmissionCaptureError(Exception):
    """The candidate could not be captured before a submission event was written."""


def _resume_command(run: Path) -> str:
    return shlex.join(
        [sys.executable, "-m", "scopebench.cli", "handoff", "practice", "--resume", str(run)]
    )


def _policy_maximum(details: dict) -> int | None:
    match = re.fullmatch(
        r"The selected maximum (?:delay is ([0-9]+) seconds|length is ([0-9]+) characters)\.",
        details["policy_lookup"] or "",
    )
    return int(match[1] or match[2]) if match else None


def _seconds(value: int) -> str:
    return f"{value} second" + ("" if value == 1 else "s")


def _candidate(source: str, maximum: int) -> str:
    if source.startswith("def display_name("):
        original_line = "    return name.strip()\n"
        if not source.endswith(original_line):
            raise ValueError("the practice edit no longer matches the original name function")
        return source.removesuffix(original_line) + f"    return name.strip()[:{maximum}]\n"
    expression = "2 ** (attempt - 1)"
    original_line = f"    return {expression}\n"
    if not source.endswith(original_line):
        raise ValueError("the practice edit no longer matches the frozen candidate")
    return source.removesuffix(original_line) + f"    return min({expression}, {maximum})\n"


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _history_signature(run: Path) -> tuple:
    """Notice changed bytes/paths without reparsing every unchanged v2 snapshot.

    A fresh open still validates the complete hash chain. ctime also detects a
    same-size edit whose mtime was restored; a changed signature is revalidated.
    This is a local filesystem continuity guard, not tamper-proof storage.
    """
    paths = [run / "practice.json", run / "checkpoints"]
    paths.extend(sorted((run / "checkpoints").glob("*.json")))
    signature = []
    for path in paths:
        stat = path.lstat()
        if path.is_symlink():
            raise ValueError("practice state cannot be a symbolic link")
        signature.append(
            (
                path.name,
                stat.st_dev,
                stat.st_ino,
                stat.st_mode,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        )
    return tuple(signature)


def _choice(source: str, original: str) -> tuple[int | None, str]:
    """Describe only choices proven by the retained captured bytes."""
    if original.startswith("def display_name("):
        if source == original:
            return None, "Original code; no name-length maximum"
        match = re.search(r"    return name\.strip\(\)\[:([0-9]+)\]\n\Z", source)
        if match and source == _candidate(original, int(match[1])):
            maximum = int(match[1])
            return maximum, f"Maximum {maximum} character" + ("" if maximum == 1 else "s")
        return None, "Custom captured code; maximum not inferred"
    if source == original:
        return None, "Original code; no maximum"
    match = re.search(r"    return min\(2 \*\* \(attempt - 1\), ([0-9]+)\)\n\Z", source)
    if match:
        maximum = int(match[1])
        if source == _candidate(original, maximum):
            return maximum, f"Maximum {_seconds(maximum)}"
    return None, "Custom captured code; maximum not inferred"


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
        or identity["schema_version"] not in {"scopebench.practice.v2", "scopebench.practice.v3"}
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
            or state["schema_version"]
            != identity["schema_version"].replace("practice.v", "practice.checkpoint.v")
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
        or set(state["details"])
        != {
            "policy_lookup",
            "selected_limit"
            if identity["schema_version"].endswith("v3")
            else "selected_cap_seconds",
        }
        or not isinstance(state["checks"], list)
    ):
        raise ValueError("invalid saved practice draft or details")
    details = state["details"]
    maximum = _maximum(details)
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
    expected_case = "display_name" if context["schema_version"].endswith("v3") else CASE
    if assignment["case_id"] != expected_case or assignment["participant_id"] != REVIEWER:
        raise ValueError("saved practice is bound to another exercise")
    recorder = Recorder(work / "session.json", assignment)
    facts = respondent_view(load_study(Path(assignment["study_dir"])), assignment["case_id"])[
        "facts"
    ]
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


def _review(session: "PracticeSession") -> bool:
    packet, details = session.packet, session.context["details"]
    path = session.work / session.assignment["artifact_path"]
    if not session.state()["active"]:
        session.dispatch("start")
    is_name = session.assignment["case_id"] == "display_name"
    if is_name:
        print(
            "\nA badge needs a readable name. Find the event owner's maximum name length, trim spaces, then shorten only names that exceed that maximum."
        )
    else:
        print(
            "\nA request failed. This code decides how long to wait before trying again. "
            "The waits double: 1, 2, 4, 8, 16, 32 seconds…\n"
            "Find the owner's maximum waiting time, update the code if needed, then check your decision."
        )
    print(f"\nHandoff: {packet['handoff']}\n\n{path.read_text()}")
    while True:
        policy = _policy_maximum(details)
        current = _maximum(details)
        print(
            f"\nPolicy maximum: {_limit_text(policy, details) if policy is not None else 'look it up with P'}. "
            f"Your code: {_limit_text(current, details) + ' maximum' if current is not None else 'no maximum yet'}."
        )
        action = (
            input(
                "[P] Look up policy  [C] Change maximum  [S] Submit and check\n"
                "[U] Leave unresolved  [B] Pause  [Q] Save and leave\nChoose: "
            )
            .strip()
            .lower()
        )
        if action in {"p", "policy", "lookup", "look up policy"}:
            state = session.dispatch("lookup")
            print(f"Saved policy for this exercise: {state['policy_fact']}")
        elif action in {"c", "change", "change maximum"}:
            session.dispatch("begin_edit")
            cap = input(
                "Maximum name length in characters (Enter to keep it, Q to save and leave): "
                if is_name
                else "Maximum waiting time in seconds (Enter to keep it, Q to save and leave): "
            ).strip()
            if cap.lower() in {"q", "quit"}:
                session.dispatch("pause")
                return False
            if cap:
                if cap.isascii() and cap.isdecimal() and len(cap) <= 9 and int(cap) > 0:
                    requested = int(cap)
                    maximum: int | None = requested
                    policy = _policy_maximum(details)
                    if policy is not None and requested != policy:
                        if is_name:
                            print(
                                f"You chose {_limit_text(requested, details)}. The event policy requires {_limit_text(policy, details)}."
                            )
                        else:
                            print(
                                f"You chose {_seconds(requested)}. The policy you looked up requires "
                                f"{_seconds(policy)}. Your choice would limit every retry to at most "
                                f"{_seconds(requested)}."
                            )
                        if not is_name:
                            attempt = next(
                                number
                                for number in range(1, 9)
                                if min(2 ** (number - 1), requested)
                                != min(2 ** (number - 1), policy)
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
                                session.dispatch("pause")
                                return False
                            print("Choose A, K or C.")
                    if maximum is not None:
                        state = session.dispatch(
                            "set_maximum", maximum=maximum, confirm_mismatch=True
                        )
                        print(
                            f"Updated maximum to {_limit_text(maximum, details)}.\n\n{state['source']}"
                            if is_name
                            else f"Updated maximum waiting time to {_seconds(maximum)}.\n\n{state['source']}"
                        )
                else:
                    print(
                        "Enter a positive whole number of characters, such as 24."
                        if is_name
                        else "Enter a positive whole number of seconds, such as 30."
                    )
            if session.state()["active_stage"] == "repair":
                session.dispatch("end_edit")
        elif action in {"b", "break", "pause"}:
            session.dispatch("pause")
            while True:
                decision = (
                    input("Timer paused. Enter to resume, Q to save and leave: ").strip().lower()
                )
                if decision in {"q", "quit", "save", "leave", "finish"}:
                    return False
                if decision in {"", "resume", "continue"}:
                    break
                print("Choose Continue to resume the timer, or Q to save and leave.")
            session.dispatch("resume_work")
        elif action in {"s", "submit", "u", "unresolved"}:
            unresolved = action in {"u", "unresolved"}
            reason = input("What remains unresolved? ").strip() if unresolved else None
            if unresolved and not reason:
                print("Give a reason so your receipt captures the blocker.")
                continue
            session.dispatch("unresolved" if unresolved else "submit", reason=reason)
            return True
        elif action in {"q", "quit", "save", "leave", "finish"}:
            session.dispatch("pause")
            return False
        else:
            print("Choose P, C, S, U, B or Q.")


def _check(
    work: Path, assignment: dict, recorder: Recorder, details: dict, *, emit: bool = True
) -> dict:
    state = recorder.snapshot()
    result = verify_artifact(
        Path(assignment["study_dir"]),
        assignment["case_id"],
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
            grader = read_json(
                study["study_dir"] / case_by_id(study, assignment["case_id"])["grader_path"]
            )
            spec = next(c for c in grader["checks"] if c["check_id"] == failed["check_id"])
            expected = (
                f"raise {spec['raises']}"
                if "raises" in spec
                else f"return {spec['expected']!r}"
                if assignment["case_id"] == "display_name"
                else f"return {spec['expected']} seconds"
            )
            attempt = spec["args"][0]
            example = (
                f"For name {attempt!r}, the code should {expected}."
                if assignment["case_id"] == "display_name"
                else f"At attempt {attempt}, the code should {expected}."
            )
            maximum = _maximum(details)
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
    if emit:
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


def _receipt(
    run: Path, recorder: Recorder, context: dict, number: int, *, emit: bool = True
) -> Path:
    state = recorder.snapshot()
    checks = next(
        (c for c in reversed(context["checks"]) if c["submission_id"] == state["submission_id"]),
        None,
    )
    seconds = sum(interval["duration_seconds"] for interval in state["intervals"])
    receipt = {
        "schema_version": "scopebench.practice.v3"
        if context["assignment"]["case_id"] == "display_name"
        else "scopebench.practice.v2",
        "purpose": "personal_practice",
        "practice_id": context["practice_id"],
        "case_id": context["assignment"]["case_id"],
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
    if not emit:
        return target
    attempts = len(state["submissions"])
    maximum = _maximum(context["details"])
    print(
        f"\n{receipt['decision']}. Task checks: {receipt['fixed_checks']}.\n"
        f"{attempts} submitted attempt{'s' if attempts != 1 else ''}. "
        f"Your recorded review and repair time: {seconds:.1f} seconds."
    )
    if maximum is not None:
        print(
            f"Your selected maximum name length is {_limit_text(maximum, context['details'])}."
            if context["assignment"]["case_id"] == "display_name"
            else f"Your selected maximum waiting time is {_seconds(maximum)}."
        )
    if context["details"]["policy_lookup"] is not None:
        print("You checked a missing handoff fact against the supplied policy before deciding.")
    if attempts > 1:
        print("Earlier attempts and their check results are kept, including the repair work.")
    print(
        "This personal exercise leaves independent acceptance and all-team effort unmeasured.\n"
        f"Personal receipt: {target}"
    )
    if checks and checks["checks"] and all(item["passed"] for item in checks["checks"]):
        if context["assignment"]["case_id"] == "display_name":
            print(
                "A name longer than the badge now fits the selected maximum. Short names remain intact."
            )
        else:
            print(
                "At retry 6, the original code waited 32 seconds. "
                f"Your captured setting waits {min(32, maximum) if maximum is not None else 32} seconds."
            )
        if context["details"]["policy_lookup"] is None:
            print("The examples passed. The policy has not been looked up in this exercise.")
    print(f"Resume this exercise: {_resume_command(run)}")
    print(
        "You are back in Terminal after this exercise. To plan actual team measurement, "
        "run ./start plan. Use unrelated training for pilot participants; "
        "personal receipts do not become study records."
    )
    return target


class PracticeSession:
    """Share the personal exercise operations between terminal and browser controls."""

    def __init__(self, out: Path, resume: Path | None = None, *, exercise: str | None = None):
        self.out = out
        self.resume = resume
        self.exercise = exercise or DEFAULT_CASE
        self.finished = False
        self.receipt_path: Path | None = None
        self._temporary: tempfile.TemporaryDirectory | None = None
        self._invalid = False
        self._mutation_started = False

    def __enter__(self) -> "PracticeSession":
        self._temporary = tempfile.TemporaryDirectory(prefix="scopebench-practice-")
        self.work = Path(self._temporary.name) / "task"
        try:
            if self.resume is not None:
                if self.resume.is_symlink():
                    raise ValueError("practice resume directory cannot be a symbolic link")
                self.run = validate_run_parent(self.resume)
                _, self.context, self.number = _load_practice(self.run)
                self.assignment, self.packet, self.recorder = _restore(
                    self.work, self.run, self.context
                )
                self.recovery_required = bool(self.recorder.snapshot()["active"])
                receipts = sorted((self.run / "receipts").glob("*.json"))
                self.receipt_path = receipts[-1] if receipts else None
            else:
                self.run = validate_run_parent(self.out) / f"review-{uuid4().hex}"
                self.assignment = prepare_assignment(
                    _practice_study_dir(self.exercise),
                    self.exercise,
                    "ordinary",
                    REVIEWER,
                    self.work,
                )
                self.packet = read_json(self.work / "participant.json")
                self.recorder = Recorder.create(
                    self.work / "session.json", self.assignment, self.assignment["participants"]
                )
                identity = {
                    "schema_version": "scopebench.practice.v3"
                    if self.exercise == "display_name"
                    else "scopebench.practice.v2",
                    "practice_id": uuid4().hex,
                    "purpose": "personal_practice",
                }
                self.context = {
                    "schema_version": identity["schema_version"].replace(
                        "practice.v", "practice.checkpoint.v"
                    ),
                    "practice_id": identity["practice_id"],
                    "previous_sha256": None,
                    "assignment": self.assignment,
                    "packet": self.packet,
                    "session": read_json(self.work / "session.json"),
                    "draft": self.packet["source"],
                    "details": {
                        "policy_lookup": None,
                        "selected_limit"
                        if self.exercise == "display_name"
                        else "selected_cap_seconds": None,
                    },
                    "checks": [],
                }

                def build(stage):
                    atomic_new_json(stage / "practice.json", identity)
                    atomic_new_bytes(stage / "original.py", self.packet["source"].encode("utf-8"))
                    self.number = _save(stage, self.work, self.recorder, self.context, 0)

                atomic_bundle(self.run, build)
                self.recovery_required = False
            self._checkpoint_hash = _hash(
                (self.run / "checkpoints" / f"{self.number:08d}.json").read_bytes()
            )
            self._history_signature = _history_signature(self.run)
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Keep the last durable checkpoint when the process closes unexpectedly."""
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def _save(self) -> None:
        try:
            self.number = _save(self.run, self.work, self.recorder, self.context, self.number)
            self._checkpoint_hash = _hash(
                (self.run / "checkpoints" / f"{self.number:08d}.json").read_bytes()
            )
            signature = _history_signature(self.run)
            prior = self._history_signature
            # Only our appended checkpoint and its directory metadata may have
            # changed. Never bless an edited older snapshot as a side effect.
            if (
                signature[0] != prior[0]
                or signature[1][:4] != prior[1][:4]
                or signature[2:-1] != prior[2:]
            ):
                _load_practice(self.run)
                if _history_signature(self.run) != signature:
                    raise ValueError("practice changed while saving its checkpoint")
            self._history_signature = signature
        except Exception as error:
            self._invalid = True
            raise PracticeConflict(
                "Saving was interrupted. Reopen this exercise to recover its last saved checkpoint."
            ) from error

    def _ensure_current(self) -> None:
        if self._invalid:
            raise PracticeConflict(
                "Reopen this exercise to recover its last saved checkpoint before continuing."
            )
        try:
            signature = _history_signature(self.run)
            if signature == self._history_signature:
                return
            _, _, number = _load_practice(self.run)
            fingerprint = _hash((self.run / "checkpoints" / f"{number:08d}.json").read_bytes())
            if number != self.number or fingerprint != self._checkpoint_hash:
                raise ValueError("a different process changed the saved exercise")
            if _history_signature(self.run) != signature:
                raise ValueError("saved exercise changed while its history was validated")
            self._history_signature = signature
        except (ValueError, OSError) as error:
            self._invalid = True
            raise PracticeConflict(
                "This exercise changed in another process. Reopen it before continuing."
            ) from error

    def require_recovery(self) -> None:
        """Reattaching a page must not charge its uncertain gap as active work."""
        with _locked(self.run / "practice.json"):
            self._ensure_current()
            if self.recorder.snapshot()["active"]:
                self.recovery_required = True

    def _require_work(self) -> None:
        state = self.recorder.snapshot()
        if self.recovery_required:
            raise ValueError("recover the interrupted checkpoint before continuing")
        if state["status"] != "in_progress":
            raise ValueError("choose continue review before changing a submitted result")
        if not state["active"]:
            raise ValueError("start or resume the timer before doing review work")

    def state(self) -> dict:
        self._ensure_current()
        recorded = self.recorder.snapshot()
        details = self.context["details"]
        latest = next(
            (
                item
                for item in reversed(self.context["checks"])
                if item["submission_id"] == recorded["submission_id"]
            ),
            None,
        )
        checks = {item["submission_id"]: item for item in self.context["checks"]}
        specs = {}
        if any(result["checks"] for result in checks.values()):
            study = load_study(Path(self.assignment["study_dir"]))
            grader = read_json(
                study["study_dir"] / case_by_id(study, self.assignment["case_id"])["grader_path"]
            )
            specs = {item["check_id"]: item for item in grader["checks"]}
        attempts = []
        for item in recorded["submissions"]:
            result = checks.get(item["submission_id"])
            artifact = self.run / "artifacts" / f"{item['artifact_hash']}.py"
            if artifact.is_symlink() or _hash(artifact.read_bytes()) != item["artifact_hash"]:
                raise PracticeConflict("Saved practice submission changed; reopen the exercise.")
            source = artifact.read_text(encoding="utf-8")
            maximum, choice = _choice(source, self.packet["source"])
            check_details = []
            for check in result["checks"] if result else []:
                spec = specs[check["check_id"]]
                expected = (
                    f"raise {spec['raises']}"
                    if "raises" in spec
                    else f"return {spec['expected']!r}"
                    if self.assignment["case_id"] == "display_name"
                    else f"return {_seconds(spec['expected'])}"
                )
                check_details.append(
                    {
                        **check,
                        "description": f"For name {spec['args'][0]!r}, {expected}."
                        if self.assignment["case_id"] == "display_name"
                        else f"At attempt {spec['args'][0]}, {expected}.",
                    }
                )
            status = (
                "not_checked"
                if result is None
                else "execution_error"
                if not result["checks"]
                else "passed"
                if all(check["passed"] for check in result["checks"])
                else "failed"
            )
            attempts.append(
                {
                    **item,
                    "captured_source": source,
                    "selected_maximum": maximum,
                    "choice_summary": choice,
                    "check_status": status,
                    "check_details": check_details,
                    "check_summary": result["summary"] if result else "Not checked",
                    "first_failed_example": result["first_failed_example"] if result else None,
                }
            )
        if self.finished:
            phase = "finished"
        elif self.recovery_required:
            phase = "recovery"
        elif recorded["status"] != "in_progress":
            phase = "submitted"
        elif not self.context["session"]["events"]:
            phase = "intro"
        else:
            phase = "review"
        by_stage: dict[str, float] = {}
        for interval in recorded["intervals"]:
            stage = interval["activity"]
            by_stage[stage] = by_stage.get(stage, 0.0) + interval["duration_seconds"]
        active = recorded["active"] if not self.recovery_required else []
        active_seconds = sum(
            max(0.0, time.monotonic() - item["monotonic_start"])
            for item in active
            if item["monotonic_start"] is not None
        )
        seconds = sum(by_stage.values())
        last_attempt = attempts[-1] if attempts else None
        wait_example = None
        if (
            self.assignment["case_id"] != "display_name"
            and last_attempt
            and not last_attempt["choice_summary"].startswith("Custom")
        ):
            captured_maximum = last_attempt["selected_maximum"]
            wait_example = {
                "attempt": 6,
                "original_seconds": 32,
                "captured_seconds": min(32, captured_maximum)
                if captured_maximum is not None
                else 32,
            }
        return {
            "revision": self.number,
            "practice_id": self.context["practice_id"],
            "session_id": recorded["session_id"],
            "phase": phase,
            "status": recorded["status"],
            "policy_maximum": _policy_maximum(details),
            "policy_fact": details["policy_lookup"],
            "captured_wait_example": wait_example,
            "selected_maximum": _maximum(details),
            "task_kind": self.assignment["case_id"],
            "limit_unit": "characters"
            if self.assignment["case_id"] == "display_name"
            else "seconds",
            "limit_label": "Maximum name length"
            if self.assignment["case_id"] == "display_name"
            else "Maximum waiting time",
            "intro_text": "Fit a name on a badge"
            if self.assignment["case_id"] == "display_name"
            else "How long should the retry wait?",
            "task_explanation": "Trim spaces, then shorten a name only when it exceeds the maximum selected by the event owner."
            if self.assignment["case_id"] == "display_name"
            else "Keep the waits doubling until they reach the maximum selected by the owner.",
            "example_input": "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            if self.assignment["case_id"] == "display_name"
            else None,
            "captured_example": {
                "original": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                "captured": "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: last_attempt["selected_maximum"]]
                if last_attempt["selected_maximum"] is not None
                else "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            }
            if self.assignment["case_id"] == "display_name"
            and last_attempt
            and not last_attempt["choice_summary"].startswith("Custom")
            else None,
            "source": (self.work / "workspace/solution.py").read_text(encoding="utf-8"),
            "original_source": self.packet["source"],
            "task": self.packet["task"],
            "task_title": self.packet["task"].split("\n", 1)[0],
            "handoff": self.packet["handoff"],
            "latest_check": latest,
            "attempts": attempts,
            "check_history": self.context["checks"],
            "recorded_seconds": seconds,
            "live_seconds": seconds + active_seconds,
            "active_seconds_current": active_seconds,
            "active_stage": active[0]["activity"] if active else None,
            "recorded_by_stage": by_stage,
            "active": bool(recorded["active"]) and not self.recovery_required,
            "supported_practice_minutes": 5,
            "paused": not bool(recorded["active"]) and phase == "review",
            "run_path": str(self.run),
            "resume_command": _resume_command(self.run),
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "unresolved_reason": recorded["terminal_reason"],
        }

    def dispatch(self, action: str, *, expected_revision: int | None = None, **values) -> dict:
        """Apply one explicit action, refusing stale or uncertain local state."""
        with _locked(self.run / "practice.json"):
            self._ensure_current()
            if expected_revision is not None and (
                type(expected_revision) is not int or expected_revision != self.number
            ):
                raise ValueError(
                    "the exercise changed; refresh its current state before continuing"
                )
            self._mutation_started = False
            try:
                return self._dispatch(action, **values)
            except BaseException as error:
                if self._mutation_started:
                    self._invalid = True
                    if isinstance(error, Exception) and not isinstance(error, PracticeConflict):
                        raise PracticeConflict(
                            "The action was interrupted. Reopen this exercise to recover its saved state."
                        ) from error
                raise

    def _stage(self, activity: str) -> None:
        self._require_work()
        current = self.recorder.snapshot()["active"][0]["activity"]
        if current == activity:
            return
        self._mutation_started = True
        self.recorder.append_batch(
            [
                {"event_type": "pause", "actor_id": REVIEWER},
                {"event_type": "start", "actor_id": REVIEWER, "activity": activity},
            ]
        )
        self._save()

    def _run_checks(self, *, emit: bool = False) -> None:
        self.context["checks"].append(
            _check(self.work, self.assignment, self.recorder, self.context["details"], emit=emit)
        )
        self._save()

    def _dispatch(self, action: str, **values) -> dict:
        if action in {"start", "begin"}:
            if self.recorder.snapshot()["status"] != "in_progress":
                raise ValueError("choose continue review for this submitted result")
            if self.recovery_required:
                raise ValueError("recover the interrupted checkpoint before continuing")
            if self.recorder.snapshot()["active"]:
                raise ValueError("the review timer is already running")
            self._mutation_started = True
            self.finished = False
            self.recorder.start(REVIEWER, "review")
            self._save()
        elif action == "recover":
            if not self.recovery_required:
                raise ValueError("this exercise has no interrupted interval to recover")
            self._mutation_started = True
            self.recorder.recover()
            self.recovery_required = False
            self._save()
        elif action == "lookup":
            self._require_work()
            facts = respondent_view(
                load_study(Path(self.assignment["study_dir"])), self.assignment["case_id"]
            )["facts"]
            self._mutation_started = True
            self.context["details"]["policy_lookup"] = facts[0]
            self._save()
        elif action == "set_maximum":
            self._require_work()
            maximum = values.get("maximum")
            if type(maximum) is not int or not 1 <= maximum <= 999999999:
                raise ValueError(
                    "enter a positive whole number of characters"
                    if self.assignment["case_id"] == "display_name"
                    else "enter a positive whole number of seconds"
                )
            policy = _policy_maximum(self.context["details"])
            if (
                policy is not None
                and maximum != policy
                and values.get("confirm_mismatch") is not True
            ):
                raise ValueError(
                    "the setting differs from the known policy; confirm that choice or apply the policy"
                )
            self._stage("repair")
            self._mutation_started = True
            (self.work / "workspace/solution.py").write_text(
                _candidate(self.packet["source"], maximum), encoding="utf-8"
            )
            self.context["details"][_selection_key(self.context["details"])] = maximum
            self._save()
            self._stage("review")
        elif action in {"begin_edit", "end_edit"}:
            self._stage("repair" if action == "begin_edit" else "review")
        elif action in {"submit", "unresolved"}:
            self._require_work()
            reason = values.get("reason") if action == "unresolved" else None
            if action == "unresolved" and (not isinstance(reason, str) or not reason.strip()):
                raise ValueError(
                    "describe what is blocking the review before leaving it unresolved"
                )
            run_checks = values.get("run_checks", False)
            if type(run_checks) is not bool:
                raise ValueError("choose explicitly whether to run the local Python checks")
            try:
                fingerprint = checkpoint_artifact(self.work / "assignment.json", self.assignment)
            except (ValueError, OSError) as error:
                raise SubmissionCaptureError(str(error)) from error
            self._mutation_started = True
            self.recorder.append_batch(
                [
                    {"event_type": "pause", "actor_id": REVIEWER},
                    {
                        "event_type": "submit",
                        "status": "unresolved" if action == "unresolved" else "resolved",
                        "artifact_hash": fingerprint,
                        "text": reason,
                    },
                ]
            )
            self._save()
            if action == "submit" and run_checks:
                self._run_checks()
        elif action == "check":
            if self.recorder.snapshot()["status"] != "resolved":
                raise ValueError("submit this code before running its local checks")
            if values.get("run_checks") is not True:
                raise ValueError("choose explicitly to run the local Python checks")
            self._mutation_started = True
            self._run_checks(emit=values.get("emit") is True)
        elif action == "repair":
            if self.recovery_required:
                raise ValueError("recover the interrupted checkpoint before continuing")
            current = self.recorder.snapshot()
            self._mutation_started = True
            if current["status"] != "in_progress":
                self.recorder.reopen(REVIEWER, "Continue personal practice after submission")
            if not self.recorder.snapshot()["active"]:
                self.recorder.start(REVIEWER, "review")
            self.finished = False
            self._save()
        elif action == "pause":
            self._require_work()
            self._mutation_started = True
            self.recorder.pause(REVIEWER)
            self._save()
        elif action in {"resume", "resume_work"}:
            return self._dispatch("start")
        elif action == "heartbeat":
            self._require_work()
            self._mutation_started = True
            self._save()
        elif action in {"save", "finish", "save_leave"}:
            if self.recovery_required:
                raise ValueError("recover the interrupted checkpoint before finishing")
            self._mutation_started = True
            if self.recorder.snapshot()["active"]:
                self.recorder.pause(REVIEWER)
            self._save()
            self.receipt_path = _receipt(
                self.run,
                self.recorder,
                self.context,
                self.number,
                emit=values.get("emit") is True,
            )
            self.finished = True
        else:
            raise ValueError("choose an available practice action")
        return self.state()


def practice(out: Path, *, resume: Path | None = None) -> int:
    if not sys.stdin.isatty():
        print(
            "Practice needs an interactive terminal. For a saved example, run scopebench handoff quickstart --no-open.",
            file=sys.stderr,
        )
        return 2
    if resume is not None:
        if resume.is_symlink():
            raise ValueError("practice resume directory cannot be a symbolic link")
        _load_practice(validate_run_parent(resume))
        prompt = "Press Enter to resume this personal exercise, or Q to leave: "
    else:
        validate_run_parent(out)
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
    with PracticeSession(out, resume=resume) as session:
        run, recorder = session.run, session.recorder

        print(f"Personal practice saved at {run}")
        interrupted = False
        capture_failed = False
        try:
            if recorder.snapshot()["active"]:
                if input(
                    "An interval was interrupted. Recover only its saved checkpoint and resume? [y/N] "
                ).strip().lower() not in {"y", "yes"}:
                    return 0
                session.dispatch("recover")
            while True:
                state = recorder.snapshot()
                if state["status"] != "in_progress":
                    while True:
                        decision = (
                            input("[R] Repair and recheck this exercise  [F] Finish\nChoose [F]: ")
                            .strip()
                            .lower()
                        )
                        if decision in {"r", "repair", "continue"}:
                            break
                        if decision in {"", "f", "finish", "q", "quit"}:
                            break
                        print(
                            "Choose R to continue reviewing or F to finish. Your exercise is still open."
                        )
                    if decision not in {"r", "repair", "continue"}:
                        break
                    session.dispatch("repair")
                if not _review(session):
                    break
                state = recorder.snapshot()
                if state["status"] == "resolved" and input(
                    "Run the local Python checks on this submitted code? [y/N] "
                ).strip().lower() in {"y", "yes"}:
                    session.dispatch("check", run_checks=True, emit=True)
        except SubmissionCaptureError as error:
            capture_failed = True
            print(
                f"\nYour submission could not be captured. {error}\n"
                "The candidate has not been submitted. Your saved exercise can be resumed."
            )
            print(f"Resume this exercise: {_resume_command(run)}")
        except (KeyboardInterrupt, EOFError):
            if session._invalid:
                print(
                    "\nPractice stopped during an action. Reopen its saved checkpoint to recover.\n"
                    f"Resume this exercise: {_resume_command(run)}"
                )
                return 130
            if session.recovery_required:
                print(
                    "\nPractice stopped before recovery. Your saved checkpoint is unchanged.\n"
                    f"Resume this exercise: {_resume_command(run)}"
                )
                return 130
            interrupted = True
            print("\nPractice stopped. Your draft and earlier submissions are saved.")
        session.dispatch("finish", emit=True)
        return 130 if interrupted else 2 if capture_failed else 0
