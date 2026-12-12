"""Guided checks and actual assessor findings for a saved local recording."""

from __future__ import annotations

import re
import json
import shlex
import sys
import time
from contextvars import ContextVar
from argparse import Namespace
from pathlib import Path
from uuid import uuid4

from .recorder import Recorder, _locked
from .records import derive, operational_actor_ids, parse_session
from .storage import atomic_bundle, atomic_new_json, atomic_replace_json
from .study import IDENTIFIER, file_hash, read_json
from .web import checkpoint_artifact
from .workflow import assessor_packet, now, run_assessment_attempts, run_records


# Each browser worker owns its input/output adapter. Terminal callers use the
# same domain flow with ordinary input, output and monotonic time.
_interaction: ContextVar = ContextVar("assessment_interaction", default=None)


def _say(*values, **options):
    interaction = _interaction.get()
    if interaction is None:
        print(*values, **options)
    else:
        interaction.write(options.get("sep", " ").join(str(v) for v in values))


def _clock():
    interaction = _interaction.get()
    return time.monotonic() if interaction is None else interaction.confirmed_clock()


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
    if derive(parse_session(sessions[0]))["active"]:
        raise ValueError("pause the recorded people before opening checks or assessment")
    context = _submitted_context(assignment_path, directory / "work/session.json")
    return (*context, checks)


def _current(directory: Path, submission_id: str) -> None:
    if _context(directory)[3]["submission_id"] != submission_id:
        raise ValueError("the submitted candidate changed; reopen this flow for the current result")


class _Cancelled(Exception):
    pass


class _Back(Exception):
    pass


def _read(prompt: str, checkpoint=None, choices=None) -> str:
    try:
        interaction = _interaction.get()
        value = (
            input(prompt) if interaction is None else interaction.read(prompt, checkpoint, choices)
        ).strip()
    finally:
        if checkpoint is not None:
            checkpoint()
    if value.lower() == "cancel":
        raise _Cancelled
    if value.lower() == "back":
        raise _Back
    return value


def _required(prompt: str, checkpoint=None) -> str:
    while True:
        value = _read(prompt, checkpoint)
        if value:
            return value
        _say("Supply a finding and its reason, or type cancel to save and leave.")


def _yes(prompt: str, checkpoint=None) -> bool:
    while True:
        value = _read(prompt, checkpoint, choices=["yes", "no"]).lower()
        if value in {"y", "yes", "n", "no", ""}:
            return value in {"y", "yes"}
        _say("Answer yes or no, or type cancel to leave.")


def _publish(directory: Path) -> None:
    from .record import publish_report

    target = publish_report(directory)
    interaction = _interaction.get()
    if interaction is not None:
        interaction.report = target


def _verify(directory: Path) -> int:
    from .cli import _verify as verify

    assignment, session, artifact, submission, _ = _context(directory)
    interaction = _interaction.get()

    def show_code():
        _say(
            f"Captured submission {submission['submission_id']} · SHA-256 {submission['artifact_hash']}"
        )
        _say(artifact.read_text(encoding="utf-8"))
        _say("The local checks execute this captured Python function in a bounded worker.")

    # Both interfaces start the same operational interval before disclosing code.
    # The terminal preflight permits leaving without recording any work.
    if interaction is None and not _yes("Begin recorded verification? [y/N] "):
        return 0
    _say(
        "Choose the actual operator before opening the captured code. This starts their verification timer. Execution still needs a separate explicit decision."
    )
    actor = _required("Your planned operator ID for this verification: ")
    allowed = {
        p.actor_id
        for p in session.participants
        if p.role not in {"assessor", "observer", "measurement_operator"}
    }
    while actor not in allowed:
        _say(
            "Choose an operator from the recorded operational roster: " + ", ".join(sorted(allowed))
        )
        actor = _required("Your planned operator ID for this verification: ")
    _current(directory, submission["submission_id"])
    recorder = Recorder(directory / "work/session.json", assignment)
    recorder.reopen(
        actor,
        "Ordinary verification of the captured candidate",
        expected_revision=len(session.events),
    )
    recorder.start(actor, "verification")
    if interaction is not None:
        interaction.verification = (recorder, actor)
    args = Namespace(
        assignment=directory / "work/assignment.json",
        session=directory / "work/session.json",
        submission=submission["submission_id"],
        allow_code_execution=True,
        out=directory / "run/checks" / f"automatic-{uuid4().hex}.json",
    )
    reviewed = False
    try:
        show_code()
        if not _yes("Run these checks on code you trust here? [y/N] "):
            _say(
                "Checks were not run. Your code-inspection work is retained. The captured submission remains available; continue ordinary review when ready."
            )
            return 0
        result = verify(args)
        _say(
            f"Checks passed {sum(c['passed'] for c in result['checks'])} of {len(result['checks'])}."
        )
        if "policy_checks" in result:
            _say(
                f"Policy checks passed {sum(c['passed'] for c in result['policy_checks'])} of {len(result['policy_checks'])}."
            )
        for detail in result.get("diagnostics", []):
            _say(json.dumps(detail, ensure_ascii=False, indent=2))
        if result["error"]:
            _say(f"Task quality remains unknown. {result['error']}")
        if result["accepted"]:
            ready = _yes("Submit this checked candidate for independent assessment? [y/N] ")
        else:
            _say(
                "This candidate has not passed the task checks. Further repair stays in this assignment. You may instead deliberately send this failure for independent assessment if the protocol permits it."
            )
            ready = _yes("Send this failed or undetermined candidate for assessment anyway? [y/N] ")
        reviewed = True
    finally:
        state = recorder.snapshot()
        if any(active["actor_id"] == actor for active in state["active"]):
            if interaction is not None and interaction.interrupted:
                recorder.recover()
            else:
                recorder.pause(actor)
        if interaction is not None:
            interaction.verification = None
            if not reviewed:
                _publish(directory)
    if ready:
        fingerprint = checkpoint_artifact(directory / "work/assignment.json", assignment)
        if fingerprint != submission["artifact_hash"]:
            raise ValueError(
                "the workspace changed during checking; resume review before submitting"
            )
        _say(
            "Recording ordinary sign-off for the unchanged captured code. This closes the verification work and retains both submission events with the same artifact hash."
        )
        recorder.submit(
            "resolved" if result["accepted"] else "unresolved",
            fingerprint,
            reason="Ordinary sign-off after checking unchanged captured code"
            if result["accepted"]
            else "Operator sent a failed or undetermined candidate for assessment",
        )
        # The operational submission has a new identifier. Check its own captured
        # bytes instead of relabeling the earlier outcome.
        args.submission = recorder.snapshot()["submission_id"]
        args.out = directory / "run/checks" / f"automatic-{uuid4().hex}.json"
        result = verify(args)
    else:
        _say("The assignment is open for further review or repair. Earlier checks are retained.")
    _publish(directory)
    return 3 if result["error"] else 0


def _drafts(directory: Path, actor: str) -> list[tuple[Path, dict]]:
    """Strictly load recovery state before any rewrite; unsupported drafts stay intact."""
    from .assessment_attempts import AssessmentDraft

    drafts = []
    for path in sorted(directory.glob("assessments/*/draft.json")):
        value = read_json(path)
        if (
            not isinstance(value, dict)
            or value.get("schema_version") != "scopebench.handoff.assessment_draft.v1"
        ):
            raise ValueError(
                "unsupported assessment draft; retain it and use its recorded source version"
            )
        AssessmentDraft.model_validate(value)
        if value.get("assessor_id") == actor and value.get("status") != "completed":
            drafts.append((path, value))
    return drafts


def _assessment(directory: Path) -> int:
    # One interactive writer owns recovery state; a lost process releases this
    # operating-system lock without turning its downtime into assessment effort.
    with _locked(directory / "work/assessment-flow", blocking=_interaction.get() is None):
        return _assessment_locked(directory)


def _assessment_locked(directory: Path) -> int:
    from .assessment_attempts import AttemptFinding, parse_assessment_attempt
    from .cli import _assess

    assignment, session, artifact, submission, checks = _context(directory)
    _say("This records an extra study-only acceptance audit of the captured submission.")
    _say(
        "Type cancel to save and leave; back returns to the preceding criterion or leaves a prompt."
    )
    if not _yes("Begin or resume an assessment you will perform yourself? [y/N] "):
        return 0
    actor = _required("Your assessor ID: ")
    while not IDENTIFIER.fullmatch(actor):
        _say("Use letters, digits, dots, dashes or underscores for the assessor ID.")
        actor = _required("Your assessor ID: ")
    all_drafts = _drafts(directory, actor)
    current_binding = {
        "assignment_id": assignment["assignment_id"],
        "session_id": session.session_id,
        "submission_id": submission["submission_id"],
        "artifact_hash": submission["artifact_hash"],
    }
    drafts = [
        (path, value) for path, value in all_drafts if value.get("binding") == current_binding
    ]
    if not drafts and all_drafts:
        _say(
            "An earlier draft is bound to another submission. Its findings and effort are retained."
        )
        choice = _read(
            "Type new to start a separate audit of the current submission, or cancel to leave: "
        ).lower()
        if choice != "new":
            raise ValueError(
                "the submitted candidate changed; the earlier assessment draft cannot be resumed for this submission"
            )
    if len(drafts) > 1:
        raise ValueError("multiple assessor drafts need explicit inspection before continuation")
    if drafts:
        draft_path, draft = drafts[0]
        packet_dir = draft_path.parent
        packet = read_json(packet_dir / "packet.json")
        if draft.get("binding") != {
            "assignment_id": assignment["assignment_id"],
            "session_id": session.session_id,
            "submission_id": submission["submission_id"],
            "artifact_hash": submission["artifact_hash"],
        }:
            raise ValueError(
                "the submitted candidate changed; this assessment draft is bound to its earlier submission"
            )
        if (
            not isinstance(packet, dict)
            or packet.get("submission_id") != submission["submission_id"]
            or packet.get("artifact_hash") != submission["artifact_hash"]
            or not isinstance(draft.get("findings"), dict)
            or not isinstance(draft.get("segments"), list)
        ):
            raise ValueError("assessment draft and captured packet disagree")
        if draft["attempt_id"] != packet_dir.name or draft["packet_hash"] != file_hash(
            packet_dir / "packet.json"
        ):
            raise ValueError("assessment recovery state or captured packet changed")
        if file_hash(packet_dir / "submitted_solution.py") != submission["artifact_hash"]:
            raise ValueError("the assessment draft captured artifact changed")
        if (
            not isinstance(draft["independence_declared"], bool)
            or draft["status"] not in {"active", "paused"}
            or not isinstance(draft["finding_files"], dict)
            or set(draft["finding_files"]) != set(draft["findings"])
        ):
            raise ValueError("invalid assessment draft state")
        expected = {c["criterion_id"] for c in packet["criteria"]}
        if not set(draft["findings"]) <= expected:
            raise ValueError("assessment draft findings differ from the captured criteria")
        for criterion_id, filename in draft["finding_files"].items():
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("invalid assessment finding recovery path")
            path = packet_dir / filename
            if path.is_symlink() or read_json(path) != draft["findings"][criterion_id]:
                raise ValueError("assessment finding file differs from its saved draft")
        # A finding file is the durable receipt for an answered criterion. If
        # its publication preceded a lost draft update, reconcile the numbered
        # revision instead of making the assessor repeat completed work.
        recovered_findings = False
        for index, criterion in enumerate(packet["criteria"], 1):
            revisions = []
            for path in packet_dir.glob(f"finding-{index}*.json"):
                match = re.fullmatch(rf"finding-{index}(?:-(\d+))?\.json", path.name)
                if match is None:
                    continue
                if path.is_symlink():
                    raise ValueError("assessment finding recovery cannot follow symlinks")
                value = read_json(path)
                finding = AttemptFinding.model_validate(value)
                if finding.criterion_id != criterion["criterion_id"]:
                    raise ValueError("assessment finding revision belongs to another criterion")
                revisions.append((int(match[1] or 1), path.name, value))
            if revisions:
                _, filename, value = max(revisions)
                if draft["finding_files"].get(criterion["criterion_id"]) != filename:
                    draft["findings"][criterion["criterion_id"]] = value
                    draft["finding_files"][criterion["criterion_id"]] = filename
                    recovered_findings = True
        if recovered_findings:
            atomic_replace_json(draft_path, draft)
        _say(f"Continuing assessment {draft['attempt_id']} for {submission['submission_id']}.")
    else:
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
            _say("Your earlier judgments for this captured submission are retained.")
            for row in previous:
                _say(f"{row['record_id']} accepted={row['accepted']}")
            while True:
                supersedes = (
                    _read("Earlier record ID to correct, or Enter to add a separate judgment: ")
                    or None
                )
                if supersedes is None or supersedes in {row["record_id"] for row in previous}:
                    break
                _say("Choose one of your earlier judgments for this exact submission.")
            if supersedes is not None:
                supersession_reason = _required("Why is that earlier judgment being corrected? ")
        attempt_id = uuid4().hex
        packet_dir = directory / "assessments" / attempt_id
        packet = assessor_packet(
            assignment, session, artifact, packet_dir, submission_id=submission["submission_id"]
        )
        draft_path = packet_dir / "draft.json"
        draft = {
            "schema_version": "scopebench.handoff.assessment_draft.v1",
            "attempt_id": attempt_id,
            "binding": {
                "assignment_id": assignment["assignment_id"],
                "session_id": session.session_id,
                "submission_id": submission["submission_id"],
                "artifact_hash": submission["artifact_hash"],
            },
            "assessor_id": actor,
            "independence_declared": independent,
            "supersedes": supersedes,
            "supersession_reason": supersession_reason,
            "findings": {},
            "finding_files": {},
            "packet_hash": file_hash(packet_dir / "packet.json"),
            "segments": [],
            "active_segment": None,
            "status": "paused",
            "accepted": None,
            "material_errors": None,
            "rationale": None,
            "revisit": None,
        }
        atomic_new_json(draft_path, draft)

    def save():
        atomic_replace_json(draft_path, draft)

    def receipt(segment: dict, status: str, *, unknown=False, judgment=None) -> dict:
        value = {
            "schema_version": "scopebench.handoff.assessment_attempt.v2"
            if segment.get("checkpoint_at") is not None
            else "scopebench.handoff.assessment_attempt.v1",
            "record_id": segment["record_id"],
            "attempt_id": draft["attempt_id"],
            "segment_index": segment["segment_index"],
            "assignment_id": assignment["assignment_id"],
            "session_id": session.session_id,
            "submission_id": submission["submission_id"],
            "case_id": assignment["case_id"],
            "case_hash": assignment["case_hash"],
            "study_hash": assignment["study_hash"],
            "artifact_hash": submission["artifact_hash"],
            "assessor_id": actor,
            "independence_declared": draft["independence_declared"],
            "session_evidence_kind": session.evidence_kind,
            "status": status,
            "criteria": list(draft["findings"].values()),
            "assessment_seconds_lower_bound": segment["seconds_lower_bound"],
            "time_unknown": unknown,
            "timing_source": "attempt_elapsed",
            "judgment_record_id": judgment,
            "recorded_at": segment["recorded_at"],
        }
        if segment.get("checkpoint_at") is not None:
            value["interval_ended_at"] = segment["checkpoint_at"]
        parse_assessment_attempt(value)
        return value

    def close_segment(status: str, *, unknown=False):
        segment = draft["active_segment"]
        if segment is None:
            return
        value = receipt(segment, status, unknown=unknown)
        target = directory / "run/assessment-attempts" / (segment["record_id"] + ".json")
        if target.exists():
            existing = read_json(target)
            parse_assessment_attempt(existing)
            # Publication may have succeeded before updating recovery state.
            # Retain that receipt's known/unknown declaration exactly.
            comparison = dict(value)
            comparison["time_unknown"] = existing["time_unknown"]
            comparison["status"] = existing["status"]
            if existing != comparison:
                raise ValueError("assessment segment conflicts with its retained receipt")
        else:
            atomic_new_json(target, value)
        if segment["record_id"] not in draft["segments"]:
            draft["segments"].append(segment["record_id"])
        draft["active_segment"] = None
        draft["status"] = "paused"
        save()

    # A committed pair survives a failure to update its recovery draft.
    active = draft["active_segment"]
    if active is not None:
        committed = directory / "run/assessment-attempts" / active["record_id"]
        if committed.exists():
            value = read_json(committed / "attempt.json")
            parse_assessment_attempt(value)
            if value["attempt_id"] != draft["attempt_id"] or value["status"] != "completed":
                raise ValueError("assessment draft conflicts with its published attempt")
            if active["record_id"] not in draft["segments"]:
                draft["segments"].append(active["record_id"])
            draft["status"] = "completed"
            draft["active_segment"] = None
            save()
            _publish(directory)
            return 0
        # No wall-clock gap is charged after a lost process. Last checkpoint is
        # a lower bound and the unobserved part of that segment remains unknown.
        close_segment("interrupted", unknown=True)
        _say(
            "Recovered the last timed checkpoint. Unobserved time remains unknown; downtime is excluded."
        )

    _say(f"\n{packet['title']}\n{packet['task']}\n")
    _say((packet_dir / "submitted_solution.py").read_text(encoding="utf-8"))
    _say(f"Captured code, criteria and draft are saved at {packet_dir}")
    if packet.get("clarifications"):
        _say(
            "Recorded clarification evidence. Labels hide participant IDs. Text can still contain identifying details. This is a recording, not authenticated owner authority."
        )
        for row in packet["clarifications"]:
            _say(json.dumps(row, ensure_ascii=False, indent=2))
    else:
        _say(
            "No clarification evidence is recorded before this submission. Mark any criterion requiring that evidence unknown when it cannot be established."
        )
    for finding in draft["findings"].values():
        _say(
            f"Saved finding {finding['criterion_id']}: {finding['satisfied']} · {finding['rationale']}"
        )
    segment_started_at = now()
    # Browser checkpoints use the last confirmed contact. The segment begins
    # now, so a previous contact cannot charge setup work before this start.
    started = time.monotonic()
    draft["active_segment"] = {
        "record_id": uuid4().hex,
        "segment_index": len(draft["segments"]) + 1,
        "seconds_lower_bound": 0.0,
        "recorded_at": segment_started_at,
        "checkpoint_at": segment_started_at,
    }
    draft["status"] = "active"
    save()

    def checkpoint():
        if draft["active_segment"] is None:
            return
        draft["active_segment"]["seconds_lower_bound"] = max(0.0, _clock() - started)
        draft["active_segment"]["checkpoint_at"] = now()
        save()

    def find(criterion: dict, index: int):
        _say(f"\n{criterion['requirement']}")
        interaction = _interaction.get()
        if interaction is not None:
            while True:
                raw = interaction.read(
                    "Criterion satisfied? [yes/no/unknown] ",
                    checkpoint,
                    choices=["yes", "no", "unknown"],
                    kind="finding",
                    progress={"current": index + 1, "total": len(packet["criteria"])},
                ).strip()
                checkpoint()
                if raw.lower() == "cancel":
                    raise _Cancelled
                if raw.lower() == "back":
                    raise _Back
                try:
                    response = json.loads(raw)
                    answer, rationale = response["choice"], response["rationale"].strip()
                    if answer in {"yes", "no", "unknown"} and rationale:
                        break
                except (ValueError, KeyError, TypeError, AttributeError):
                    pass
                _say("Choose a finding and supply its supporting reason together.")
        else:
            while True:
                answer = _read(
                    "Criterion satisfied? [yes/no/unknown] ",
                    checkpoint,
                    choices=["yes", "no", "unknown"],
                ).lower()
                if answer in {"yes", "no", "unknown"}:
                    break
                _say("Choose yes, no or unknown for this criterion.")
            rationale = _required("Your finding and supporting reason: ", checkpoint)
        value = {
            "criterion_id": criterion["criterion_id"],
            "satisfied": {"yes": True, "no": False, "unknown": None}[answer],
            "rationale": rationale,
        }
        draft["findings"][criterion["criterion_id"]] = value
        target = packet_dir / f"finding-{index + 1}.json"
        revision = 1
        while target.exists():
            revision += 1
            target = packet_dir / f"finding-{index + 1}-{revision}.json"
        atomic_new_json(target, value)
        draft["finding_files"][criterion["criterion_id"]] = target.name
        checkpoint()
        _say(f"Saved finding: {answer} · {rationale}")

    try:
        index = 0
        force = False
        while index < len(packet["criteria"]):
            criterion = packet["criteria"][index]
            prior = draft["findings"].get(criterion["criterion_id"])
            if draft["revisit"] == criterion["criterion_id"]:
                force = True
                draft["revisit"] = None
            if not force and prior is not None and prior["satisfied"] is not None:
                index += 1
                continue
            try:
                find(criterion, index)
            except _Back:
                index = max(0, index - 1)
                force = True
                continue
            force = False
            index += 1
        criteria = [draft["findings"][c["criterion_id"]] for c in packet["criteria"]]
        if any(row["satisfied"] is None for row in criteria):
            _say(
                "The assessment remains unfinished. Resume this draft to complete the unknown findings."
            )
            incomplete = packet_dir / "incomplete-findings.json"
            if not incomplete.exists():
                atomic_new_json(incomplete, criteria)
            checkpoint()
            close_segment("incomplete")
            _publish(directory)
            return 0
        interaction = _interaction.get()
        if interaction is not None:
            interaction.review = [
                {"requirement": c["requirement"], **draft["findings"][c["criterion_id"]]}
                for c in packet["criteria"]
            ]
        while draft["accepted"] is None:
            accepted = _yes(
                "Do you accept this submitted result for its stated task? [y/N] ", checkpoint
            )
            if accepted and not all(row["satisfied"] for row in criteria):
                _say(
                    "An accepted result requires every criterion to be satisfied. Type back to revise a finding."
                )
                continue
            draft["accepted"] = accepted
            save()
        while draft["material_errors"] is None:
            material = _required(
                "Number of material errors you found (including zero): ", checkpoint
            )
            if not material.isascii() or not material.isdecimal() or len(material) > 8:
                _say("Material errors must be a nonnegative integer.")
                continue
            if draft["accepted"] and int(material):
                _say("Acceptance requires zero material errors.")
                continue
            if int(material) and all(row["satisfied"] for row in criteria):
                _say(
                    "Material errors require a corresponding unsatisfied criterion; type back to revise."
                )
                continue
            draft["material_errors"] = int(material)
            save()
        if draft["rationale"] is None:
            draft["rationale"] = _required("Overall judgment and rationale: ", checkpoint)
            save()
        checkpoint()
        judgment_id = uuid4().hex
        completed = receipt(draft["active_segment"], "completed", judgment=judgment_id)
        findings = packet_dir / ("findings-" + completed["record_id"] + ".json")
        atomic_new_json(findings, criteria)
        args = Namespace(
            assignment=directory / "work/assignment.json",
            session=directory / "work/session.json",
            submission=submission["submission_id"],
            assessor=actor,
            independent=draft["independence_declared"],
            criteria=findings,
            accepted=draft["accepted"],
            material_errors=draft["material_errors"],
            rationale=draft["rationale"],
            assessment_seconds=None,
            assessment_attempt_id=draft["attempt_id"],
            record_id=judgment_id,
            assessment_attempts=run_assessment_attempts(directory / "run") + [completed],
            prior_outcomes=checks,
            require_current_submission=True,
            session_lock_held=True,
            supersedes=draft["supersedes"],
            supersession_reason=draft["supersession_reason"],
            adjudicates=[],
        )
        target = directory / "run/assessment-attempts" / completed["record_id"]

        def build(stage):
            args.out = stage / "judgment.json"
            _assess(args)
            atomic_new_json(stage / "attempt.json", completed)

        with _locked(directory / "work/session.json"):
            _current(directory, submission["submission_id"])
            _, _, args.prior_outcomes = run_records(directory / "run")
            args.assessment_attempts = run_assessment_attempts(directory / "run") + [completed]
            atomic_bundle(target, build)
        draft["segments"].append(completed["record_id"])
        draft["active_segment"] = None
        draft["status"] = "completed"
        save()
        _say(
            f"Your judgment: {'accepted' if draft['accepted'] else 'rejected'} · {draft['material_errors']} material errors. {draft['rationale']}"
        )
        _say(f"Assessment saved at {target}")
        _publish(directory)
        return 0
    except (KeyboardInterrupt, EOFError):
        checkpoint()
        interaction = _interaction.get()
        close_segment("interrupted", unknown=interaction is not None and interaction.interrupted)
        _publish(directory)
        raise
    except (_Cancelled, _Back) as exc:
        if isinstance(exc, _Back):
            draft["revisit"] = packet["criteria"][-1]["criterion_id"]
            draft["accepted"] = draft["material_errors"] = draft["rationale"] = None
        checkpoint()
        close_segment("cancelled")
        _publish(directory)
        _say(
            "Assessment paused. Findings and timed work are retained; relaunch to resume this exact draft."
        )
        return 0
    except ValueError:
        checkpoint()
        close_segment(
            "stale" if _submission_changed(directory, submission["submission_id"]) else "incomplete"
        )
        raise


def _submission_changed(directory: Path, submission_id: str) -> bool:
    try:
        _current(directory, submission_id)
        return False
    except ValueError:
        return True


def follow_up(directory: Path, *, action: str = "choose") -> int:
    """Follow the actual saved state without inferring a verdict or identity."""
    directory = directory.expanduser().resolve()
    if action == "choose":
        _, sessions, _ = run_records(directory / "run")
        state = derive(parse_session(sessions[0])) if sessions else None
        if state is None or state["status"] == "in_progress" or state["active"]:
            _say("The recorded assignment still needs review or explicit timer recovery.")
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
            _say(f"Resume the same recording with {resume}")
            return 0
    _context(directory)
    _say(f"Saved recording {directory}")
    try:
        if action == "choose":
            while True:
                value = _read(
                    "[V] Run ordinary verification  [A] Record an assessor audit  [Enter] Leave: "
                ).lower()
                action = {"v": "verify", "a": "assess", "": "leave"}.get(value, value)
                if action in {"verify", "assess", "leave"}:
                    break
                _say("Choose verification, assessment or leave.")
        if action == "verify":
            return _verify(directory)
        if action == "assess":
            return _assessment(directory)
        if action == "leave":
            return 0
        raise ValueError("choose verification, assessment or leave")
    except (_Cancelled, _Back):
        _say("Follow-up cancelled. Existing recording and drafts are retained.")
        return 0
    except (KeyboardInterrupt, EOFError):
        _say("\nFollow-up stopped. Existing recording and completed results are retained.")
        return 130
