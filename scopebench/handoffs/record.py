"""Prepare, resume and finish a planned local review without replacing evidence."""

from __future__ import annotations

import asyncio
import re
import os
import shlex
import shutil
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import uvicorn

from .pilot import METRIC_DEFINITIONS, pilot_metadata, pilot_missing_decisions
from .quickstart import open_local
from .recorder import Recorder, _locked
from .records import Participant, WorkRequirement
from .storage import atomic_new_bytes, atomic_new_json, atomic_replace_json, validate_run_parent
from .study import IDENTIFIER, load_study, participant_view, prepare_assignment, read_json
from .web import create_app
from .workflow import (
    collection_receipt,
    initialize_run,
    load_run,
    run_assessment_attempts,
    run_records,
    run_status,
    provenance,
)

WORK_PLAN_FIELDS = {"participants", "work_scope_declared", "work_requirements"}
PLAN_SELECTION_SCHEMA = "scopebench.record.selection.v1"


def _selection(value: Any) -> dict:
    fields = {"schema_version", "study_id", "study_hash", "case_id", "condition_id", "reviewer_id"}
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or value["schema_version"] != PLAN_SELECTION_SCHEMA
    ):
        raise ValueError("unsupported recording selection; keep the original plan")
    if any(
        not isinstance(value[k], str) or not IDENTIFIER.fullmatch(value[k])
        for k in fields - {"schema_version", "study_hash"}
    ):
        raise ValueError("recording selection needs valid study, task, handoff and reviewer IDs")
    if not isinstance(value["study_hash"], str) or not re.fullmatch(
        r"[a-f0-9]{64}", value["study_hash"]
    ):
        raise ValueError("recording selection needs its exact frozen study hash")
    return value


def _validate_launch(plan: dict, study: dict, case: str, condition: str, actor: str) -> None:
    selection = plan.get("selection")
    if selection is not None:
        expected = {
            "schema_version": PLAN_SELECTION_SCHEMA,
            "study_id": study["study_id"],
            "study_hash": study["study_hash"],
            "case_id": case,
            "condition_id": condition,
            "reviewer_id": actor,
        }
        if selection != expected:
            raise ValueError(
                "the selected study, task, handoff or reviewer differs from the reviewed plan; save a new plan version"
            )
    pilot = plan.get("pilot", {})
    source = pilot.get("source_commit")
    if source:
        if selection is None:
            raise ValueError(
                "this legacy plan has no bound allocation; reopen it in the planner and export a reviewed version before new collection"
            )
        actual = provenance()
        if source.lower() != actual["source_commit"] or actual["source_dirty"] is not False:
            raise ValueError(
                "the reviewed source revision differs or has local changes; review the current source and save a new plan before recording"
            )
    if case == "retry_policy":
        keys = {(r["actor_id"], r["activity"]) for r in plan["work_requirements"]}
        owners = {
            p["actor_id"]
            for p in plan["participants"]
            if p["role"] == "respondent" and p["actor_id"] != actor
        }
        if (actor, "clarification") not in keys or not any((o, "response") in keys for o in owners):
            raise ValueError(
                "the missing-policy task requires the reviewer to ask and a separate policy owner to answer"
            )


def serve_review(
    assignment: Path,
    session: Path | None = None,
    respondent: str | None = None,
    *,
    port: int = 0,
    open_browser: bool = False,
    recording_directory: Path | None = None,
    report_directory: Path | None = None,
) -> Recorder:
    # A session's page ownership is process-local. Hold a separate OS lease for
    # the complete server lifetime so two resume commands cannot each mint a
    # writable console. The ordinary session lock remains available for checks.
    session_file = (session or assignment.resolve().parent / "session.json").resolve()
    lease_file = session_file.with_name(session_file.name + ".browser")
    with (
        _locked(lease_file, blocking=False),
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener,
    ):
        listener.bind(("127.0.0.1", port))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        app = create_app(
            assignment,
            session,
            respondent,
            recording_context=_recording_context(recording_directory, report_directory)
            if recording_directory
            else None,
        )

        class ReviewServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    if recording_directory is not None:
                        atomic_replace_json(
                            recording_directory / "active-console.json",
                            {
                                "schema_version": "scopebench.console.v1",
                                "url": url,
                                "pid": os.getpid(),
                            },
                        )
                        print(f"Recording directory: {recording_directory}", flush=True)
                    print(f"Open your review at {url}", flush=True)
                    if open_browser and not await asyncio.to_thread(open_local, url):
                        print("Open the address above in your browser.", flush=True)

        config = uvicorn.Config(app, access_log=False, log_level="warning")
        try:
            ReviewServer(config).run(sockets=[listener])
        except KeyboardInterrupt:
            pass
        finally:
            if recording_directory is not None:
                (recording_directory / "active-console.json").unlink(missing_ok=True)
        return cast(Recorder, app.state.recorder)


def _command(*arguments: str) -> str:
    return shlex.join([sys.executable, "-m", "scopebench.cli", "handoff", *arguments])


def _recording_context(directory: Path, report_directory: Path | None = None) -> dict:
    directory = directory.expanduser().resolve()
    report_directory = report_directory or directory / "report"
    return {
        "recording_directory": str(directory),
        "report_directory": str(report_directory),
        "next_commands": {
            "finish": _command("finish", str(directory), "--browser"),
            "resume": _command("record", "--resume", str(directory)),
            "assess": _command("guided-assess", str(directory), "--browser"),
            "summary": _command("summary", str(report_directory), "--run", str(directory / "run")),
        },
        "lifecycle": "Use Continue to checks or Save and open result below. Submission keeps this server running and does not establish acceptance. Pause every person before moving to another tool. Keep the launcher terminal open while using the workspaces. Ctrl-C remains a recovery route and publishes a readable snapshot. All earlier evidence and snapshots are retained.",
    }


def _next_steps(directory: Path) -> str:
    cli = _command()
    files = "--assignment work/assignment.json --session work/session.json"
    return f"""# Continue this local review

Resume this same recording with:

```sh
{_command("record", "--resume", str(directory))}
```

Run the guided verification or assessment flow with:

```sh
{_command("finish", str(directory), "--browser")}
```

For the explicit evidence commands, first change directory:

```sh
cd {shlex.quote(str(directory))}
{cli} status run
{cli} assessor-packet {files} --out assessor
{cli} verify {files} --allow-code-execution --out run/checks/automated.json
{cli} report --run run --out updated-report
{cli} replay updated-report
```

An actual assessor supplies the criterion findings, identity and judgment. Use
`{cli} assess --help` for the explicit assessment options, and save assessments
in `run/checks/`. Choose a fresh name for each later snapshot or check record.
Keep this recording local unless everyone involved has agreed to share it.
"""


def _work_plan(value: Any, actor: str) -> dict:
    if (
        not isinstance(value, dict)
        or not WORK_PLAN_FIELDS <= set(value)
        or set(value) - WORK_PLAN_FIELDS - {"pilot", "selection"}
    ):
        raise ValueError(
            "work plan needs participants, work_scope_declared and work_requirements, with optional pilot metadata"
        )
    if "selection" in value:
        selection = _selection(value["selection"])
        if selection["reviewer_id"] != actor:
            raise ValueError("the reviewer differs from the bound plan")
    if "pilot" in value:
        pilot_metadata(value["pilot"])
    if type(value["work_scope_declared"]) is not bool:
        raise ValueError("work_scope_declared must be a boolean")
    people = value["participants"]
    requirements = value["work_requirements"]
    if (
        not isinstance(people, list)
        or not people
        or not isinstance(requirements, list)
        or not requirements
    ):
        raise ValueError("the work plan needs actual participants and required work stages")
    participants = [Participant.model_validate(person).model_dump() for person in people]
    stages = [WorkRequirement.model_validate(stage).model_dump() for stage in requirements]
    ids = [person["actor_id"] for person in participants]
    keys = [(stage["actor_id"], stage["activity"]) for stage in stages]
    if len(set(ids)) != len(ids) or actor not in ids:
        raise ValueError("the participant roster must be unique and include the assigned reviewer")
    if len(set(keys)) != len(keys) or any(person not in ids for person, _ in keys):
        raise ValueError("work stages must be unique and refer to planned participants")
    operational = {actor} | {
        person["actor_id"]
        for person in participants
        if person["role"] not in {"assessor", "observer", "measurement_operator"}
    }
    if value["work_scope_declared"] and not operational <= {person for person, _ in keys}:
        raise ValueError("declared work scope needs stages for every operational participant")
    return {
        "participants": participants,
        "work_scope_declared": value["work_scope_declared"],
        "work_requirements": stages,
        **({"pilot": value["pilot"]} if "pilot" in value else {}),
        **({"selection": value["selection"]} if "selection" in value else {}),
    }


def _show_plan(plan: dict) -> list[str]:
    print("Planned operational work:")
    for person in plan["participants"]:
        activities = [
            stage["activity"]
            for stage in plan["work_requirements"]
            if stage["actor_id"] == person["actor_id"]
        ]
        print(
            f"  {person['actor_id']} ({person['role']}): {', '.join(activities) or 'stages not entered'}"
        )
    missing = pilot_missing_decisions(plan.get("pilot"))
    if not plan["work_scope_declared"]:
        missing.insert(0, "work_scope_declared")
    if missing:
        print("Exploratory recording: pilot decisions still missing or unknown:")
        for field in missing:
            print(f"  {field}")
    else:
        print(
            "Pilot method fields supplied. Actual permission, practitioner review and independence remain human declarations."
        )
    for name, definition in METRIC_DEFINITIONS.items():
        print(f"  {name.title()} tolerance: {definition}")
    print("Filled fields do not authenticate consent, permission, review or identity.")
    return missing


def _guided_plan(actor: str, draft: Path | None = None, context: dict | None = None) -> dict | None:
    state: dict[str, Any] = {
        "schema_version": "scopebench.record.plan-draft.v1",
        "actor_id": actor,
        "context": context or {},
        "participants": [{"actor_id": actor, "role": "reviewer"}],
        "work_requirements": [],
        "work_scope_declared": False,
        "step": "stages",
        "pending_id": None,
    }
    if draft is not None and (draft.parent.is_symlink() or draft.is_symlink()):
        raise ValueError("unfinished plans must stay in a private local directory")
    if draft is not None and draft.exists():
        saved = read_json(draft)
        if (
            not isinstance(saved, dict)
            or set(saved) != set(state)
            or saved["schema_version"] != state["schema_version"]
            or saved["actor_id"] != actor
            or saved["context"] != state["context"]
        ):
            raise ValueError("unfinished plan does not match this reviewer and selected task")
        if saved["step"] not in {"stages", "participant", "role", "scope", "review"}:
            raise ValueError("unfinished plan has an invalid step")
        people = [
            Participant.model_validate(person).model_dump() for person in saved["participants"]
        ]
        ids = [person["actor_id"] for person in people]
        if not people or ids[0] != actor or len(set(ids)) != len(ids):
            raise ValueError("unfinished plan has an invalid roster")
        stages = [
            WorkRequirement.model_validate(stage).model_dump()
            for stage in saved["work_requirements"]
        ]
        keys = [(stage["actor_id"], stage["activity"]) for stage in stages]
        if (
            len(set(keys)) != len(keys)
            or any(person not in ids for person, _ in keys)
            or type(saved["work_scope_declared"]) is not bool
        ):
            raise ValueError("unfinished plan has invalid stages or scope")
        if saved["pending_id"] is not None and (
            not isinstance(saved["pending_id"], str)
            or not IDENTIFIER.fullmatch(saved["pending_id"])
            or saved["pending_id"] in ids
        ):
            raise ValueError("unfinished plan has an invalid pending participant")
        if saved["step"] == "role" and saved["pending_id"] is None:
            raise ValueError("unfinished plan needs its pending participant")
        if input(f"Resume private unfinished plan at {draft}? [Y/n] ").strip().lower() not in {
            "n",
            "no",
        }:
            state = saved

    def save() -> None:
        if draft is not None:
            if draft.parent.is_symlink() or draft.is_symlink():
                raise ValueError("unfinished plans must stay in a private local directory")
            draft.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            draft.parent.chmod(0o700)
            atomic_replace_json(draft, state)

    save()
    print(
        "Operational stages: preparation, review, verification, clarification, response, repair, recheck."
    )
    print(
        "Use back to correct the previous entry or save to leave an unfinished private plan without collecting data."
    )
    while True:
        people = state["participants"]
        stages = state["work_requirements"]
        current = people[-1]["actor_id"]
        step = state["step"]
        try:
            if step == "stages":
                answer = input(f"Required stages for {current}, comma-separated [review]: ").strip()
            elif step == "participant":
                answer = input("Another actual participant ID (Enter when finished): ").strip()
            elif step == "role":
                answer = input(
                    f"Role for {state['pending_id']} (e.g. preparer or respondent): "
                ).strip()
            elif step == "scope":
                _show_plan(state)
                answer = input(
                    "Does this cover every operational person and required stage? [y/N/back/save] "
                ).strip()
            else:
                plan = _work_plan({key: state[key] for key in WORK_PLAN_FIELDS}, actor)
                missing = _show_plan(plan)
                label = (
                    "exploratory recording with unknown pilot decisions"
                    if missing
                    else "recording with the supplied plan"
                )
                answer = input(f"Start {label}? [start/back/save] ").strip()
        except (EOFError, KeyboardInterrupt):
            save()
            print(f"\nUnfinished plan saved at {draft}. No recording started.")
            return None
        if answer.lower() == "save":
            save()
            print(f"Unfinished plan saved at {draft}. No recording started.")
            return None
        if answer.lower() == "back":
            if step == "stages" and len(people) > 1:
                removed = people.pop()["actor_id"]
                state["work_requirements"] = [
                    stage for stage in stages if stage["actor_id"] != removed
                ]
            elif step == "role":
                state["pending_id"] = None
                state["step"] = "participant"
            elif step in {"scope", "review"}:
                state["step"] = "participant" if step == "scope" else "scope"
            else:
                state["step"] = "stages"
            save()
            continue
        try:
            if step == "stages":
                selected = (answer or "review").split(",")
                entered = [
                    WorkRequirement.model_validate(
                        {"actor_id": current, "activity": stage.strip()}
                    ).model_dump()
                    for stage in selected
                ]
                if len({stage["activity"] for stage in entered}) != len(entered):
                    raise ValueError("enter each required stage only once")
                state["work_requirements"] = [
                    stage for stage in stages if stage["actor_id"] != current
                ] + entered
                state["step"] = "participant"
            elif step == "participant":
                if not answer:
                    state["step"] = "scope"
                else:
                    if not IDENTIFIER.fullmatch(answer) or answer in {
                        person["actor_id"] for person in people
                    }:
                        raise ValueError(
                            "choose a unique participant ID of 1–96 letters, digits, dots, dashes or underscores"
                        )
                    state["pending_id"] = answer
                    state["step"] = "role"
            elif step == "role":
                person = Participant.model_validate(
                    {"actor_id": state["pending_id"], "role": answer}
                ).model_dump()
                people.append(person)
                state["pending_id"] = None
                state["step"] = "stages"
            elif step == "scope":
                if answer.lower() not in {"y", "yes", "n", "no", ""}:
                    raise ValueError("answer yes or no, back or save")
                state["work_scope_declared"] = answer.lower() in {"y", "yes"}
                state["step"] = "review"
            else:
                if answer.lower() != "start":
                    raise ValueError("choose start, back or save")
                if draft is not None:
                    draft.unlink(missing_ok=True)
                    try:
                        draft.parent.rmdir()
                    except OSError:
                        pass
                return plan
        except ValueError as exc:
            print(f"Please correct this entry: {exc}")
            continue
        save()


def _new_recording(
    out: Path,
    study: Path | None,
    case_id: str | None,
    condition_id: str | None,
    plan: Path | None,
    *,
    confirmed_plan: bool = False,
) -> Path | None:
    work_plan: dict | None = None
    supplied = read_json(plan) if plan is not None else None
    selection = (
        _selection(supplied["selection"])
        if isinstance(supplied, dict) and "selection" in supplied
        else None
    )
    if (
        study is None
        and selection is not None
        and selection["study_id"] == "software_handoff_pilot_v2"
    ):
        from .study import default_study_dir

        study = default_study_dir().with_name("software_handoff_pilot_v2")
    selected_study = load_study(study)
    selected_case = case_id or (selection["case_id"] if selection else "pagination_offset")
    selected_condition = condition_id or (selection["condition_id"] if selection else "ordinary")
    if confirmed_plan and selection is None:
        raise ValueError("a confirmed launch requires a reviewed plan with its bound allocation")
    if selection:
        work_plan = _work_plan(supplied, selection["reviewer_id"])
        _validate_launch(
            work_plan, selected_study, selected_case, selected_condition, selection["reviewer_id"]
        )
    participant_view(selected_study, selected_case, selected_condition)
    print("Record the assigned software review.")
    print("The recorder saves your chosen ID, work intervals, notes and submitted code locally.")
    try:
        if not confirmed_plan and input(
            "Record your own review on this computer? [y/N] "
        ).strip().lower() not in {
            "y",
            "yes",
        }:
            print("Recording cancelled.")
            return None
        while True:
            if selection:
                actor = selection["reviewer_id"]
                print(f"Using the reviewed assignment for {actor}.")
                break
            actor = input("Choose your reviewer ID (e.g. r17, leave blank to cancel): ").strip()
            if not actor:
                print("Recording cancelled.")
                return None
            if IDENTIFIER.fullmatch(actor):
                break
            print("Choose a reviewer ID of 1–96 letters, digits, dots, dashes or underscores.")
        work_plan = _work_plan(supplied, actor) if supplied is not None else None
        if (
            plan is None
            and sys.stdin.isatty()
            and input("Set up the actual people and stages now? [y/N] ").strip().lower()
            in {"y", "yes"}
        ):
            work_plan = _guided_plan(
                actor,
                validate_run_parent(out) / ".scopebench-plan-drafts" / f"{actor}.json",
                {
                    "study_id": selected_study["study_id"],
                    "case_id": selected_case,
                    "condition_id": selected_condition,
                },
            )
            if work_plan is None:
                return None
    except (EOFError, KeyboardInterrupt):
        print("\nRecording cancelled.")
        return None
    if work_plan is None:
        print(
            "Exploratory recording: work scope and pilot method are undeclared. Total team effort will remain unknown."
        )
    else:
        _validate_launch(work_plan, selected_study, selected_case, selected_condition, actor)
        _show_plan(work_plan)
    if selected_case == "retry_policy" and work_plan is None:
        raise ValueError("plan the reviewer and a separate policy owner before recording this task")
    parent = validate_run_parent(out)
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="review-", dir=parent))
    try:
        prepare_assignment(
            selected_study["study_dir"],
            selected_case,
            selected_condition,
            actor,
            directory / "work",
            **({key: work_plan[key] for key in WORK_PLAN_FIELDS} if work_plan else {}),
        )
        local_plan = directory / "local-plan.json"
        atomic_new_json(
            local_plan,
            {
                "purpose": "local review recording",
                "local_recording_requested_by": actor,
                **(work_plan or {}),
            },
        )
        initialize_run([directory / "work/assignment.json"], directory / "run", local_plan)
        atomic_new_bytes(directory / "NEXT_STEPS.md", _next_steps(directory).encode("utf-8"))
    except BaseException:
        shutil.rmtree(directory)
        raise
    return directory


def _resume_recording(
    directory: Path,
    study: Path | None,
    case_id: str | None,
    condition_id: str | None,
    plan: Path | None,
) -> Path:
    directory = directory.expanduser().resolve()
    run = load_run(directory / "run")
    assignments, _, _ = run_records(directory / "run")
    if len(assignments) != 1:
        raise ValueError("this recording onramp needs its original single assignment")
    assignment = assignments[0]
    location = run["assignment_locations"][assignment["assignment_id"]]
    if Path(location).resolve() != directory / "work/assignment.json":
        raise ValueError("the recording location does not match its sealed workspace")
    for requested, field in ((case_id, "case_id"), (condition_id, "condition_id")):
        if requested is not None and requested != assignment[field]:
            raise ValueError(f"resume {field} differs from the original recording")
    if (
        study is not None
        and study.expanduser().resolve() != Path(assignment["study_dir"]).resolve()
    ):
        raise ValueError("resume study differs from the original recording")
    if plan is not None:
        requested_plan = _work_plan(read_json(plan), assignment["participant_id"])
        original_plan = {field: assignment[field] for field in WORK_PLAN_FIELDS}
        requested_work = {field: requested_plan[field] for field in WORK_PLAN_FIELDS}
        original_metadata = (run["plan"] or {}).get("pilot")
        if (
            requested_work != original_plan
            or requested_plan.get("pilot") != original_metadata
            or requested_plan.get("selection") != (run["plan"] or {}).get("selection")
        ):
            raise ValueError("resume plan differs from the sealed participant and stage plan")
    sealed_plan = run.get("plan") or {}
    if sealed_plan.get("selection") is not None:
        _validate_launch(
            sealed_plan,
            load_study(Path(assignment["study_dir"])),
            assignment["case_id"],
            assignment["condition_id"],
            assignment["participant_id"],
        )
    return directory


def _close_active(recorder: Recorder) -> None:
    active = recorder.snapshot()["active"]
    if not active:
        return
    print("Active work is still open. Leaving it open keeps the uncertain interval for recovery.")
    if not sys.stdin.isatty():
        print("Resume this recording to resolve its open interval explicitly.")
        return
    try:
        answer = (
            input(
                "[P] Pause active work now  [R] Recover to last checkpoints  [Enter] Leave uncertain: "
            )
            .strip()
            .lower()
        )
    except (EOFError, KeyboardInterrupt):
        return
    if answer in {"r", "recover"}:
        recorder.recover()
    elif answer in {"p", "pause"}:
        try:
            recorder.append_batch(
                [{"event_type": "pause", "actor_id": actor["actor_id"]} for actor in active]
            )
        except ValueError as exc:
            print(f"The interval needs recovery before it can close: {exc}")


def _report_target(directory: Path) -> Path:
    report_dir = directory / "report"
    if report_dir.exists():
        if (directory / "reports").is_symlink():
            raise ValueError("report snapshots must stay inside the recording directory")
        return directory / "reports" / f"report-{uuid4().hex}"
    return report_dir


def publish_report(directory: Path, *, report_dir: Path | None = None) -> Path:
    from .cli import write_report
    from .summary import write_summary

    directory = directory.expanduser().resolve()
    run = directory / "run"
    assignments, sessions, checks = run_records(run)
    report_dir = report_dir or _report_target(directory)
    report = write_report(
        assignments,
        sessions,
        checks,
        report_dir,
        collection_receipt=collection_receipt(load_run(run), run / "run.json"),
        assessment_attempts=run_assessment_attempts(run),
    )
    summary = write_summary(report_dir, run_dir=run)
    condition = report["conditions"][0]
    print(
        f"Operational work recorded so far: {condition['observed_operational_seconds_lower_bound']:.1f} seconds."
    )
    attempts = run_status(run)["attempts"]
    for attempt in attempts:
        print(f"Current state: {attempt['state']}. Next action: {attempt['next']}.")
    print(f"Read the saved snapshot at {report_dir / 'report.md'}.")
    print(f"Open your result at {summary}.")
    if any(attempt["state"] in {"missing_session", "in_progress"} for attempt in attempts):
        print(f"Resume the recorded work: {_command('record', '--resume', str(directory))}")
    else:
        print(f"Continue checks or assessment: {_command('finish', str(directory))}")
    return report_dir


def record(
    out: Path,
    *,
    open_browser: bool = True,
    resume: Path | None = None,
    study: Path | None = None,
    case_id: str | None = None,
    condition_id: str | None = None,
    plan: Path | None = None,
    confirmed_plan: bool = False,
) -> int:
    if resume is not None:
        directory = _resume_recording(resume, study, case_id, condition_id, plan)
    else:
        created = _new_recording(
            out, study, case_id, condition_id, plan, confirmed_plan=confirmed_plan
        )
        if created is None:
            return 0
        directory = created
    assignment = directory / "work/assignment.json"
    print(f"Edit your copy at {directory / 'work/workspace/solution.py'}.")
    print("Use Start in the browser to time your work. Pause before stepping away or submitting.")
    print(f"Resume command: {_command('record', '--resume', str(directory))}")
    for attempt in run_status(directory / "run")["attempts"]:
        print(f"Current state: {attempt['state']}. Next action: {attempt['next']}.")
    print(
        "Keep this terminal open while recording. Submission keeps the server running. Pause active people, then press Ctrl-C here to stop the server and publish the report; this does not accept the work.",
        flush=True,
    )
    report_dir = _report_target(directory)
    recorder = serve_review(
        assignment,
        open_browser=open_browser,
        recording_directory=directory,
        report_directory=report_dir,
    )
    _close_active(recorder)
    report_dir = publish_report(directory, report_dir=report_dir)
    if open_browser:
        open_local(report_dir.with_name(report_dir.name + "-summary.html"))
    print(
        f"Resume, verify or prepare an independent assessment using {directory / 'NEXT_STEPS.md'}."
    )
    return 0
