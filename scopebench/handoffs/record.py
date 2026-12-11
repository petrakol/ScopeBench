"""Prepare, resume and finish a planned local review without replacing evidence."""

from __future__ import annotations

import asyncio
import shlex
import shutil
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import uvicorn

from .quickstart import open_local
from .recorder import Recorder
from .records import Participant, WorkRequirement
from .storage import atomic_new_bytes, atomic_new_json, validate_run_parent
from .study import IDENTIFIER, load_study, participant_view, prepare_assignment, read_json
from .web import create_app
from .workflow import collection_receipt, initialize_run, load_run, run_records, run_status

WORK_PLAN_FIELDS = {"participants", "work_scope_declared", "work_requirements"}


def serve_review(
    assignment: Path,
    session: Path | None = None,
    respondent: str | None = None,
    *,
    port: int = 0,
    open_browser: bool = False,
) -> Recorder:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", port))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        app = create_app(assignment, session, respondent)

        class ReviewServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    print(f"Open your review at {url}", flush=True)
                    if open_browser and not await asyncio.to_thread(open_local, url):
                        print("Open the address above in your browser.", flush=True)

        config = uvicorn.Config(app, access_log=False, log_level="warning")
        try:
            ReviewServer(config).run(sockets=[listener])
        except KeyboardInterrupt:
            pass
        return cast(Recorder, app.state.recorder)


def _command(*arguments: str) -> str:
    return shlex.join([sys.executable, "-m", "scopebench.cli", "handoff", *arguments])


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
{_command("finish", str(directory))}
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
        or set(value) - WORK_PLAN_FIELDS - {"pilot"}
    ):
        raise ValueError(
            "work plan needs participants, work_scope_declared and work_requirements, with optional pilot metadata"
        )
    if "pilot" in value and not isinstance(value["pilot"], dict):
        raise ValueError("pilot metadata must be an object")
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
    return {
        "participants": participants,
        "work_scope_declared": value["work_scope_declared"],
        "work_requirements": stages,
        **({"pilot": value["pilot"]} if "pilot" in value else {}),
    }


def _guided_plan(actor: str) -> dict:
    people = [{"actor_id": actor, "role": "reviewer"}]
    stages: list[dict[str, str]] = []
    print(
        "Operational stages: preparation, review, verification, clarification, response, repair, recheck."
    )
    current = actor
    while True:
        selected = (
            input(f"Required stages for {current}, comma-separated [review]: ").strip() or "review"
        )
        stages.extend(
            {"actor_id": current, "activity": stage.strip()} for stage in selected.split(",")
        )
        current = input("Another actual participant ID (Enter when finished): ").strip()
        if not current:
            break
        role = input(f"Role for {current} (e.g. preparer or respondent): ").strip()
        people.append({"actor_id": current, "role": role})
    print("Planned work:")
    for person in people:
        activities = [
            stage["activity"] for stage in stages if stage["actor_id"] == person["actor_id"]
        ]
        print(f"  {person['actor_id']} ({person['role']}): {', '.join(activities)}")
    declared = input(
        "Does this cover every operational person and required stage? [y/N] "
    ).strip().lower() in {"y", "yes"}
    return _work_plan(
        {"participants": people, "work_scope_declared": declared, "work_requirements": stages},
        actor,
    )


def _new_recording(
    out: Path, study: Path | None, case_id: str | None, condition_id: str | None, plan: Path | None
) -> Path | None:
    selected_study = load_study(study)
    selected_case = case_id or "pagination_offset"
    selected_condition = condition_id or "ordinary"
    packet = participant_view(selected_study, selected_case, selected_condition)
    print(f"Record a local review of {packet['title']}.")
    print("The recorder saves your chosen ID, work intervals, notes and submitted code locally.")
    try:
        if input("Record your own review on this computer? [y/N] ").strip().lower() not in {
            "y",
            "yes",
        }:
            print("Recording cancelled.")
            return None
        actor = input("Choose your reviewer ID (e.g. r17, leave blank to cancel): ").strip()
        if not actor:
            print("Recording cancelled.")
            return None
        if not IDENTIFIER.fullmatch(actor):
            raise ValueError(
                "choose a reviewer ID of 1–96 letters, digits, dots, dashes or underscores"
            )
        work_plan = _work_plan(read_json(plan), actor) if plan is not None else None
        if (
            plan is None
            and sys.stdin.isatty()
            and input("Set up the actual people and stages now? [y/N] ").strip().lower()
            in {"y", "yes"}
        ):
            work_plan = _guided_plan(actor)
    except (EOFError, KeyboardInterrupt):
        print("\nRecording cancelled.")
        return None
    if work_plan is None:
        print("Work scope is undeclared. Total team effort will remain unknown.")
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
        if requested_work != original_plan or requested_plan.get("pilot") != original_metadata:
            raise ValueError("resume plan differs from the sealed participant and stage plan")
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


def publish_report(directory: Path) -> Path:
    from .cli import write_report
    from .summary import write_summary

    directory = directory.expanduser().resolve()
    run = directory / "run"
    assignments, sessions, checks = run_records(run)
    report_dir = directory / "report"
    if report_dir.exists():
        if (directory / "reports").is_symlink():
            raise ValueError("report snapshots must stay inside the recording directory")
        report_dir = directory / "reports" / f"report-{uuid4().hex}"
    report = write_report(
        assignments,
        sessions,
        checks,
        report_dir,
        collection_receipt=collection_receipt(load_run(run), run / "run.json"),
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
) -> int:
    if resume is not None:
        directory = _resume_recording(resume, study, case_id, condition_id, plan)
    else:
        created = _new_recording(out, study, case_id, condition_id, plan)
        if created is None:
            return 0
        directory = created
    assignment = directory / "work/assignment.json"
    print(f"Edit your copy at {directory / 'work/workspace/solution.py'}.")
    print("Use Start in the browser to time your work. Pause before stepping away or submitting.")
    print(f"Resume command: {_command('record', '--resume', str(directory))}")
    for attempt in run_status(directory / "run")["attempts"]:
        print(f"Current state: {attempt['state']}. Next action: {attempt['next']}.")
    print("Keep this terminal open while recording. Press Ctrl-C here to finish.", flush=True)
    recorder = serve_review(assignment, open_browser=open_browser)
    _close_active(recorder)
    report_dir = publish_report(directory)
    if open_browser:
        open_local(report_dir.with_name(report_dir.name + "-summary.html"))
    print(
        f"Resume, verify or prepare an independent assessment using {directory / 'NEXT_STEPS.md'}."
    )
    return 0
