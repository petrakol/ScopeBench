"""Start a local single-person review and retain its recording and next steps."""

from __future__ import annotations

import asyncio
import shlex
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import uvicorn

from .quickstart import open_local
from .storage import atomic_new_bytes, atomic_new_json, validate_run_parent
from .study import IDENTIFIER, prepare_assignment
from .web import create_app
from .workflow import collection_receipt, initialize_run, load_run, run_records


def serve_review(
    assignment: Path,
    session: Path | None = None,
    respondent: str | None = None,
    *,
    port: int = 0,
    open_browser: bool = False,
) -> None:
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
        ReviewServer(config).run(sockets=[listener])


def _next_steps(directory: Path) -> str:
    """Use relative evidence paths after cd so every command addresses the same recording."""
    cli = shlex.join([sys.executable, "-m", "scopebench.cli", "handoff"])
    files = "--assignment work/assignment.json --session work/session.json"
    return f"""# Continue this local review

Run this once in your terminal:

```sh
cd {shlex.quote(str(directory))}
```

Resume the same workspace and recording, or inspect its status:

```sh
{cli} review --assignment work/assignment.json
{cli} status run
```

After submission, give an independent assessor the task and captured code:

```sh
{cli} assessor-packet {files} --out assessor
```

After reviewing the code, the assessor completes the criteria and records their own decision with `{cli} assess --help`. Save the assessment in `run/checks/`. To run the automatic checks on a trusted submission, explicitly run:

```sh
{cli} verify {files} --allow-code-execution --out run/checks/automated.json
```

Create a fresh snapshot after new work or assessment:

```sh
{cli} report --run run --out updated-report
{cli} replay updated-report
```

Choose a new output name for each later snapshot. Keep the directory local unless every person involved has agreed to share it.
"""


def record(out: Path, *, open_browser: bool = True) -> int:
    """Prepare the frozen pagination task after an explicit local recording opt-in."""
    print("Review a pagination change. You'll check which items belong on the first page.")
    print("The recorder saves your chosen ID, work intervals, notes and submitted code locally.")
    try:
        if input("Record your own review on this computer? [y/N] ").strip().lower() not in {
            "y",
            "yes",
        }:
            print("Recording cancelled.")
            return 0
        actor = input("Choose your reviewer ID (e.g. r17, leave blank to cancel): ").strip()
        if not actor:
            print("Recording cancelled.")
            return 0
    except (EOFError, KeyboardInterrupt):
        print("\nRecording cancelled.")
        return 0
    if not IDENTIFIER.fullmatch(actor):
        raise ValueError(
            "choose a reviewer ID of 1–96 letters, digits, dots, dashes or underscores, starting with a letter or digit"
        )

    parent = validate_run_parent(out.expanduser())
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="review-", dir=parent))
    work, run = directory / "work", directory / "run"
    assignment = work / "assignment.json"
    try:
        prepare_assignment(None, "pagination_offset", "ordinary", actor, work)
        plan = directory / "local-plan.json"
        atomic_new_json(
            plan,
            {
                "purpose": "single-person review of a public development task",
                "local_recording_requested_by": actor,
            },
        )
        initialize_run([assignment], run, plan)
        instructions = directory / "NEXT_STEPS.md"
        atomic_new_bytes(instructions, _next_steps(directory).encode("utf-8"))
    except BaseException:
        # No recorder has opened. Remove only this invocation's private setup directory.
        shutil.rmtree(directory)
        raise

    print(f"Edit your copy at {work / 'workspace/solution.py'}.")
    print("Use Start in the browser to time your work. Pause before stepping away or submitting.")
    print(f"You can resume this recording with the command in {instructions}.")
    print("Keep this terminal open while recording. Press Ctrl-C here to finish.", flush=True)
    try:
        serve_review(assignment, open_browser=open_browser)
    except KeyboardInterrupt:
        pass

    assignments, sessions, checks = run_records(run)
    if sessions and sessions[0]["events"]:
        from .cli import write_report

        report = write_report(
            assignments,
            sessions,
            checks,
            directory / "report",
            collection_receipt=collection_receipt(load_run(run), run / "run.json"),
        )
        condition = report["conditions"][0]
        print(
            f"Reviewer work recorded so far: {condition['observed_operational_seconds_lower_bound']:.1f} seconds."
        )
        print(f"Read the saved snapshot at {directory / 'report/report.md'}.")
    else:
        print("No review events recorded.")
    print(f"Resume, verify or prepare an independent assessment using {instructions}.")
    return 0
