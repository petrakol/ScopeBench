"""A repeatable offline introduction, separate from the frozen report bundle."""

from __future__ import annotations

import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from string import Template
from uuid import uuid4

from .storage import atomic_bundle


def _open_preview(preview: Path) -> bool:
    """Use a bounded OS opener; browser availability never blocks the demo."""
    opener = {"Darwin": "open", "Linux": "xdg-open"}.get(platform.system())
    if opener is None:
        return False
    try:
        return (
            subprocess.run(
                [opener, str(preview)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def render_preview(report: dict, replay_command: str) -> str:
    """Present actual fixture accounting without implying observed performance."""
    conditions = report["conditions"]
    effort = [condition["total_active_human_minutes"] for condition in conditions]
    total = "Unknown" if any(value is None for value in effort) else f"{sum(effort):g} min"
    rows = []
    for index, row in enumerate(report["attempts"], 1):
        complete = row["verified_success"]
        status = "Fixture completion" if complete else str(row["status"]).replace("_", " ").title()
        quality = "Fixture check passed" if complete else "Unknown"
        timing = "Recorded (invented)" if row["timing_complete"] else "Unknown"
        rows.append(
            "<tr>"
            f'<th scope="row">{index}</th>'
            f"<td><code>{escape(str(row['case_id']))}</code></td>"
            f'<td><span class="status {"complete" if complete else "unknown"}">{escape(status)}</span></td>'
            f"<td>{quality}</td><td>{timing}</td></tr>"
        )
    values = {
        "assigned": escape(str(report["assigned_attempts"])),
        "completed": str(sum(c["verified_completions"] for c in conditions)),
        "unresolved": str(sum(c["unresolved"] for c in conditions)),
        "missing": str(sum(c["missing_sessions"] for c in conditions)),
        "effort": escape(total),
        "rows": "\n".join(rows),
        "replay": escape(replay_command),
    }
    return Template(
        Path(__file__).with_name("preview.html").read_text(encoding="utf-8")
    ).substitute(values)


def quickstart(out: Path, *, open_browser: bool = True) -> Path:
    """Save a unique, complete demo and preview; never replace an earlier run."""
    from .cli import demo, replay_report

    out = out.expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run = out / f"{stamp}-{uuid4().hex[:8]}"
    replay_args = [
        sys.executable,
        "-m",
        "scopebench.cli",
        "handoff",
        "replay",
        str(run / "evidence"),
    ]
    replay_command = (
        subprocess.list2cmdline(replay_args) if os.name == "nt" else shlex.join(replay_args)
    )

    def build(stage: Path) -> None:
        demo(stage / "evidence")
        report = replay_report(stage / "evidence")
        (stage / "index.html").write_text(render_preview(report, replay_command), encoding="utf-8")
        # The nested atomic evidence publication leaves a cooperative lock next
        # to its target. It is not part of this read-only demonstration package.
        (stage / ".scopebench-evidence.publish.lock").unlink(missing_ok=True)

    atomic_bundle(run, build)
    preview = run / "index.html"
    print("Demo ready. Saved evidence reproduced exactly.")
    print("Synthetic demonstration: no human observations or model runs.")
    print(f"Preview: {preview}")
    print(f"Evidence: {run / 'evidence'}")
    print(f"Replay this evidence: {replay_command}")
    if open_browser:
        if not _open_preview(preview):
            print("Browser did not open. Open the preview file above in your browser.")
    else:
        print("Open the preview file above in your browser when ready.")
    return run
