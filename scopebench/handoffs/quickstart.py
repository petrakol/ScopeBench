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
from uuid import uuid4
from urllib.parse import urlsplit

from .storage import atomic_bundle, is_report_directory, validate_run_parent
from .study import load_study, participant_view


WORKSPACE_HOME_ENV = "SCOPEBENCH_WORKSPACE_URL"


def workspace_link(page: str) -> str:
    """Offer a return route inherited from the running local workspace."""
    value = os.environ.get(WORKSPACE_HOME_ENV, "")
    try:
        url = urlsplit(value)
        if (
            url.scheme != "http"
            or url.hostname not in {"127.0.0.1", "localhost"}
            or not url.port
            or url.path != "/"
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            return page
    except ValueError:
        return page
    target = f"http://127.0.0.1:{url.port}/"
    navigation = (
        '<nav aria-label="Workspace" style="width:calc(100% - 40px);max-width:1040px;margin:12px auto;display:flex;align-items:center;gap:12px;flex-wrap:wrap">'
        f'<a href="{escape(target, quote=True)}" style="display:inline-flex;align-items:center;min-height:44px">Your workspace</a>'
        "<span>Pause active work before leaving.</span></nav>"
    )
    return page.replace("</header>", "</header>" + navigation, 1)


def open_local(target: Path | str) -> bool:
    """Use a bounded OS opener; browser availability never blocks the demo."""
    opener = {"Darwin": "open", "Linux": "xdg-open"}.get(platform.system())
    if opener is None:
        return False
    try:
        return (
            subprocess.run(
                [opener, str(target)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _duration(seconds: float) -> str:
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}m {remainder:g}s" if minutes else f"{remainder:g}s"


def _takeaway(report: dict) -> str:
    # The demo contains one handoff condition. Keep lower bounds and total distinct.
    (condition,) = report["conditions"]
    completed = sum(
        row["observed_operational_seconds_lower_bound"]
        for row in report["attempts"]
        if row["verified_success"]
    )
    recorded = condition["observed_operational_seconds_lower_bound"]
    return (
        f"Counting only completed reviews gives {_duration(completed)}. "
        f"Including unfinished reviews brings recorded work to {_duration(recorded)}."
    )


def render_preview(report: dict, packet: dict, replay_command: str, practice_command: str) -> str:
    """Present the saved fixture counts with the handoff the reviewer received."""
    (condition,) = report["conditions"]
    rows = []
    for index, row in enumerate(report["attempts"], 1):
        seconds = row["observed_operational_seconds_lower_bound"]
        duration = "Unknown" if seconds is None else _duration(seconds)
        status = "Fixture completion" if row["verified_success"] else row["status"].title()
        rows.append(
            f'<tr><th scope="row">{index}</th><td>{escape(status)}</td><td>{duration}</td></tr>'
        )
    total = condition["total_active_human_minutes"]
    values = {
        "takeaway": escape(_takeaway(report)),
        "missing": str(condition["missing_sessions"]),
        "effort": "Unknown" if total is None else _duration(total * 60),
        "preparation": _duration(condition["by_activity_seconds"].get("preparation", 0)),
        "review": _duration(condition["by_activity_seconds"].get("review", 0)),
        "task": escape(packet["task"]),
        "handoff": escape(packet["handoff"]),
        "source": escape(packet["source"].rstrip()),
        "rows": "\n".join(rows),
        "replay": escape(replay_command),
        "practice": escape(practice_command),
    }
    # Generic callers can inspect this accounting without executing any scripts.
    return f"""<section class="stack"><div class="pagehead"><div class="kicker">Synthetic records</div>
      <h1 tabindex="-1">Every assignment stays in the account</h1></div>
      <div class="notice"><strong>{values["takeaway"]}</strong><p>Times and outcomes are invented.</p></div>
      <section class="card stack"><h2>Three assignments</h2><table><thead><tr><th>Assignment</th><th>Outcome</th><th>Recorded effort</th></tr></thead><tbody>{values["rows"]}</tbody></table>
      <p>Across the recorded sessions, preparation took {values["preparation"]} and review took {values["review"]}.</p>
      <p><strong>Total effort across all assignments: {values["effort"]}.</strong> Missing sessions: {values["missing"]}.</p>
      <details><summary>Inspect the handoff and original code</summary><p>{values["handoff"]}</p><p>{values["task"]}</p><pre>{values["source"]}</pre></details>
      <div class="line"><a href="evidence/report.md">Read report</a><a href="evidence/report.json">Report JSON</a><a href="evidence/manifest.json">Manifest</a><a href="evidence/inputs/sessions.json">Session events</a></div>
      <details><summary>Reproduce this report in your terminal</summary><pre>{values["replay"]}</pre></details>
      <h2>Try a review yourself</h2><p>Open the guided review workspace in your browser.</p><pre>{values["practice"]}</pre></section></section>"""


def quickstart(out: Path, *, open_browser: bool = True) -> Path:
    """Save a unique, complete demo and preview; never replace an earlier run."""
    from .cli import demo, replay_report

    default_parent = Path(".scopebench-runs/demo").absolute()
    out = out.expanduser().absolute()
    # The original demo command used the default parent as the bundle itself.
    if out == default_parent and is_report_directory(out):
        out = out.with_name("demo-runs")
    out = validate_run_parent(out)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run = out / f"{stamp}-{uuid4().hex[:8]}"
    cli = [sys.executable, "-m", "scopebench.cli", "handoff"]
    join_args = subprocess.list2cmdline if os.name == "nt" else shlex.join
    replay_command = join_args([*cli, "replay", str(run / "evidence")])
    checkout = Path(__file__).resolve().parents[2]
    practice_command = (
        "./start practice"
        if Path.cwd() == checkout and (checkout / "start").is_file() and os.name != "nt"
        else join_args([*cli, "practice", "--browser"])
    )

    def build(stage: Path) -> str:
        demo(stage / "evidence")
        report = replay_report(stage / "evidence")
        first = report["attempts"][0]
        packet = participant_view(load_study(), first["case_id"], first["condition_id"])
        from .example import build_example, inline_json

        example = build_example(stage / "example", stage / "evidence")
        example["accounting"] = render_preview(report, packet, replay_command, practice_command)
        plan_command = (
            "./start plan" if practice_command == "./start practice" else join_args([*cli, "plan"])
        )
        example["commands"] = {
            "practice": practice_command,
            "plan": plan_command,
            "reference": "Prepare a pilot with "
            + plan_command
            + ", then use its report with the timing-reference worksheet.",
        }
        preview_html = Path(__file__).with_name("preview.html").read_text(encoding="utf-8")
        preview_html = preview_html.replace("__SCOPEBENCH_DATA__", inline_json(example))
        (stage / "index.html").write_text(preview_html, encoding="utf-8")
        # The nested atomic evidence publication leaves a cooperative lock next
        # to its target. It is not part of this read-only demonstration package.
        (stage / ".scopebench-evidence.publish.lock").unlink(missing_ok=True)
        return _takeaway(report)

    takeaway = atomic_bundle(run, build)
    preview = run / "index.html"
    print("Demo ready. Choose a handoff, count everyone’s work and inspect the evidence.")
    print("Illustrative comparison: checklist 10 person-minutes; evidence links 13 person-minutes.")
    print("Saved accounting evidence reproduced exactly.")
    print("Synthetic demonstration: no human observations or model runs.")
    print(takeaway)
    print("The missing session leaves total effort unknown.")
    print(f"Try a review yourself: {practice_command}")
    print(f"Preview: {preview}")
    print(f"Evidence: {run / 'evidence'}")
    print(f"Replay this evidence: {replay_command}")
    if open_browser:
        if not open_local(preview):
            print("Browser did not open. Open the preview file above in your browser.")
    else:
        print("Open the preview file above in your browser when ready.")
    return run
