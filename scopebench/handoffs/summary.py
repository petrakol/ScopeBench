"""Read an exact report bundle and publish a separate, readable evidence summary."""

from __future__ import annotations

import os
import shlex
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import quote

from .records import derive, parse_session
from .storage import atomic_new_bytes, validate_run_parent
from .study import file_hash, read_json
from .workflow import load_run


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "Unknown"
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)} min {remainder:.1f} s" if minutes else f"{remainder:.1f} s"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    heading = "".join(f'<th scope="col">{escape(header)}</th>' for header in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-scroll" tabindex="0"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'


def _link(path: Path, output: Path, label: str) -> str:
    relative = quote(os.path.relpath(path, output.parent).replace(os.sep, "/"), safe="/")
    return f'<a href="{escape(relative, quote=True)}">{escape(label)}</a>'


def _command(*arguments: str) -> str:
    return shlex.join([sys.executable, "-m", "scopebench.cli", "handoff", *arguments])


def _snapshot_details(report_dir: Path, run_dir: Path | None) -> str:
    manifest = read_json(report_dir / "manifest.json")
    digest = file_hash(report_dir / "manifest.json")
    source = manifest["provenance"].get("source_commit") or "Not recorded / installed package"
    captured = manifest.get("captured_at") or "Not recorded by this report format"
    run = load_run(run_dir) if run_dir is not None else None
    identity = run["run_id"] if run is not None else "Evidence bundle only"
    facts = [
        ["Snapshot captured (UTC)", escape(captured)],
        ["Snapshot ID · manifest SHA-256", f"<code>{digest}</code>"],
        ["Recording run", escape(identity)],
        ["Recorded source commit", f"<code>{escape(source)}</code>"],
        ["Software version", escape(manifest["runtime"]["scopebench"])],
    ]
    commands = [("Replay this exact saved evidence", _command("replay", str(report_dir)))]
    if run_dir is not None and run is not None:
        commands.append(("Inspect the live recording status", _command("status", str(run_dir))))
        directory = run_dir.resolve().parent
        locations = list(run["assignment_locations"].values())
        if (
            run_dir.resolve().name == "run"
            and len(locations) == 1
            and Path(locations[0]).resolve() == directory / "work/assignment.json"
            and (directory / "local-plan.json").is_file()
        ):
            commands.extend(
                [
                    ("Continue review or repair", _command("record", "--resume", str(directory))),
                    (
                        "Verify or assess and save a new result",
                        _command("finish", str(directory), "--browser"),
                    ),
                    (
                        "Continue the independent assessor audit",
                        _command("guided-assess", str(directory), "--browser"),
                    ),
                ]
            )
        fresh = report_dir.with_name(f"{report_dir.name}-updated-{digest[:12]}")
        commands.extend(
            [
                (
                    "Create a new evidence snapshot (this fresh destination is used once)",
                    _command("report", "--run", str(run_dir), "--out", str(fresh)),
                ),
                (
                    "Open the summary of that new snapshot",
                    _command("summary", str(fresh), "--run", str(run_dir)),
                ),
            ]
        )
    if read_json(report_dir / "report.json")["evidence_kind"] == "observed":
        commands.append(
            (
                "Prepare a timing-reference worksheet for this snapshot",
                _command("reference", str(report_dir)),
            )
        )
    body = "".join(
        f"<h3>{escape(label)}</h3><pre><code>{escape(command)}</code></pre>"
        for label, command in commands
    )
    return (
        '<section aria-labelledby="snapshot-title"><h2 id="snapshot-title">Saved snapshot</h2>'
        "<p>This page describes frozen evidence. Later recording work or judgments do not update it.</p>"
        + _table(["Binding", "Recorded value"], facts)
        + "<details><summary>Continue or reproduce on this computer</summary>"
        + (
            "<p>Continuation commands inspect the live run, which may contain newer work. "
            "New reports use fresh destinations and preserve this snapshot. "
            "A repeated destination is refused rather than overwritten.</p>"
            if run_dir is not None
            else "<p>No live recording was supplied. Inspect or replay this bundle with its "
            "recorded source; no editable workspace or participant identity is inferred.</p>"
        )
        + body
        + "</details></section>"
    )


def _overview(report: dict, report_dir: Path | None = None) -> str:
    """Present the decision boundary from canonical all-assignment counts."""
    assigned = report["assigned_attempts"]
    conditions = report["conditions"]
    verified = sum(c["verified_completions"] for c in conditions)
    missing = sum(c["missing_sessions"] for c in conditions)
    unknown_quality = sum(c["quality_unknown_cases"] for c in conditions)
    errors = sum(c["material_error_cases"] for c in conditions)
    title = "What this evidence supports"
    if report["evidence_kind"] == "fixture":
        decision = "A worked accounting example"
        reason = "Authored times and outcomes explain the instrument. A workflow recommendation needs observed work and a frozen comparison method."
    else:
        incomplete = sum(not row["timing_complete"] for row in report["attempts"])
        if missing:
            decision = (
                f"{missing} assigned review{'s lack' if missing != 1 else ' lacks'} a recording"
            )
        elif errors:
            decision = f"{errors} assignment{'s have' if errors != 1 else ' has'} material errors"
        elif unknown_quality:
            decision = f"{unknown_quality} assignment{'s need' if unknown_quality != 1 else ' needs'} complete quality assessment"
        elif incomplete:
            decision = f"{incomplete} assignment{'s have' if incomplete != 1 else ' has'} unknown human effort"
        else:
            decision = "The recorded work has complete coverage and verified outcomes"
        reason = "Resolve the affected assignments below. A workflow recommendation also needs a validated recorder, fair conditions and the predeclared quality, completion and uncertainty analysis."
    cards = "".join(
        f'<div class="metric"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
        for label, value in [
            (
                "Fixture completions"
                if report["evidence_kind"] == "fixture"
                else "Verified usable",
                f"{verified} / {assigned}",
            ),
            ("Missing sessions", str(missing)),
            ("Quality incomplete", str(unknown_quality)),
            ("Current error cases", str(errors)),
        ]
    )
    formats = []
    dispositions: dict[str, int] = defaultdict(int)
    for row in report["attempts"]:
        label = (
            "Verified usable"
            if row["verified_success"]
            else row["status"].replace("_", " ").capitalize()
        )
        if row["status"] == "resolved" and not row["verified_success"]:
            label = "Resolved, acceptance incomplete"
        dispositions[label] += 1
    for condition in conditions:
        rows = [
            row for row in report["attempts"] if row["condition_id"] == condition["condition_id"]
        ]
        total = condition["total_active_human_minutes"]
        effort = _duration(total * 60) if total is not None else "Unknown total"
        lower_bound = _duration(condition["observed_operational_seconds_lower_bound"])
        coverage = sum(row["timing_complete"] for row in rows)
        formats.append(
            [
                f'<a href="#format-{escape(condition["condition_id"], quote=True)}">{escape(condition["condition_id"])}</a>',
                escape(effort) + f"<br><small>Recorded at least {escape(lower_bound)}</small>",
                f"{condition['verified_completions']} / {condition['assigned_attempts']}",
                f"{coverage} / {condition['assigned_attempts']}",
                str(condition["material_error_cases"]),
            ]
        )
    snapshot = ""
    if report_dir is not None:
        manifest = read_json(report_dir / "manifest.json")
        snapshot = (
            f'<p class="muted">Frozen snapshot {escape(manifest.get("captured_at") or "capture time unavailable")} · '
            f"<code>{file_hash(report_dir / 'manifest.json')}</code></p>"
        )
    return (
        f'<section class="decision" aria-labelledby="decision-title"><p class="eyebrow">{title}</p>'
        f'<h2 id="decision-title">{decision}</h2><p>{reason}</p>'
        + _table(
            [
                "Handoff format",
                "All assigned human work",
                "Verified usable",
                "Complete effort coverage",
                "Current material errors",
            ],
            formats,
        )
        + '<p class="muted">Person-time includes preparation, review, questions, response, repair and operational sign-off. An unknown total remains unknown even when some work is recorded. Quality and effort must be considered together. These descriptive results do not establish which workflow to adopt.</p>'
        + snapshot
        + "<details><summary>Assignment disposition and additional quality flags</summary>"
        + _table(
            ["Disposition", "Assignments"], [[escape(k), str(v)] for k, v in dispositions.items()]
        )
        + '<p class="muted">Each assignment appears in one disposition. The quality flags below can overlap those dispositions.</p>'
        + f'<div class="metrics">{cards}</div></details></section>'
    )


def _interactions(session: dict | None) -> str:
    if session is None:
        return ""
    events = derive(parse_session(session))["interactions"]
    rows = [
        [
            escape(e["actor_id"]),
            "Question" if e["event_type"] == "question" else "Answer",
            escape(e["text"]),
        ]
        for e in events
    ]
    return (
        "<details><summary>Questions and answers</summary>"
        + _table(["Person", "Action", "Recorded text"], rows)
        + "</details>"
        if rows
        else ""
    )


def _next_action(row: dict, selected: dict[str, dict], fixture: bool) -> str:
    if row["status"] == "missing":
        return "Start the assigned review."
    if row["status"] == "in_progress":
        return "Resume work and reconcile any interrupted interval."
    if row["status"] in {"unresolved", "abandoned"}:
        return "Review the blocker and decide whether to resume the assignment."
    if row["verified_success"]:
        return (
            "Inspect the completed result and reproduce its accounting."
            if row["timing_complete"]
            else "Review missing work and coverage declarations."
        )
    automatic = selected.get("automated_checks") or selected.get("fixture")
    human = selected.get("human_assessment")
    if automatic is None:
        return "Run fixed checks on the captured submission."
    if automatic["verification_status"] == "error":
        return "Investigate the fixed-check execution error."
    if not automatic["verified_success"]:
        return "Review failed checks and follow the declared repair procedure."
    if not fixture and human is None:
        return (
            "Resolve outstanding assessor judgments."
            if row["unresolved_assessment_sets"]
            else "Obtain an independent human acceptance assessment."
        )
    if human and human["verification_status"] == "error":
        return "Complete the human acceptance assessment."
    if human and not human["accepted"]:
        return "Review the assessment and follow the declared repair procedure."
    return "Obtain an independent human acceptance assessment."


def _check_label(record: dict | None, *, human: bool = False) -> str:
    if record is None:
        return "Pending"
    if record["verification_status"] == "error":
        return "Execution error" if not human else "Incomplete assessment"
    if not human:
        return "Passed" if record["verified_success"] else "Failed"
    if not record["accepted"]:
        return "Rejected"
    return (
        "Accepted · independence declared"
        if record["independence_declared"]
        else "Accepted · independence undeclared"
    )


def _artifact_paths(report: dict, report_dir: Path, run_dir: Path | None) -> dict[str, Path]:
    if run_dir is None:
        return {}
    run = load_run(run_dir)
    snapshots = read_json(report_dir / "inputs/assignments.json")
    if run["assignments"] != snapshots:
        raise ValueError("the supplied run does not match the report's assigned work")
    paths = {}
    for row in report["attempts"]:
        work = Path(run["assignment_locations"][row["assignment_id"]]).resolve().parent
        for submission in row["submissions"]:
            fingerprint = submission["artifact_hash"]
            if fingerprint is None:
                continue
            captured = work / "artifacts" / (fingerprint + ".py")
            if captured.is_symlink() or not captured.is_file():
                continue
            if not captured.resolve().is_relative_to(work) or file_hash(captured) != fingerprint:
                raise ValueError("captured code differs from its submitted artifact digest")
            paths[submission["submission_id"]] = captured
    return paths


def render_summary(
    report: dict,
    sessions: list[dict],
    report_dir: Path,
    output: Path,
    artifacts: dict[str, Path] | None = None,
    run_dir: Path | None = None,
) -> str:
    """Use canonical analysis results and recorded intervals without combining conditions."""
    fixture = report["evidence_kind"] == "fixture"
    records = {record["record_id"]: record for record in report["outcome_records"]}
    work: dict[str, dict[tuple[str, str, str], float]] = defaultdict(lambda: defaultdict(float))
    for session in sessions:
        roles = {person["actor_id"]: person["role"] for person in session["participants"]}
        for interval in derive(parse_session(session))["intervals"]:
            if interval["activity"] != "measurement":
                key = (interval["actor_id"], roles[interval["actor_id"]], interval["activity"])
                work[session["condition_id"]][key] += interval["duration_seconds"]

    session_index = {s["assignment_id"]: s for s in sessions}
    sections = []
    for condition in report["conditions"]:
        identity = condition["condition_id"]
        total = condition["total_active_human_minutes"]
        metrics = [
            ["Assigned attempts", str(condition["assigned_attempts"])],
            ["Verified completions", str(condition["verified_completions"])],
            ["Unresolved / abandoned", f"{condition['unresolved']} / {condition['abandoned']}"],
            ["Missing sessions", str(condition["missing_sessions"])],
            ["In progress", str(condition["in_progress"])],
            ["Resolved without verified acceptance", str(condition["unverified_resolved"])],
            [
                "Recorded operational effort · lower bound",
                _duration(condition["observed_operational_seconds_lower_bound"]),
            ],
            ["Total operational effort", _duration(total * 60 if total is not None else None)],
            [
                "Failed or unverified work · lower bound",
                _duration(condition["failed_or_unverified_work_seconds_lower_bound"]),
            ],
            [
                "Study-only effort · lower bound",
                _duration(condition["measurement_seconds_lower_bound"]),
            ],
            [
                "Of study-only effort, separately supplied assessment time",
                _duration(condition["assessment_seconds_lower_bound"]),
            ],
            [
                "Assessment records with unknown effort",
                str(condition["assessment_time_unknown_records"]),
            ],
            [
                "Assessment segments without verified scheduling",
                str(condition.get("assessment_scheduling_unverified_records", 0)),
            ],
            [
                "Reported assessment time before overlap uncertainty",
                _duration(
                    condition.get(
                        "assessment_reported_seconds_sum",
                        condition["assessment_seconds_lower_bound"],
                    )
                ),
            ],
            ["Current material-error cases", str(condition["material_error_cases"])],
            ["Cases with incomplete quality assessment", str(condition["quality_unknown_cases"])],
        ]
        people = [
            [escape(actor), escape(role), escape(stage), _duration(seconds)]
            for (actor, role, stage), seconds in sorted(work[identity].items())
        ]
        person_table = (
            _table(["Person", "Role", "Work stage", "Recorded lower bound"], people)
            if people
            else "<p>No closed operational work intervals recorded.</p>"
        )
        attempts = []
        for row in report["attempts"]:
            if row["condition_id"] != identity:
                continue
            primary = {
                records[key]["evidence_kind"]: records[key] for key in row["primary_outcome_ids"]
            }
            automatic = primary.get("automated_checks") or primary.get("fixture")
            human = primary.get("human_assessment")
            material = row["material_error_detected"]
            material_label = (
                "Detected"
                if material is True
                else "None found in completed assessment"
                if material is False
                else "Unknown"
            )
            trail = []
            versions: dict[str, list[dict]] = defaultdict(list)
            for submission in row["submissions"]:
                versions[submission["artifact_hash"] or submission["submission_id"]].append(
                    submission
                )
            for version_number, same_bytes in enumerate(versions.values(), 1):
                first = same_bytes[0]
                code = (artifacts or {}).get(first["submission_id"])
                source_link = (
                    _link(code, output, "Open captured code")
                    if code is not None
                    else "Captured code unavailable in this report context"
                )
                events = "".join(
                    f"<li>{escape(item['submission_id'])} · {escape(item['status'])}"
                    + (f" · {escape(item['reason'])}" if item.get("reason") else "")
                    + "</li>"
                    for item in same_bytes
                )
                trail.append(
                    f"<li><strong>Captured version {version_number} · {len(same_bytes)} submission event{'s' if len(same_bytes) != 1 else ''}</strong>"
                    f"<br>Artifact <code>{escape(first['artifact_hash'] or 'unavailable')}</code><br>{source_link}<ol>{events}</ol></li>"
                )
            coverage = "".join(
                f"<li>{escape(item['actor_id'])} · {escape(item['activity'])} · {escape(item['coverage'])}. {escape(item['reason'])}</li>"
                for item in row["work_coverage"]
            )
            assessments = [
                [
                    escape(record["record_id"]),
                    escape(record["evidence_kind"]),
                    escape(record["submission_id"] or "Fixture"),
                    _check_label(record, human=record["evidence_kind"] == "human_assessment"),
                    str(record["material_errors"]),
                    "Current" if record["record_id"] in row["primary_outcome_ids"] else "Retained",
                    escape(record["rationale"] or ""),
                ]
                for record in report["outcome_records"]
                if record["assignment_id"] == row["assignment_id"]
            ]
            assessment_work = [
                [
                    escape(record["attempt_id"]),
                    str(record["segment_index"]),
                    escape(record["assessor_id"]),
                    escape(record["status"].replace("_", " ")),
                    _duration(record["assessment_seconds_lower_bound"]),
                    "Unknown work remains" if record["time_unknown"] else "Segment recorded",
                    escape(record.get("judgment_record_id") or "No judgment"),
                ]
                for record in report.get("assessment_attempt_records", [])
                if record["assignment_id"] == row["assignment_id"]
            ]
            attempts.append(
                f"<article><h3>{escape(row['case_id'].replace('_', ' ').capitalize())}</h3>"
                f'<p class="muted">Reviewer {escape(row["participant_id"])} · {len(row["submissions"])} submission events across {len(versions)} captured version{"s" if len(versions) != 1 else ""}</p>'
                f"<p>{escape(row['status'].replace('_', ' ').title())} · Recorded effort {_duration(row['observed_operational_seconds_lower_bound'])}</p>"
                f"<p><strong>Next action</strong> {escape(_next_action(row, primary, fixture))}</p>"
                + _table(
                    ["Fixed checks", "Human acceptance", "Material error"],
                    [[_check_label(automatic), _check_label(human, human=True), material_label]],
                )
                + (
                    f"<p>Blocker {escape(row['terminal_reason'])}</p>"
                    if row["terminal_reason"]
                    else ""
                )
                + _interactions(session_index.get(row["assignment_id"]))
                + f"<details><summary>Work coverage and submitted evidence</summary><p>Work scope {'declared' if row['coverage_scope_declared'] else 'undeclared'}.</p>"
                + (f"<ul>{coverage}</ul>" if coverage else "<p>Coverage declarations pending.</p>")
                + (
                    f"<p>Retained submissions grouped by captured bytes. Ordinary sign-off may add a submission event for unchanged code. Its work and judgment remain separate.</p><ul>{''.join(trail)}</ul>"
                    if trail
                    else "<p>Submission pending.</p>"
                )
                + (
                    _table(
                        [
                            "Record",
                            "Method",
                            "Submission",
                            "Decision",
                            "Material errors",
                            "Selection",
                            "Rationale",
                        ],
                        assessments,
                    )
                    if assessments
                    else "<p>Outcome assessment pending.</p>"
                )
                + (
                    "<h4>Study-only assessment work</h4>"
                    "<p>Segments retain incomplete and interrupted work. Multiple segments of "
                    "one attempt are not independent judgments. Historical segments without scheduling evidence retain their reported sum separately. Their conservative lower bound avoids counting uncertain concurrent work twice.</p>"
                    + _table(
                        [
                            "Attempt",
                            "Segment",
                            "Assessor",
                            "Disposition",
                            "Recorded lower bound",
                            "Timing",
                            "Judgment",
                        ],
                        assessment_work,
                    )
                    if assessment_work
                    else ""
                )
                + "</details></article>"
            )
        sections.append(
            f'<section id="format-{escape(identity, quote=True)}"><h2>{escape(identity)}</h2>'
            + '<div class="condition-total"><p>Total operational effort</p><strong>'
            + escape(_duration(total * 60 if total is not None else None))
            + "</strong><p>Recorded work across every assignment · at least "
            + escape(_duration(condition["observed_operational_seconds_lower_bound"]))
            + "</p></div><details><summary>All counts and effort measures</summary>"
            + _table(["Measure", "Value"], metrics)
            + "</details>"
            + "<h3>Recorded operational work</h3>"
            + person_table
            + "<h3>Assigned work and current decisions</h3>"
            + "".join(attempts)
            + "</section>"
        )
    evidence_files = [
        ("report.md", "Full report"),
        ("report.json", "Report JSON"),
        ("manifest.json", "Manifest"),
        ("inputs/assignments.json", "Assignments"),
        ("inputs/sessions.json", "Session events"),
        ("inputs/verifications.json", "Checks and assessments"),
    ]
    if (report_dir / "inputs/assessment_attempts.json").is_file():
        evidence_files.append(("inputs/assessment_attempts.json", "Assessment attempts"))
    evidence = "".join(
        _link(report_dir / relative, output, label) for relative, label in evidence_files
    )
    values = {
        "evidence": "Authored fixture example" if fixture else "Recorded review work",
        "notice": "Timings and outcomes are authored development fixtures."
        if fixture
        else "Effort and coverage follow the supplied recordings. Participant identities and assessor independence remain declarations.",
        "assigned": str(report["assigned_attempts"]),
        "sections": "".join(sections),
        "links": evidence,
        "snapshot": _snapshot_details(report_dir, run_dir),
        "overview": _overview(report, report_dir),
    }
    return Template(
        Path(__file__).with_name("summary.html").read_text(encoding="utf-8")
    ).substitute(values)


def write_summary(
    report_dir: Path, out: Path | None = None, *, run_dir: Path | None = None
) -> Path:
    """Replay before presenting. Save beside the evidence bundle with atomic publication."""
    from .cli import replay_report

    source = report_dir.expanduser().resolve()
    run_dir = run_dir.expanduser().resolve() if run_dir is not None else None
    report = replay_report(source)
    target = (
        out.expanduser().absolute()
        if out is not None
        else source.with_name(source.name + "-summary.html")
    )
    if target.is_symlink():
        raise ValueError("the summary output must be a regular file")
    target = validate_run_parent(target.parent) / target.name
    artifacts = _artifact_paths(report, source, run_dir)
    content = render_summary(
        report, read_json(source / "inputs/sessions.json"), source, target, artifacts, run_dir
    ).encode("utf-8")
    try:
        atomic_new_bytes(target, content)
    except FileExistsError:
        if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
            raise
    return target
