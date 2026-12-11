"""Read an exact report bundle and publish a separate, readable evidence summary."""

from __future__ import annotations

import os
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

    sections = []
    for condition in report["conditions"]:
        identity = condition["condition_id"]
        total = condition["total_active_human_minutes"]
        metrics = [
            ["Assigned attempts", str(condition["assigned_attempts"])],
            ["Verified completions", str(condition["verified_completions"])],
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
            for submission in row["submissions"]:
                code = (artifacts or {}).get(submission["submission_id"])
                label = escape(submission["submission_id"])
                if code is not None:
                    label = _link(code, output, submission["submission_id"])
                else:
                    label += " · captured code unavailable in this report context"
                trail.append(
                    f"<li>{label}<br>Artifact <code>{escape(submission['artifact_hash'] or 'unavailable')}</code></li>"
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
            attempts.append(
                f"<article><h3>{escape(row['case_id'])} · {escape(row['participant_id'])}</h3>"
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
                + f"<details><summary>Work coverage and submitted evidence</summary><p>Work scope {'declared' if row['coverage_scope_declared'] else 'undeclared'}.</p>"
                + (f"<ul>{coverage}</ul>" if coverage else "<p>Coverage declarations pending.</p>")
                + (
                    f"<p>Retained submissions</p><ul>{''.join(trail)}</ul>"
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
                + "</details></article>"
            )
        sections.append(
            f"<section><h2>{escape(identity)}</h2>"
            + _table(["Measure", "Value"], metrics)
            + "<h3>Recorded operational work</h3>"
            + person_table
            + "<h3>Assigned work and current decisions</h3>"
            + "".join(attempts)
            + "</section>"
        )
    evidence = "".join(
        _link(report_dir / relative, output, label)
        for relative, label in (
            ("report.md", "Full report"),
            ("report.json", "Report JSON"),
            ("manifest.json", "Manifest"),
            ("inputs/assignments.json", "Assignments"),
            ("inputs/sessions.json", "Session events"),
            ("inputs/verifications.json", "Checks and assessments"),
        )
    )
    values = {
        "evidence": "Authored fixture example" if fixture else "Recorded review work",
        "notice": "Timings and outcomes are authored development fixtures."
        if fixture
        else "Effort and coverage follow the supplied recordings. Participant identities and assessor independence remain declarations.",
        "assigned": str(report["assigned_attempts"]),
        "sections": "".join(sections),
        "links": evidence,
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
        report, read_json(source / "inputs/sessions.json"), source, target, artifacts
    ).encode("utf-8")
    try:
        atomic_new_bytes(target, content)
    except FileExistsError:
        if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
            raise
    return target
