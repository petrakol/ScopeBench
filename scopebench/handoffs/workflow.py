"""Small local run receipts and permission-aware evidence exports.

A seal proves consistency, not when work happened or whether a consent declaration
is truthful. Private originals stay outside the publication bundle.
"""

from __future__ import annotations

import platform
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

from .records import Assignment, derive, parse_session, validate_assignment_binding
from .storage import atomic_bundle, atomic_new_json
from .study import digest, file_hash, read_json

SHA = re.compile(r"^[0-9a-f]{64}$")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def roster_digest(assignments: list[dict]) -> str:
    """Seal assignment facts, excluding private machine-specific workspace locations."""
    return digest(
        [
            {k: v for k, v in a.items() if k not in {"study_dir", "artifact_path"}}
            for a in assignments
        ]
    )


def validate_provenance(value: Any) -> None:
    fields = {
        "schema_version",
        "source_commit",
        "source_dirty",
        "source_status",
        "lock_sha256",
        "python",
        "python_implementation",
        "platform",
        "runtime_packages",
        "identity_and_independence_authenticated",
    }
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or value["schema_version"] != "scopebench.handoff.provenance.v1"
    ):
        raise ValueError("unsupported provenance receipt")
    if value["source_commit"] is not None and (
        not isinstance(value["source_commit"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", value["source_commit"])
    ):
        raise ValueError("invalid source commit receipt")
    if value["source_dirty"] is not None and not isinstance(value["source_dirty"], bool):
        raise ValueError("invalid source dirty-state receipt")
    if value["source_status"] not in {"clean", "dirty", "unknown_or_installed"}:
        raise ValueError("invalid source status receipt")
    expected_status = (
        "unknown_or_installed"
        if value["source_dirty"] is None
        else "dirty"
        if value["source_dirty"]
        else "clean"
    )
    if value["source_status"] != expected_status or (value["source_commit"] is None) != (
        value["source_dirty"] is None
    ):
        raise ValueError("source identity, dirty state and status disagree")
    if value["lock_sha256"] is not None and (
        not isinstance(value["lock_sha256"], str) or not SHA.fullmatch(value["lock_sha256"])
    ):
        raise ValueError("invalid dependency fingerprint")
    if not all(
        isinstance(value[k], str) and value[k].strip()
        for k in ("python", "python_implementation", "platform")
    ):
        raise ValueError("invalid runtime provenance")
    if not isinstance(value["runtime_packages"], dict) or not all(
        isinstance(k, str) and (v is None or isinstance(v, str) and v.strip())
        for k, v in value["runtime_packages"].items()
    ):
        raise ValueError("invalid runtime package receipt")
    if value["identity_and_independence_authenticated"] is not False:
        raise ValueError("provenance cannot authenticate participant identity")


def collection_receipt(run: dict, run_file: Path) -> dict:
    value = {
        key: run[key]
        for key in ("run_id", "roster_hash", "plan_hash", "plan", "plan_status", "registration")
    }
    value.update(
        schema_version="scopebench.handoff.collection_receipt.v1", run_sha256=file_hash(run_file)
    )
    return value


def validate_collection_receipt(value: Any, assignments: list[dict]) -> None:
    if value is None:
        return
    fields = {
        "schema_version",
        "run_id",
        "roster_hash",
        "plan_hash",
        "plan",
        "plan_status",
        "registration",
        "run_sha256",
    }
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or value["schema_version"] != "scopebench.handoff.collection_receipt.v1"
    ):
        raise ValueError("unsupported collection receipt")
    if not isinstance(value["run_id"], str) or not value["run_id"].strip():
        raise ValueError("collection receipt needs a run ID")
    if value["roster_hash"] != roster_digest(assignments):
        raise ValueError("report assignment roster differs from the sealed collection receipt")
    if value["plan"] is not None and not isinstance(value["plan"], dict):
        raise ValueError("collection plan must be an object or unknown")
    if value["plan_hash"] != (digest(value["plan"]) if value["plan"] is not None else None):
        raise ValueError("collection plan differs from its receipt")
    if (
        value["plan_status"] not in {"not_supplied", "supplied_local_plan"}
        or value["registration"] != "local_consistency_only_not_independent_registration"
    ):
        raise ValueError("unsupported collection-plan claim")
    if not isinstance(value["run_sha256"], str) or not SHA.fullmatch(value["run_sha256"]):
        raise ValueError("collection receipt needs the sealed run digest")


def provenance() -> dict[str, Any]:
    """Record useful source/environment facts without environment variables or paths."""
    root = Path(__file__).resolve().parents[2]
    packages: dict[str, str | None] = {}
    for name in ("scopebench", "pydantic", "fastapi", "starlette", "uvicorn"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    commit, dirty = None, None
    if (root / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain", "--untracked-files=normal"],
                    cwd=root,
                    text=True,
                    timeout=3,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
        except (OSError, subprocess.SubprocessError):
            commit, dirty = None, None
    return {
        "schema_version": "scopebench.handoff.provenance.v1",
        "source_commit": commit,
        "source_dirty": dirty,
        "source_status": "unknown_or_installed" if dirty is None else "dirty" if dirty else "clean",
        "lock_sha256": file_hash(root / "uv.lock") if (root / "uv.lock").is_file() else None,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.system(),
        "runtime_packages": packages,
        "identity_and_independence_authenticated": False,
    }


def initialize_run(assignment_paths: list[Path], out: Path, plan: Path | None = None) -> dict:
    """Seal the supplied full denominator before local recorded work begins."""
    from .analysis import analyze
    from .web import validated_assignment

    if not assignment_paths:
        raise ValueError("a run needs at least one prepared assignment")
    assignments, locations = [], {}
    for path in assignment_paths:
        path = path.resolve()
        assignment, _ = validated_assignment(path)
        Assignment.model_validate(assignment)
        session_path = path.parent / "session.json"
        if session_path.exists():
            value = read_json(session_path)
            if not isinstance(value, dict):
                raise ValueError(f"session input must be an object: {path.name}")
            parse_session(value)
            if value.get("events"):
                raise ValueError(f"seal the roster before recorded work: {path.name}")
        assignments.append(assignment)
        if assignment["assignment_id"] in locations:
            raise ValueError("duplicate assignment in run")
        locations[assignment["assignment_id"]] = str(path)
    analyze(assignments, [], [])
    plan_value = read_json(plan) if plan is not None else None
    if plan_value is not None and not isinstance(plan_value, dict):
        raise ValueError("collection plan must be a JSON object")
    payload = {
        "schema_version": "scopebench.handoff.run.v1",
        "run_id": uuid4().hex,
        "created_at": now(),
        "assignments": assignments,
        "assignment_locations": locations,
        "roster_hash": roster_digest(assignments),
        "plan": plan_value,
        "plan_hash": digest(plan_value) if plan_value is not None else None,
        "plan_status": "supplied_local_plan" if plan_value is not None else "not_supplied",
        "registration": "local_consistency_only_not_independent_registration",
        "provenance": provenance(),
    }

    def build(stage: Path) -> dict:
        atomic_new_json(stage / "run.json", payload)
        atomic_new_json(stage / "seal.json", {"run_sha256": file_hash(stage / "run.json")})
        (stage / "checks").mkdir()
        return payload

    return atomic_bundle(out, build)


def load_run(directory: Path) -> dict:
    root = directory.resolve()
    payload, seal = read_json(root / "run.json"), read_json(root / "seal.json")
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != "scopebench.handoff.run.v1"
    ):
        raise ValueError("unsupported run receipt")
    if not isinstance(seal, dict) or set(seal) != {"run_sha256"}:
        raise ValueError("invalid run seal")
    if seal["run_sha256"] != file_hash(root / "run.json"):
        raise ValueError("sealed run changed; retain the original and record a new plan")
    if not isinstance(payload.get("assignments"), list):
        raise ValueError("run assignments must be a list")
    if payload.get("roster_hash") != roster_digest(payload["assignments"]):
        raise ValueError("run roster does not match its seal")
    if payload.get("plan_hash") != (
        digest(payload["plan"]) if payload.get("plan") is not None else None
    ):
        raise ValueError("run plan does not match its seal")
    if not isinstance(payload.get("assignment_locations"), dict):
        raise ValueError("run assignment locations must be an object")
    if not all(isinstance(v, str) and v for v in payload["assignment_locations"].values()):
        raise ValueError("run assignment locations must be nonempty path strings")
    validate_provenance(payload.get("provenance"))
    ids = {Assignment.model_validate(a).assignment_id for a in payload["assignments"]}
    if len(ids) != len(payload["assignments"]) or ids != set(payload["assignment_locations"]):
        raise ValueError("run locations and assignment roster disagree")
    return payload


def run_records(directory: Path) -> tuple[list[dict], list[dict], list[dict]]:
    from .outcomes import parse_outcome

    run = load_run(directory)
    sessions = []
    for assignment in run["assignments"]:
        path = Path(run["assignment_locations"][assignment["assignment_id"]])
        if not path.is_file() or read_json(path) != assignment:
            raise ValueError(
                f"prepared assignment changed or is missing: {assignment['assignment_id']}"
            )
        session_path = path.parent / "session.json"
        if session_path.exists():
            value = read_json(session_path)
            session = parse_session(value)
            validate_assignment_binding(assignment, session)
            sessions.append(value)
    outcomes = []
    for path in sorted(
        [
            *(directory / "checks").glob("*.json"),
            *(directory / "assessment-attempts").glob("*/judgment.json"),
        ]
    ):
        if path.parent.name.startswith("."):
            continue
        try:
            value = read_json(path)
            parse_outcome(value, allow_fixture=True)
            outcomes.append(value)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return run["assignments"], sessions, outcomes


def run_assessment_attempts(directory: Path) -> list[dict]:
    """Load immutable audit segments; older runs simply have no attempt receipts."""
    from .assessment_attempts import parse_assessment_attempt

    root = directory / "assessment-attempts"
    attempts = []
    for path in sorted([*root.glob("*.json"), *root.glob("*/attempt.json")]):
        if path.parent.name.startswith("."):
            continue
        try:
            value = read_json(path)
            parse_assessment_attempt(value)
            attempts.append(value)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return attempts


def run_status(directory: Path) -> dict:
    from .analysis import analyze

    assignments, sessions, outcomes = run_records(directory)
    analyze(assignments, sessions, outcomes, assessment_attempts=run_assessment_attempts(directory))
    indexed = {s["assignment_id"]: s for s in sessions}
    rows = []
    for assignment in assignments:
        identity = assignment["assignment_id"]
        raw = indexed.get(identity)
        if raw is None:
            rows.append({"assignment_id": identity, "state": "missing_session", "next": "review"})
            continue
        state = derive(parse_session(raw))
        checks = [
            o
            for o in outcomes
            if o["assignment_id"] == identity
            and o.get("submission_id") == state.get("submission_id")
        ]
        automatic = any(o["evidence_kind"] in {"fixture", "automated_checks"} for o in checks)
        assessed = any(o["evidence_kind"] == "human_assessment" for o in checks)
        next_step = "recover" if state["active"] else "review"
        if state["status"] != "in_progress":
            next_step = (
                "verify" if not automatic else "assessor-packet" if not assessed else "report"
            )
        rows.append(
            {
                "assignment_id": identity,
                "state": state["status"],
                "submission_id": state.get("submission_id"),
                "timing_complete": state["timing_complete"],
                "automatic_record_found": automatic,
                "human_record_found": assessed,
                "next": next_step,
            }
        )
    return {
        "run_id": load_run(directory)["run_id"],
        "assigned_attempts": len(assignments),
        "attempts": rows,
        "checks_location": "checks/ (only evidence in this run directory is inspected)",
        "notice": "Presence of a check or assessment is not proof of acceptance or independence.",
    }


def criteria_for(case: dict) -> list[dict]:
    criteria = case["acceptance_criteria"]
    if isinstance(criteria, str):
        criteria = [criteria]
    if (
        not isinstance(criteria, list)
        or not criteria
        or not all(isinstance(c, str) and c.strip() for c in criteria)
    ):
        raise ValueError("task criteria must be nonempty text")
    return [
        {"criterion_id": f"criterion-{i}", "requirement": value}
        for i, value in enumerate(criteria, 1)
    ]


def assessor_packet(
    assignment: dict, session: Any, artifact: Path, out: Path, *, submission_id: str | None = None
) -> dict:
    from .study import case_by_id, load_study

    study = load_study(Path(assignment["study_dir"]))
    case = case_by_id(study, assignment["case_id"])
    state = derive(session)
    selected_submission = submission_id or state["submission_id"]
    roles = {p.actor_id: p.role for p in session.participants}
    clarifications: list[dict] = []
    questions: dict[str, int] = {}
    for event in session.events:
        if event.event_id == selected_submission:
            break
        if event.event_type == "question":
            questions[event.event_id] = len(clarifications)
            clarifications.append(
                {
                    "question": event.text,
                    "answer": None,
                    "respondent_role": None,
                }
            )
        elif event.event_type == "answer" and event.reference_id in questions:
            row = clarifications[questions[event.reference_id]]
            row["answer"] = event.text
            row["respondent_role"] = roles.get(event.actor_id)
    packet = {
        "schema_version": "scopebench.handoff.assessor_packet.v2",
        "assignment_id": assignment["assignment_id"],
        "session_id": session.session_id,
        "submission_id": selected_submission,
        "clarifications": clarifications,
        "clarification_limit": "Only recorded exchanges before the selected submission. Participant IDs are omitted. Quoted text may identify people. Role and authority are declarations.",
        "artifact_hash": file_hash(artifact),
        "title": case["title"],
        "task": case["task"],
        "criteria": criteria_for(case),
        "blinded_fields": ["condition_id", "handoff", "reviewer_id", "participant_ids"],
        "blinding_limit": "Public development cases are not protected from prior exposure.",
        "assessment_scope": "Blind study audit; ordinary operational sign-off remains recorded session work.",
    }
    raw = artifact.read_bytes()

    def build(stage: Path) -> dict:
        (stage / "submitted_solution.py").write_bytes(raw)
        atomic_new_json(stage / "packet.json", packet)
        atomic_new_json(
            stage / "criteria.template.json",
            [
                {"criterion_id": c["criterion_id"], "satisfied": None, "rationale": ""}
                for c in packet["criteria"]
            ],
        )
        return packet

    return atomic_bundle(out, build)


def export_evidence(
    report_dir: Path,
    work_root: Path | None,
    permission: Path | None,
    out: Path,
    *,
    summary_only: bool = False,
) -> dict:
    """Validate one private immutable input snapshot at the publication boundary."""
    from .cli import replay_report

    original = report_dir.resolve()
    expected = {
        "manifest.json",
        "report.json",
        "report.md",
        "inputs/assignments.json",
        "inputs/sessions.json",
        "inputs/verifications.json",
    }
    manifest = read_json(original / "manifest.json")
    if isinstance(manifest, dict) and manifest.get("schema_version") in {
        "scopebench.handoff.report_manifest.v4",
        "scopebench.handoff.report_manifest.v5",
    }:
        expected.add("inputs/assessment_attempts.json")
    actual = {p.relative_to(original).as_posix() for p in original.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("export requires exactly one complete report bundle")
    with tempfile.TemporaryDirectory(prefix="scopebench-export-snapshot-") as temporary:
        snapshot = Path(temporary)
        for relative in expected:
            source = original / relative
            if source.is_symlink() or any(
                parent.is_symlink()
                for parent in source.parents
                if parent != original and original in parent.parents
            ):
                raise ValueError("report snapshot cannot follow symlinks")
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        report = replay_report(snapshot)
        if summary_only:
            return _export_aggregate_summary(snapshot, report, permission, out)
        if work_root is None:
            raise ValueError(
                "full evidence export requires --work-root; use --summary-only for permitted aggregates"
            )
        return _export_snapshot(snapshot, work_root, permission, out)


def _export_aggregate_summary(
    report_dir: Path,
    report: dict,
    permission: Path | None,
    out: Path,
) -> dict:
    """Produce a deliberately limited disclosure from a replayed private snapshot."""
    consent = None if permission is None else read_json(permission)
    required = {
        "schema_version",
        "publication_authorized",
        "content_scope",
        "condition_ids",
        "report_manifest_sha256",
        "collection_closed",
        "authorization_reference",
    }
    if not isinstance(consent, dict) or set(consent) != required:
        raise ValueError(
            "summary-only export requires a complete explicit aggregate permission receipt"
        )
    if consent["schema_version"] != "scopebench.handoff.permission.v2":
        raise ValueError("summary-only export requires permission.v2")
    if (
        consent["publication_authorized"] is not True
        or consent["collection_closed"] is not True
        or consent["content_scope"] != "condition_aggregates_only"
    ):
        raise ValueError("permission must authorize closed-collection condition aggregates only")
    manifest_hash = file_hash(report_dir / "manifest.json")
    if consent["report_manifest_sha256"] != manifest_hash:
        raise ValueError("permission does not match the exact report manifest")
    permitted_conditions = consent["condition_ids"]
    if (
        not isinstance(permitted_conditions, list)
        or not all(isinstance(item, str) for item in permitted_conditions)
        or len(set(permitted_conditions)) != len(permitted_conditions)
        or set(permitted_conditions) != {c["condition_id"] for c in report["conditions"]}
    ):
        raise ValueError("permission condition scope must match every condition in the report")
    if (
        not isinstance(consent["authorization_reference"], str)
        or not consent["authorization_reference"].strip()
    ):
        raise ValueError("permission needs an actual authorization reference")
    # The allowlist is numeric, boolean or null. No dynamic role names, IDs,
    # free-text interpretation, plan, task title or source path is copied.
    fields = (
        "assigned_attempts",
        "recorded_sessions",
        "missing_sessions",
        "verified_completions",
        "independence_declared_completions",
        "automatic_check_passes",
        "human_assessed_completions",
        "verification_errors",
        "material_error_cases",
        "quality_assessed_cases",
        "quality_unknown_cases",
        "incorrect_acceptances",
        "unverified_resolved",
        "unresolved",
        "abandoned",
        "in_progress",
        "incomplete_timing_sessions",
        "corrected_intervals",
        "observed_operational_seconds_lower_bound",
        "measurement_seconds_lower_bound",
        "assessment_seconds_lower_bound",
        "assessment_time_unknown_records",
        "assessment_scheduling_unverified_records",
        "assessment_attempts",
        "incomplete_assessment_attempts",
        "unresolved_assessment_sets",
        "prior_submission_material_error_cases",
        "retained_submissions",
        "failed_or_unverified_work_seconds_lower_bound",
        "clarification_questions",
        "unanswered_questions",
        "assessment_scheduling_complete",
        "timing_complete",
        "total_active_human_minutes",
        "observed_active_human_minutes_lower_bound",
        "verified_completion_rate",
        "minutes_per_verified_outcome",
    )
    formats = {
        "ordinary": "Ordinary summary",
        "checklist": "Checklist",
        "evidence": "Evidence-linked handoff",
    }
    conditions = []
    for number, condition in enumerate(report["conditions"], 1):
        safe = {key: condition[key] for key in fields if key in condition}
        if any(
            value is not None and type(value) not in {int, float, bool} for value in safe.values()
        ):
            raise ValueError("aggregate allowlist contains a nonnumeric source field")
        conditions.append(
            {
                "condition_number": number,
                "format": formats.get(condition["condition_id"], f"Custom format {number}"),
                **safe,
            }
        )
    summary = {
        "schema_version": "scopebench.handoff.aggregate_summary.v1",
        "evidence_kind": report["evidence_kind"],
        "assigned_attempts": report["assigned_attempts"],
        "conditions": conditions,
        "identity_and_independence_authenticated": False,
        "source_manifest_sha256": manifest_hash,
    }
    disclosure = {
        "schema_version": "scopebench.handoff.aggregate_export.v1",
        "source_manifest_sha256": manifest_hash,
        "permission_receipt_digest": digest(consent),
        "permission_is_a_declaration_not_authenticated_consent": True,
        "content_classes": [
            "condition_aggregate_effort",
            "condition_aggregate_quality",
            "condition_aggregate_coverage",
        ],
        "omitted_content_classes": [
            "participant_and_assessor_ids",
            "assignment_session_and_submission_ids",
            "raw_condition_ids",
            "free_text",
            "interaction_text",
            "submitted_code",
            "raw_sessions",
            "raw_judgments",
            "raw_assessment_attempts",
            "task_and_study_material",
            "collection_plan",
            "machine_paths",
            "authorization_reference",
        ],
        "private_source_replay_possible_from_export": False,
        "notice": "This aggregate disclosure cannot reconstruct private source records or independently verify participant judgments. The manifest hash identifies the private snapshot. An authorized holder can replay that source separately. Aggregate disclosure permission does not establish timing validity, consent authenticity or an adoption decision. Small-group aggregates still require human disclosure review.",
    }
    rows = [
        "# ScopeBench aggregate disclosure",
        "",
        "These condition totals were derived from a replayed private report. Publication has not been performed.",
        "The export omits identities, free text, code and raw records. It cannot replay the private study.",
        "",
        "| Format | Assigned | Verified usable | Complete timing | Human minutes | Recorded lower bound in minutes |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for condition in conditions:
        total = condition.get("total_active_human_minutes")
        rows.append(
            f"| {condition['format']} | {condition['assigned_attempts']} | {condition['verified_completions']} | "
            f"{condition['timing_complete']} | {'Unknown' if total is None else total} | "
            f"{condition['observed_active_human_minutes_lower_bound']} |"
        )
    rows += [
        "",
        "Review summary.json for all permitted effort, quality and coverage counts.",
        "Unknown totals remain unknown. Numerical agreement and declared independence do not establish validated measurement.",
        "",
        f"Private source manifest SHA-256 `{manifest_hash}`.",
        "",
    ]

    def build(stage: Path) -> dict:
        atomic_new_json(stage / "summary.json", summary)
        atomic_new_json(stage / "disclosure.json", disclosure)
        (stage / "summary.md").write_text("\n".join(rows), encoding="utf-8")
        files = {path.name: file_hash(path) for path in sorted(stage.iterdir())}
        atomic_new_json(
            stage / "inventory.json",
            {
                "schema_version": "scopebench.handoff.aggregate_export_inventory.v1",
                "files": files,
            },
        )
        return {
            "files": len(files) + 1,
            "conditions": len(conditions),
            "evidence_kind": report["evidence_kind"],
            "content_scope": "condition_aggregates_only",
        }

    return atomic_bundle(out, build)


def _export_snapshot(report_dir: Path, work_root: Path, permission: Path | None, out: Path) -> dict:
    """Export only with explicit permission for observed identities/text/code.

    No original is edited. Machine-specific preparation paths are removed from
    the derived report; the redaction receipt retains their source file hashes.
    """
    from .study import case_by_id, load_study
    from .web import submitted_artifact, validated_assignment

    from .analysis import analyze

    assignments = read_json(report_dir / "inputs" / "assignments.json")
    sessions = read_json(report_dir / "inputs" / "sessions.json")
    outcomes = read_json(report_dir / "inputs" / "verifications.json")
    attempts_path = report_dir / "inputs" / "assessment_attempts.json"
    attempts = read_json(attempts_path) if attempts_path.exists() else []
    report = analyze(assignments, sessions, outcomes, assessment_attempts=attempts)
    observed = report["evidence_kind"] == "observed"
    actors = {p["actor_id"] for s in sessions for p in s["participants"]}
    actors |= {a["participant_id"] for a in assignments}
    actors |= {p["actor_id"] for a in assignments for p in a.get("participants", [])}
    actors |= {o["assessor_id"] for o in outcomes if o.get("assessor_id")}
    actors |= {a["assessor_id"] for a in attempts}
    consent = None if permission is None else read_json(permission)
    permission_reference = "authored_fixture"
    if observed:
        required = {
            "schema_version",
            "publication_authorized",
            "participant_ids",
            "include_interactions",
            "include_artifacts",
            "include_judgments",
            "include_study_material",
            "include_collection_plan",
            "collection_closed",
            "authorization_reference",
        }
        if not isinstance(consent, dict) or set(consent) != required:
            raise ValueError("observed export requires a complete explicit permission receipt")
        if consent["schema_version"] != "scopebench.handoff.permission.v1":
            raise ValueError("unsupported permission receipt")
        if any(
            consent[k] is not True
            for k in (
                "publication_authorized",
                "include_interactions",
                "include_artifacts",
                "include_judgments",
                "include_study_material",
                "include_collection_plan",
                "collection_closed",
            )
        ):
            raise ValueError(
                "permission must explicitly cover every exported content class; prepare a separately redacted dataset otherwise"
            )
        if (
            not isinstance(consent["participant_ids"], list)
            or set(consent["participant_ids"]) != actors
        ):
            raise ValueError(
                "permission participant roster must match exported actors and assessors"
            )
        authorization_reference = consent["authorization_reference"]
        if not isinstance(authorization_reference, str) or not authorization_reference.strip():
            raise ValueError("permission needs an actual authorization reference")
        permission_reference = authorization_reference
    locations: dict[str, Path] = {}
    for path in work_root.rglob("assignment.json"):
        if path.is_symlink():
            continue
        value = read_json(path)
        identity = value.get("assignment_id") if isinstance(value, dict) else None
        if identity:
            if identity in locations:
                raise ValueError(f"duplicate work assignment: {identity}")
            locations[identity] = path
    by_id = {a["assignment_id"]: a for a in assignments}
    captured: list[tuple[str, bytes]] = []
    tasks: list[dict[str, Any]] = []
    studies: dict[str, Path] = {}
    for assignment in assignments:
        prepared_path = locations.get(assignment["assignment_id"])
        if prepared_path is None:
            raise ValueError(f"missing prepared task for {assignment['assignment_id']}")
        actual, _ = validated_assignment(prepared_path)
        if roster_digest([actual]) != roster_digest([assignment]):
            raise ValueError("prepared task does not match report assignment")
        study = load_study(Path(actual["study_dir"]))
        case = case_by_id(study, actual["case_id"])
        studies[actual["study_hash"]] = study["study_dir"]
        tasks.append(
            {
                "assignment_id": actual["assignment_id"],
                "case_id": actual["case_id"],
                "case_hash": actual["case_hash"],
                "study_hash": actual["study_hash"],
                "task": case["task"],
                "criteria": criteria_for(case),
                "grader_path": case["grader_path"],
                "grader_hash": file_hash(study["study_dir"] / case["grader_path"]),
            }
        )
    for raw_session in sessions:
        session = parse_session(raw_session)
        assignment = by_id[session.assignment_id]
        session_work_path = locations.get(session.assignment_id)
        if session_work_path is None:
            raise ValueError(f"missing work directory for {session.assignment_id}")
        actual, _ = validated_assignment(session_work_path)
        for key in ("assignment_id", "case_hash", "condition_hash", "study_hash", "source_hash"):
            if actual[key] != assignment[key]:
                raise ValueError("work artifact does not match report assignment")
        validate_assignment_binding(actual, session)
        state = derive(session)
        for submission in state.get("submissions", []):
            digest_value = submission.get("artifact_hash")
            if digest_value:
                artifact = submitted_artifact(session_work_path, actual, digest_value)
                captured.append((digest_value, artifact.read_bytes()))

    def build(stage: Path) -> dict:
        import shutil
        from .cli import write_report

        sanitized = [
            {k: v for k, v in a.items() if k not in {"study_dir", "artifact_path"}}
            for a in assignments
        ]
        collection = read_json(report_dir / "manifest.json")["collection_receipt"]
        write_report(
            sanitized,
            sessions,
            outcomes,
            stage / "report",
            collection_receipt=collection,
            assessment_attempts=attempts,
        )
        artifact_dir = stage / "artifacts"
        artifact_dir.mkdir()
        for digest_value, raw in captured:
            target = artifact_dir / (digest_value + ".py")
            if target.exists() and target.read_bytes() != raw:
                raise ValueError("content-addressed artifact collision")
            target.write_bytes(raw)
        atomic_new_json(stage / "tasks.json", tasks)
        for study_hash, path in studies.items():
            shutil.copytree(
                path,
                stage / "studies" / study_hash,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        disclosure = {
            "schema_version": "scopebench.handoff.export.v1",
            "evidence_kind": report["evidence_kind"],
            "permission_reference": permission_reference,
            "permission_is_a_declaration_not_authenticated_consent": True,
            "redactions": [
                {
                    "record": a["assignment_id"],
                    "removed_fields": [k for k in ("study_dir", "artifact_path") if k in a],
                }
                for a in assignments
            ],
            "original_input_hashes": {
                p.name: file_hash(p) for p in (report_dir / "inputs").glob("*.json")
            },
            "content_classes": [
                "pseudonymous_actor_ids",
                "interaction_text",
                "submitted_code",
                "judgments",
                "frozen_study_material",
                "collection_plan",
            ],
            "notice": "Private originals are unchanged. Only machine-specific preparation path fields are removed from derived report inputs. Other authorized content is preserved; review free text for sensitive content before any publication. Independent reproduction remains a separate event.",
            "provenance": provenance(),
        }
        atomic_new_json(stage / "disclosure.json", disclosure)
        files = {
            p.relative_to(stage).as_posix(): file_hash(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        atomic_new_json(
            stage / "inventory.json",
            {"schema_version": "scopebench.handoff.export_inventory.v1", "files": files},
        )
        return {
            "files": len(files),
            "artifacts": len({x[0] for x in captured}),
            "evidence_kind": report["evidence_kind"],
        }

    return atomic_bundle(out, build)
