"""Local recording with bound work operations, captured bytes and explicit recovery."""

from __future__ import annotations

from contextlib import asynccontextmanager

import hashlib
import json
import math
import os
import tempfile
import re
import secrets
import time
from pathlib import Path
from typing import get_args
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import ValidationError

from .quickstart import workspace_link
from .recorder import Recorder
from .records import Activity, Assignment, IDENTIFIER
from .storage import atomic_new_bytes, atomic_new_json
from .study import case_by_id, case_hash, digest, file_hash, load_study, participant_view, read_json

# Notes may contain up to 8,000 Unicode characters; the complete action is
# bounded independently so malformed input cannot allocate an unbounded body.
_TEXT_LIMIT = 8000
_BODY_LIMIT = 524288
_DRAFT_LIMIT = 65536
_CONTINUITY_SECONDS = 15.0
_FIELDS = {
    "attach": set(),
    "reveal": set(),
    "preview": set(),
    "continue": {"target"},
    "save-draft": {"source", "expected_artifact_hash"},
    "start": {"activity"},
    "switch": {"activity"},
    "pause": set(),
    "heartbeat": set(),
    "question": {"text"},
    "answer": {"question_id", "text"},
    "recover": set(),
    "correct": {"interval_id", "start", "end", "reason"},
    "coverage": {"activity", "coverage", "reason"},
    "confirm-recorded": set(),
    "reopen": {"reason"},
    "submit": {"status"},
}


def _monotonic() -> float:
    return time.monotonic()


def _wall_time() -> float:
    return time.time()


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, child in pairs:
        if key in value:
            raise ValueError("An action cannot contain duplicate JSON fields.")
        value[key] = child
    return value


def _invalid_constant(value: str) -> None:
    raise ValueError("Action numbers must be finite.")


async def _action_body(request: Request) -> dict:
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > _BODY_LIMIT:
            raise ValueError("The action exceeds 512 KiB. Shorten the draft and try again.")
        data.extend(part)
    try:
        body = json.loads(data, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError(
            "Send a valid JSON action with unique fields and finite numbers."
        ) from None
    if not isinstance(body, dict):
        raise ValueError("The action must be a JSON object.")
    operation = body.get("action")
    if not isinstance(operation, str) or operation not in _FIELDS:
        raise ValueError("Choose an available recorder action.")
    common = {"action", "client_id", "operation_id", "expected_revision", "actor_id"}
    optional = {"reason", "expected_artifact_hash"} if operation == "submit" else set()
    if set(body) - common - _FIELDS[operation] - optional or _FIELDS[operation] - set(body):
        raise ValueError("The action has missing or unsupported fields.")
    for key in ("client_id", "operation_id"):
        if not isinstance(body.get(key), str) or not re.fullmatch(IDENTIFIER, body[key]):
            raise ValueError(f"{key} must be a recorder identifier of at most 96 characters.")
    if type(body.get("expected_revision")) is not int or body["expected_revision"] < 0:
        raise ValueError("expected_revision must be a nonnegative integer.")
    needs_actor = operation not in {"attach", "recover", "submit", "continue"}
    if needs_actor or "actor_id" in body:
        if not isinstance(body.get("actor_id"), str) or not re.fullmatch(
            IDENTIFIER, body["actor_id"]
        ):
            raise ValueError("Choose a recorded participant for this action.")
    if "source" in body and (
        not isinstance(body["source"], str) or len(body["source"].encode("utf-8")) > _DRAFT_LIMIT
    ):
        raise ValueError("A saved code draft must be UTF-8 text of at most 64 KiB.")
    if "target" in body and body["target"] not in {"finish", "assess", "reference", "summary"}:
        raise ValueError("Choose checks, assessment, observation or a saved result.")
    if "activity" in body and body["activity"] not in get_args(Activity):
        raise ValueError("Choose an available work stage.")
    if "status" in body and (
        not isinstance(body["status"], str)
        or body["status"] not in {"resolved", "unresolved", "abandoned"}
    ):
        raise ValueError("Choose resolved, unresolved or abandoned.")
    if "coverage" in body and (
        not isinstance(body["coverage"], str)
        or body["coverage"] not in {"recorded", "not_applicable", "unknown"}
    ):
        raise ValueError("Choose recorded, not applicable or unknown coverage.")
    for key in ("text", "reason"):
        if key in body and (
            not isinstance(body[key], str) or not body[key].strip() or len(body[key]) > _TEXT_LIMIT
        ):
            raise ValueError(f"{key} needs a nonempty note of at most 8,000 characters.")
    if "expected_artifact_hash" in body and (
        not isinstance(body["expected_artifact_hash"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", body["expected_artifact_hash"])
    ):
        raise ValueError("Refresh and preview the saved file before capture.")
    for key in ("question_id", "interval_id"):
        if key in body and (
            not isinstance(body[key], str) or not re.fullmatch(IDENTIFIER, body[key])
        ):
            raise ValueError(f"Choose a recorded {key.removesuffix('_id')}.")
    for key in ("start", "end"):
        if key in body and (
            type(body[key]) not in {int, float} or not math.isfinite(body[key]) or body[key] < 0
        ):
            raise ValueError("Correction times must be finite nonnegative numbers.")
    return body


def _workspace_root(assignment_path: Path) -> Path:
    workspace = assignment_path.parent.resolve() / "workspace"
    if workspace.is_symlink() or workspace.resolve() != workspace:
        raise ValueError(
            "workspace must stay inside the prepared assignment; symlinks are unsupported"
        )
    return workspace


def artifact_path(assignment_path: Path, assignment: dict) -> Path:
    """Only a regular prepared workspace file can be read or submitted."""
    relative = Path(assignment["artifact_path"])
    workspace = _workspace_root(assignment_path)
    root = assignment_path.parent.resolve()
    if relative.is_absolute() or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("artifact_path must be a relative prepared workspace path")
    # macOS temp paths can reach the same prepared root through /var and
    # /private/var. Only links within that root redefine the artifact boundary.
    unresolved = root / relative
    path = unresolved.resolve()
    if (
        unresolved.is_symlink()
        or not path.is_relative_to(workspace)
        or any(
            parent.is_symlink()
            for parent in unresolved.parents
            if parent != root and parent.is_relative_to(root)
        )
    ):
        raise ValueError("submitted artifact must be a file inside the prepared workspace")
    if not path.is_file():
        raise FileNotFoundError("the prepared workspace file is missing or is not a regular file")
    return path


def _artifact_bytes(path: Path) -> bytes:
    with path.open("rb") as handle:
        data = handle.read(65537)
    if len(data) > 65536:
        raise ValueError("development artifacts must be at most 64 KiB")
    return data


def checkpoint_artifact(assignment_path: Path, assignment: dict) -> str:
    """Publish complete immutable bytes before any event refers to the blob."""
    return _publish_artifact_bytes(
        assignment_path, _artifact_bytes(artifact_path(assignment_path, assignment))
    )


def _replace_workspace_bytes(path: Path, data: bytes) -> None:
    """Replace only the already validated editable file, preserving artifact snapshots."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".scopebench-draft-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _publish_artifact_bytes(assignment_path: Path, data: bytes) -> str:
    fingerprint = hashlib.sha256(data).hexdigest()
    directory = assignment_path.parent / "artifacts"
    if directory.is_symlink():
        raise ValueError("artifact history directory cannot be a symlink")
    directory.mkdir(exist_ok=True)
    target = directory / (fingerprint + ".py")
    if target.is_symlink():
        raise ValueError("artifact history file cannot be a symlink")
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("stored artifact conflicts with its content hash")
        return fingerprint
    try:
        atomic_new_bytes(target, data)
    except FileExistsError:
        if target.is_symlink() or target.read_bytes() != data:
            raise ValueError("stored artifact conflicts with its content hash") from None
    return fingerprint


def _optional_checkpoint(
    assignment_path: Path, assignment: dict, *, required: bool = False
) -> str | None:
    # A missing/unreadable working file must not trap an abandoned attempt.
    # Publication failures remain distinct: if capture storage fails after this
    # preflight, the semantic event transaction has not committed.
    try:
        _artifact_bytes(artifact_path(assignment_path, assignment))
    except (ValueError, OSError):
        if required:
            raise ValueError("resolved submission requires a readable prepared artifact") from None
        return None
    return checkpoint_artifact(assignment_path, assignment)


def submitted_artifact(assignment_path: Path, assignment: dict, fingerprint: str) -> Path:
    """Use captured submitted bytes even when the working file changes later."""
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("invalid submitted artifact hash")
    directory = assignment_path.parent / "artifacts"
    target = directory / (fingerprint + ".py")
    if directory.is_symlink() or target.is_symlink():
        raise ValueError("stored submitted artifact cannot be a symlink")
    if target.exists():
        if (
            not target.is_file()
            or hashlib.sha256(_artifact_bytes(target)).hexdigest() != fingerprint
        ):
            raise ValueError("stored submitted artifact changed")
        return target
    # Programmatic recorders may retain a matching working file only. Never
    # substitute different bytes when no capture is available.
    path = artifact_path(assignment_path, assignment)
    if hashlib.sha256(_artifact_bytes(path)).hexdigest() != fingerprint:
        raise ValueError("current artifact does not match the submitted artifact hash")
    return path


def validated_assignment(assignment_path: Path) -> tuple[dict, dict]:
    assignment_path = assignment_path.resolve()
    assignment = read_json(assignment_path)
    if not isinstance(assignment, dict):
        raise ValueError("assignment input must be a JSON object")
    Assignment.model_validate(assignment)
    study = load_study(Path(assignment["study_dir"]))
    participant = read_json(assignment_path.parent / "participant.json")
    expected = participant_view(study, assignment["case_id"], assignment["condition_id"])
    if participant != expected:
        raise ValueError("participant material changed after assignment")
    if (
        assignment["source_hash"]
        != file_hash(study["study_dir"] / case_by_id(study, assignment["case_id"])["source_path"])
        or assignment["case_hash"] != case_hash(study, assignment["case_id"])
        or assignment["study_hash"] != study["study_hash"]
        or assignment["condition_hash"]
        != digest({"condition": assignment["condition_id"], "packet": expected})
    ):
        raise ValueError("assignment is not bound to the current frozen study and handoff")
    return assignment, participant


def _next_action(saved: dict, ownership: str, recovery: bool, context: dict | None) -> dict:
    """Describe one useful continuation without changing the saved recording."""

    def choice(target: str, title: str, detail: str, **values: str) -> dict:
        return {"target": target, "title": title, "detail": detail, **values}

    if ownership != "current":
        return choice(
            "takeover",
            "Connect this console",
            "Use the current page or deliberately take control before recording.",
        )
    if recovery:
        return choice(
            "recover",
            "Recover the saved checkpoints",
            "Uncertain time stays outside confirmed work.",
        )
    active = saved["active"]
    if active:
        row = active[0]
        return choice(
            "pause",
            f"{row['actor_id']} is recording {row['activity']}",
            "Continue the work, or pause this person before changing their coverage or capturing a file.",
            actor_id=row["actor_id"],
            activity=row["activity"],
        )
    if saved["status"] == "in_progress":
        if any(
            row["actor_id"] == saved["reviewer_id"]
            and row["activity"] in {"review", "verification", "clarification", "repair", "recheck"}
            for row in saved["intervals"]
        ):
            return choice(
                "preview",
                "Preview the saved file",
                "Save your editor changes, inspect the exact bytes, then choose a disposition.",
                actor_id=saved["reviewer_id"],
            )
        required = saved.get("work_requirements", [])
        row = next(
            (
                r
                for r in required
                if r["activity"] == "preparation"
                and not any(
                    i["actor_id"] == r["actor_id"] and i["activity"] == r["activity"]
                    for i in saved["intervals"]
                )
            ),
            None,
        )
        row = row or {"actor_id": saved["reviewer_id"], "activity": "review"}
        return choice(
            "start",
            "Start the first person's work",
            "Select the actual person and stage before work begins.",
            **row,
        )
    coverage = saved.get("work_coverage", [])
    missing = next(
        (
            r
            for r in coverage
            if r.get("coverage") == "unknown" and not r.get("declaration_event_id")
        ),
        None,
    )
    if missing:
        return choice(
            "coverage-status",
            f"Review {missing['actor_id']}'s {missing['activity']} coverage",
            "A saved result can still have unknown effort. Check this stage or leave it explicitly unknown.",
            actor_id=missing["actor_id"],
            activity=missing["activity"],
        )
    commands = (context or {}).get("next_commands", {})
    if commands.get("finish"):
        return choice(
            "next-steps",
            "Continue checks and ordinary sign-off",
            "Use Continue to checks on the saved receipt. Explicitly unknown work remains unknown.",
        )
    return choice(
        "receipt-heading",
        "Inspect the saved submission",
        "Submission retains the candidate. Checks and independent human acceptance still need their own evidence.",
    )


def create_app(
    assignment_path: Path,
    session_path: Path | None = None,
    respondent: str | None = None,
    *,
    recording_context: dict | None = None,
) -> FastAPI:
    assignment_path = assignment_path.resolve()
    assignment, packet = validated_assignment(assignment_path)
    participant = {
        key: packet[key]
        for key in (
            "case_id",
            "condition_id",
            "title",
            "task",
            "handoff",
            "available_evidence",
            "acceptance_criteria",
            "criterion_ids",
            "execution_contract",
            "source",
        )
        if key in packet
    }
    _workspace_root(assignment_path)
    try:
        artifact_path(assignment_path, assignment)
    except FileNotFoundError:
        pass  # Missing work must still be recordable as unresolved/abandoned.
    session_path = session_path or assignment_path.parent / "session.json"
    existed = session_path.exists()
    if existed:
        recorder = Recorder(session_path, assignment=assignment)
        initial = recorder.snapshot()
        if respondent is not None:
            registered = {
                p["actor_id"] for p in initial["participants"] if p["role"] == "respondent"
            }
            if registered != {respondent}:
                raise ValueError(
                    "requested respondent does not match the recorded session; "
                    "resume with its registered respondent or prepare an amended assignment"
                )
    else:
        participants = [
            dict(p)
            for p in (
                assignment.get("participants")
                or [{"actor_id": assignment["participant_id"], "role": "reviewer"}]
            )
        ]
        if respondent is not None:
            respondent_entries = [p for p in participants if p["actor_id"] == respondent]
            if respondent_entries and respondent_entries != [
                {"actor_id": respondent, "role": "respondent"}
            ]:
                raise ValueError(
                    "respondent and other participant roles must have distinct actor IDs"
                )
            if not respondent_entries:
                raise ValueError(
                    "respondent is not in the planned assignment; prepare with a work plan "
                    "containing that respondent before collecting work"
                )
        recorder = Recorder.create(
            session_path, assignment, participants, evidence_kind=assignment["evidence_kind"]
        )
        recorder = Recorder(session_path, assignment=assignment)
    token = secrets.token_urlsafe(32)
    from .workspace import LocalWorkspaces

    recording_directory = (
        Path(recording_context["recording_directory"]) if recording_context else None
    )
    workspace_root = (
        recording_directory.parent.parent
        if recording_directory and recording_directory.parent.name == "record"
        else recording_directory
    )
    launcher = LocalWorkspaces(workspace_root) if workspace_root else None
    snapshots: dict[str, Path] = {}
    continuations: dict[str, tuple[str, str, dict]] = {}

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if launcher is not None:
                launcher.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.launcher = launcher
    app.state.token = token
    app.state.recorder = recorder
    app.state.recovery_required = bool(existed and recorder.snapshot().get("active"))
    app.state.attached_client = None
    app.state.recovery_reason = "restart" if app.state.recovery_required else None
    app.state.last_contact = None
    app.state.last_contact_wall = None
    # Attach has no study event. Its in-process receipts prevent a lost
    # old attach response from taking ownership back after another page attached.
    attach_receipts: dict[str, tuple[str, str]] = {}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        try:
            host = urlsplit("http://" + request.headers.get("host", "")).hostname
        except ValueError:
            host = None
        origin = request.headers.get("origin")
        error = None
        if host not in {"127.0.0.1", "localhost"}:
            error = {"code": "local_host_required", "message": "local Host required"}
        elif origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            error = {"code": "same_origin_required", "message": "same Origin required"}
        elif request.method != "GET" and not secrets.compare_digest(
            request.headers.get("x-scopebench-token", ""), token
        ):
            error = {
                "code": "session_token_expired",
                "message": "This page has an old session token. Reload the page to reconnect before continuing.",
            }
        response = (
            JSONResponse({"detail": error}, status_code=403) if error else await call_next(request)
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def page():
        html = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
        return HTMLResponse(workspace_link(html.replace("__SESSION_TOKEN__", token)))

    def contact_gap() -> float | None:
        if app.state.last_contact is None:
            return None
        return max(
            0.0,
            _monotonic() - float(app.state.last_contact),
            _wall_time() - float(app.state.last_contact_wall),
        )

    def notice_contact_gap(saved: dict) -> None:
        gap = contact_gap()
        if (
            saved["active"]
            and gap is not None
            and (
                gap > _CONTINUITY_SECONDS
                or abs(
                    (_wall_time() - app.state.last_contact_wall)
                    - (_monotonic() - app.state.last_contact)
                )
                > 2.0
            )
        ):
            app.state.recovery_required = True
            app.state.recovery_reason = app.state.recovery_reason or "contact_gap"

    def state(
        result: dict | None = None, *, client_id: str | None = None, material: str | None = None
    ):
        saved = result or recorder.snapshot()
        notice_contact_gap(saved)
        artifact, artifact_error = None, None
        captured = saved["status"] != "in_progress" and saved.get("submitted_artifact_hash")
        try:
            path = (
                submitted_artifact(assignment_path, assignment, saved["submitted_artifact_hash"])
                if captured
                else artifact_path(assignment_path, assignment)
            )
            artifact = _artifact_bytes(path).decode("utf-8")
        except (ValueError, OSError, UnicodeError) as exc:
            artifact_error = str(exc)
        confirmed_work = []
        for active in saved["active"]:
            checkpoint = next(
                event
                for event in reversed(saved["events"])
                if event["actor_id"] == active["actor_id"]
                and event["event_type"] in {"start", "heartbeat"}
            )
            duration = (
                checkpoint["at"] - active["start"]
                if active["clock_id"] is None
                else checkpoint["monotonic_at"] - active["monotonic_start"]
            )
            confirmed_work.append(
                {
                    "actor_id": active["actor_id"],
                    "activity": active["activity"],
                    "start": active["start"],
                    "checkpoint_at": checkpoint["at"],
                    "duration_seconds": duration,
                }
            )
        owner = app.state.attached_client
        ownership = "unattached" if owner is None else "current" if client_id == owner else "other"
        gap = contact_gap() if saved["active"] else None
        return {
            # The ordinary state response contains no task or source bytes.
            # A token-protected, current-writer action deliberately returns them.
            "participant": participant if material in {"reveal", "draft"} else {},
            "session": saved,
            "stage_specific_questions": assignment["study_id"] == "software_handoff_pilot_v2",
            "artifact": artifact if material in {"reveal", "preview", "draft"} else None,
            "artifact_hash": hashlib.sha256(artifact.encode()).hexdigest()
            if artifact is not None
            else None,
            "material": material,
            "next_action": _next_action(
                saved, ownership, app.state.recovery_required, recording_context
            ),
            "artifact_name": assignment["artifact_path"],
            "workspace_file": str(assignment_path.parent / assignment["artifact_path"]),
            "workspace_directory": str(_workspace_root(assignment_path)),
            "artifact_source": "submitted" if captured else "workspace",
            "artifact_error": artifact_error,
            "ownership": ownership,
            "writable": ownership == "current" and not app.state.recovery_required,
            "recovery_required": app.state.recovery_required,
            "recovery_reason": app.state.recovery_reason,
            "last_confirmed_at": max(
                [item["checkpoint_at"] for item in confirmed_work]
                + [item["end"] for item in saved["intervals"]],
                default=None,
            ),
            "confirmed_work": confirmed_work,
            "confirmed_seconds": sum(item["duration_seconds"] for item in saved["intervals"])
            + sum(item["duration_seconds"] for item in confirmed_work),
            "continuity_gap_seconds": gap,
            "continuity_limit_seconds": _CONTINUITY_SECONDS,
            "action_limits": {
                "body_bytes": _BODY_LIMIT,
                "note_characters": _TEXT_LIMIT,
                "draft_bytes": _DRAFT_LIMIT,
            },
            **(recording_context or {}),
        }

    @app.get("/api/state")
    def get_state(client_id: str | None = None):
        try:
            with recorder.transaction():
                return state(client_id=client_id)
        except (ValueError, OSError) as exc:
            raise HTTPException(409, {"code": "recording_conflict", "message": str(exc)}) from exc

    @app.get("/snapshot/{identifier}/{filename:path}")
    def snapshot_file(identifier: str, filename: str):
        report = snapshots.get(identifier)
        if report is None:
            raise HTTPException(404, "Saved result not found.")
        allowed = {
            "report.md",
            "report.json",
            "manifest.json",
            "inputs/assignments.json",
            "inputs/sessions.json",
            "inputs/verifications.json",
            "inputs/assessment_attempts.json",
        }
        if filename == "summary.html":
            path = report.with_name(report.name + "-summary.html")
        elif filename.startswith(report.name + "/") and filename[len(report.name) + 1 :] in allowed:
            path = report / filename[len(report.name) + 1 :]
        else:
            raise HTTPException(404, "Saved evidence file not found.")
        if path.is_symlink() or path.resolve() != path.absolute() or not path.is_file():
            raise HTTPException(404, "Saved evidence file not found.")
        return FileResponse(path)

    @app.post("/api/action")
    async def action(request: Request):
        try:
            body = await _action_body(request)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise HTTPException(400, {"code": "invalid_action", "message": str(exc)}) from exc
        try:
            operation = body["action"]
            client_id = body["client_id"]
            intent = {
                key: value
                for key, value in body.items()
                if key not in {"operation_id", "expected_revision", "client_id"}
            }
            request_hash = hashlib.sha256(
                json.dumps(intent, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            options = {
                "operation_id": body["operation_id"],
                "expected_revision": body["expected_revision"],
                "request_hash": request_hash,
            }
            with recorder.transaction():
                saved = recorder.snapshot()
                notice_contact_gap(saved)

                def refusal(code: str, message: str):
                    raise HTTPException(
                        409, {"code": code, "message": message, "state": state(client_id=client_id)}
                    )

                if operation != "attach" and client_id != app.state.attached_client:
                    refusal(
                        "stale_client",
                        "Another page owns this recording. Explicitly reconnect this page before writing.",
                    )
                continuation = continuations.get(body["operation_id"])
                if continuation is not None:
                    if continuation[:2] != (client_id, request_hash):
                        refusal(
                            "recording_conflict",
                            "This operation ID belongs to another continuation.",
                        )
                    return {**state(client_id=client_id), "launch": continuation[2]}
                control_receipt = attach_receipts.get(body["operation_id"])
                if control_receipt is not None:
                    if control_receipt != (client_id, request_hash):
                        raise ValueError(
                            "operation identifier was already used for different content"
                        )
                    if client_id != app.state.attached_client:
                        refusal(
                            "stale_client",
                            "This old connection was replaced. Reconnect explicitly.",
                        )
                    return state(client_id=client_id)
                previous = recorder.replay_operation(body["operation_id"], request_hash)
                if previous is not None:
                    # A receipt is safe to reconcile even after a contact gap,
                    # but it must never clear the pending recovery decision.
                    return state(
                        previous,
                        client_id=client_id,
                        material="draft"
                        if operation == "save-draft"
                        and any(
                            row["actor_id"] == assignment["participant_id"]
                            and row["activity"]
                            in {"review", "verification", "clarification", "repair", "recheck"}
                            for row in saved["active"]
                        )
                        else None,
                    )
                if body["expected_revision"] != saved["revision"]:
                    refusal(
                        "recording_conflict",
                        "The session revision changed. Refresh before continuing.",
                    )
                if operation in {"reveal", "preview"}:
                    if app.state.recovery_required:
                        refusal(
                            "recovery_required",
                            "Recover the saved checkpoints before inspecting task material.",
                        )
                    if body.get("actor_id") != assignment["participant_id"]:
                        raise ValueError(
                            "Select the assigned reviewer before inspecting task material."
                        )
                    if operation == "reveal" and not any(
                        row["actor_id"] == assignment["participant_id"]
                        and row["activity"]
                        in {"review", "verification", "clarification", "repair", "recheck"}
                        for row in saved["active"]
                    ):
                        raise ValueError(
                            "Start the assigned reviewer's review, verification, clarification, repair or recheck before reveal."
                        )
                    if operation == "preview":
                        if saved["status"] == "in_progress" and not any(
                            row["actor_id"] == assignment["participant_id"]
                            and row["activity"]
                            in {"review", "verification", "clarification", "repair", "recheck"}
                            for row in [*saved["intervals"], *saved["active"]]
                        ):
                            raise ValueError(
                                "The assigned reviewer must start their review before inspecting the saved draft."
                            )
                    return state(client_id=client_id, material=operation)
                if operation == "attach":
                    if saved["active"] and client_id != app.state.attached_client:
                        app.state.recovery_required = True
                        app.state.recovery_reason = app.state.recovery_reason or "page_changed"
                    app.state.attached_client = client_id
                    app.state.last_contact = _monotonic()
                    app.state.last_contact_wall = _wall_time()
                    attach_receipts[body["operation_id"]] = (client_id, request_hash)
                    return state(client_id=client_id)
                if app.state.recovery_required and operation != "recover":
                    refusal(
                        "recovery_required",
                        "Recording continuity is uncertain. Recover through the last confirmed "
                        "checkpoint, then correct any known omitted work with a reason.",
                    )
                actor = body.get("actor_id", "")
                if operation == "continue":
                    if launcher is None or recording_context is None:
                        raise ValueError(
                            "Continue from this assignment's original recording workspace."
                        )
                    if saved["active"] or saved["status"] == "in_progress":
                        raise ValueError(
                            "Pause all people and capture the candidate before continuing."
                        )
                    from .record import publish_report

                    directory = Path(recording_context["recording_directory"])
                    target = body["target"]
                    if target in {"summary", "reference"}:
                        # Each publication retains the same-run evidence in a fresh snapshot.
                        report = publish_report(directory)
                        if target == "summary":
                            key = body["operation_id"]
                            snapshots.setdefault(key, report)
                            launch = {"url": f"/snapshot/{key}/summary.html", "action": target}
                        else:
                            launch = launcher.start("reference", report=report)
                    else:
                        launch = launcher.start(target, directory=directory)
                    continuations[body["operation_id"]] = (client_id, request_hash, launch)
                    return {**state(client_id=client_id), "launch": launch}
                result = None
                if operation == "save-draft":
                    if actor != assignment["participant_id"] or saved["status"] != "in_progress":
                        raise ValueError(
                            "Only the assigned reviewer can save an editable draft during open work."
                        )
                    if not any(
                        row["actor_id"] == actor
                        and row["activity"]
                        in {"review", "verification", "clarification", "repair", "recheck"}
                        for row in saved["active"]
                    ):
                        raise ValueError(
                            "Start the reviewer's work before editing so review and repair time is recorded."
                        )
                    path = artifact_path(assignment_path, assignment)
                    before = body["expected_artifact_hash"]
                    data = body["source"].encode("utf-8")
                    after = hashlib.sha256(data).hexdigest()
                    intents = assignment_path.parent / "draft-operations"
                    if intents.is_symlink():
                        raise ValueError("Draft operation records cannot use symbolic links.")
                    intent_path = intents / (body["operation_id"] + ".json")
                    intent = {
                        "schema_version": "scopebench.draft.save.v1",
                        "session_id": saved["session_id"],
                        "actor_id": actor,
                        "request_hash": request_hash,
                        "before": before,
                        "after": after,
                    }
                    if intent_path.is_symlink():
                        raise ValueError("Draft operation records cannot use symbolic links.")
                    if intent_path.exists():
                        if read_json(intent_path) != intent:
                            refusal(
                                "recording_conflict",
                                "This draft operation belongs to different content.",
                            )
                    else:
                        if hashlib.sha256(_artifact_bytes(path)).hexdigest() != before:
                            refusal(
                                "recording_conflict",
                                "The saved file changed in another editor. Your browser draft is retained. Inspect the current saved file before replacing it.",
                            )
                        atomic_new_json(intent_path, intent)
                    events = [
                        {
                            "event_type": "artifact",
                            "actor_id": actor,
                            "artifact_hash": after,
                            "text": "Editable browser draft saved; no execution or submission.",
                        }
                    ]
                    recorder.validate_batch(events)
                    _publish_artifact_bytes(assignment_path, data)
                    current_hash = hashlib.sha256(
                        _artifact_bytes(artifact_path(assignment_path, assignment))
                    ).hexdigest()
                    if current_hash not in {before, after}:
                        refusal(
                            "recording_conflict",
                            "A later editor change conflicts with this saved draft. Keep both versions and inspect before continuing.",
                        )
                    try:
                        if current_hash != after:
                            _replace_workspace_bytes(
                                artifact_path(assignment_path, assignment), data
                            )
                        result = recorder.append_batch(events, **options)
                    except (OSError, ValueError) as exc:
                        raise HTTPException(
                            503,
                            {
                                "code": "draft_save_unconfirmed",
                                "message": "The file save and its recording receipt need reconciliation. Keep this browser draft and retry the original action.",
                            },
                        ) from exc
                    app.state.last_contact = _monotonic()
                    app.state.last_contact_wall = _wall_time()
                    return state(result, client_id=client_id, material="draft")
                if operation == "start":
                    result = recorder.start(actor, body["activity"], **options)
                elif operation == "switch":
                    result = recorder.append_batch(
                        [
                            {"event_type": "pause", "actor_id": actor},
                            {
                                "event_type": "start",
                                "actor_id": actor,
                                "activity": body["activity"],
                            },
                        ],
                        **options,
                    )
                elif operation == "pause":
                    events = [{"event_type": "pause", "actor_id": actor}]
                    recorder.validate_batch(events)
                    fingerprint: str | None = None
                    if saved["status"] == "in_progress":
                        fingerprint = _optional_checkpoint(assignment_path, assignment)
                    if fingerprint:
                        events.append(
                            {
                                "event_type": "artifact",
                                "actor_id": actor,
                                "artifact_hash": fingerprint,
                                "text": "workspace checkpoint on pause",
                            }
                        )
                    result = recorder.append_batch(events, **options)
                elif operation == "heartbeat":
                    result = recorder.heartbeat(actor, **options)
                elif operation == "question":
                    if assignment["study_id"] == "software_handoff_pilot_v2" and not any(
                        r["actor_id"] == actor and r["activity"] == "clarification"
                        for r in saved["active"]
                    ):
                        raise ValueError(
                            "Switch the question author's clock to Ask / clarify before recording the question."
                        )
                    result = recorder.question(actor, body["text"], **options)
                elif operation == "answer":
                    if assignment["study_id"] == "software_handoff_pilot_v2":
                        if not any(
                            r["actor_id"] == actor and r["activity"] == "response"
                            for r in saved["active"]
                        ):
                            raise ValueError(
                                "Switch the respondent's clock to Answer question before recording the reply."
                            )
                        if assignment["case_id"] == "retry_policy" and not any(
                            p["actor_id"] == actor and p["role"] == "respondent"
                            for p in saved["participants"]
                        ):
                            raise ValueError(
                                "The designated policy owner must answer this task's policy questions."
                            )
                    result = recorder.answer(actor, body["question_id"], body["text"], **options)
                elif operation == "recover":
                    result = recorder.recover(**options)
                    app.state.recovery_required = False
                    app.state.recovery_reason = None
                elif operation == "correct":
                    result = recorder.correct_interval(
                        body["interval_id"],
                        float(body["start"]),
                        float(body["end"]),
                        body["reason"],
                        actor_id=actor,
                        **options,
                    )
                elif operation == "confirm-recorded":
                    if any(row["actor_id"] == actor for row in saved["active"]):
                        raise ValueError("Pause this person before confirming their saved stages.")
                    recorded = {
                        row["activity"]
                        for row in saved["intervals"]
                        if row["actor_id"] == actor and row["activity"] != "measurement"
                    }
                    rows = [
                        r
                        for r in saved["work_coverage"]
                        if r["actor_id"] == actor
                        and r["activity"] in recorded
                        and r["coverage"] == "unknown"
                        and not r["declaration_event_id"]
                    ]
                    if not rows:
                        raise ValueError(
                            "No unconfirmed saved stages are available for this person."
                        )
                    result = recorder.append_batch(
                        [
                            {
                                "event_type": "coverage",
                                "actor_id": actor,
                                "activity": row["activity"],
                                "coverage": "recorded",
                                "text": "The operator explicitly confirmed the listed saved intervals cover all work for this person and stage.",
                            }
                            for row in rows
                        ],
                        **options,
                    )
                elif operation == "coverage":
                    result = recorder.declare_coverage(
                        actor, body["activity"], body["coverage"], body["reason"], **options
                    )
                elif operation == "reopen":
                    result = recorder.reopen(actor, body["reason"], **options)
                elif operation == "submit":
                    # Compare and publish the very same bytes under the session
                    # transaction. A later editor save cannot silently become
                    # the file the reviewer confirmed in the browser.
                    expected_artifact = body.get("expected_artifact_hash")
                    preview_bytes = None
                    if expected_artifact is not None:
                        preview_bytes = _artifact_bytes(artifact_path(assignment_path, assignment))
                        if hashlib.sha256(preview_bytes).hexdigest() != expected_artifact:
                            refusal(
                                "recording_conflict",
                                "The saved file changed after preview. Preview the saved file again before capture.",
                            )
                    recorder.validate_batch(
                        [
                            {
                                "event_type": "submit",
                                "status": body["status"],
                                "artifact_hash": "0" * 64,
                                "text": body.get("reason", "not supplied"),
                            }
                        ]
                    )
                    if preview_bytes is not None:
                        fingerprint = _publish_artifact_bytes(assignment_path, preview_bytes)
                    else:
                        # Direct CLI/API clients retain their capture-at-submit
                        # contract. The browser always supplies its preview hash.
                        fingerprint = _optional_checkpoint(
                            assignment_path, assignment, required=body["status"] == "resolved"
                        )
                    events = []
                    if fingerprint:
                        events.append(
                            {
                                "event_type": "artifact",
                                "actor_id": assignment["participant_id"],
                                "artifact_hash": fingerprint,
                                "text": "submitted artifact checkpoint",
                            }
                        )
                    events.append(
                        {
                            "event_type": "submit",
                            "status": body["status"],
                            "artifact_hash": fingerprint,
                            "text": body.get("reason", "not supplied"),
                        }
                    )
                    result = recorder.append_batch(events, **options)
                else:
                    raise ValueError("unknown action")
                app.state.last_contact = _monotonic()
                app.state.last_contact_wall = _wall_time()
                return state(result if isinstance(result, dict) else None, client_id=client_id)
        except HTTPException:
            raise
        except (ValueError, KeyError, TypeError, OverflowError, OSError) as exc:
            message = (
                "; ".join(
                    error["msg"].removeprefix("Value error, ")
                    for error in exc.errors(
                        include_url=False, include_context=False, include_input=False
                    )
                )
                if isinstance(exc, ValidationError)
                else str(exc)
            )
            conflict = any(
                term in message.lower()
                for term in ("revision", "identity", "bound", "replaced", "disagree")
            )
            raise HTTPException(
                409 if conflict else 400,
                {
                    "code": "recording_conflict" if conflict else "invalid_action",
                    "message": message,
                },
            ) from exc

    return app
