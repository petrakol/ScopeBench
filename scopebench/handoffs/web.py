"""Local recording with bound work operations, captured bytes and explicit recovery."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .recorder import Recorder
from .records import Assignment
from .storage import atomic_new_bytes
from .study import case_by_id, case_hash, digest, file_hash, load_study, participant_view, read_json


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
    data = _artifact_bytes(artifact_path(assignment_path, assignment))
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


def create_app(
    assignment_path: Path, session_path: Path | None = None, respondent: str | None = None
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
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = token
    app.state.recorder = recorder
    app.state.recovery_required = bool(existed and recorder.snapshot().get("active"))
    app.state.attached_client = None

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = urlsplit("http://" + request.headers.get("host", "")).hostname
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
        return HTMLResponse(html.replace("__SESSION_TOKEN__", token))

    def state(result: dict | None = None):
        saved = result or recorder.snapshot()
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
        return {
            "participant": participant,
            "session": saved,
            "artifact": artifact,
            "artifact_name": assignment["artifact_path"],
            "artifact_source": "submitted" if captured else "workspace",
            "artifact_error": artifact_error,
            "recovery_required": app.state.recovery_required,
        }

    @app.get("/api/state")
    def get_state():
        try:
            return state()
        except (ValueError, OSError) as exc:
            raise HTTPException(409, {"code": "recording_conflict", "message": str(exc)}) from exc

    @app.post("/api/action")
    async def action(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("action must be an object")
            operation = body.get("action")
            if operation == "attach":
                client = body.get("client_id")
                if recorder.snapshot().get("active") and (
                    not client or client != app.state.attached_client
                ):
                    app.state.recovery_required = True
                app.state.attached_client = client
                return state()
            options = {
                key: body[key] for key in ("operation_id", "expected_revision") if key in body
            }
            if body.get("operation_id") is not None:
                intent = {
                    key: value
                    for key, value in body.items()
                    if key not in {"operation_id", "expected_revision", "client_id"}
                }
                request_hash = hashlib.sha256(
                    json.dumps(
                        intent, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode()
                ).hexdigest()
                previous = recorder.replay_operation(body["operation_id"], request_hash)
                if previous is not None:
                    return state(previous)
                options["request_hash"] = request_hash
            if app.state.recovery_required and operation != "recover":
                raise HTTPException(
                    409,
                    {
                        "code": "recovery_required",
                        "message": "A restart or another page interrupted this recording. Recover before continuing.",
                        "state": state(),
                    },
                )
            actor = body.get("actor_id", "")
            saved = recorder.snapshot()
            result = None
            if operation == "start":
                result = recorder.start(actor, body["activity"], **options)
            elif operation == "switch":
                result = recorder.append_batch(
                    [
                        {"event_type": "pause", "actor_id": actor},
                        {"event_type": "start", "actor_id": actor, "activity": body["activity"]},
                    ],
                    **options,
                )
            elif operation == "pause":
                events: list[dict] = [{"event_type": "pause", "actor_id": actor}]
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
                result = recorder.question(actor, body["text"], **options)
            elif operation == "answer":
                result = recorder.answer(actor, body["question_id"], body["text"], **options)
            elif operation == "recover":
                result = recorder.recover(**options)
                app.state.recovery_required = False
            elif operation == "correct":
                result = recorder.correct_interval(
                    body["interval_id"],
                    float(body["start"]),
                    float(body["end"]),
                    body["reason"],
                    actor_id=actor,
                    **options,
                )
            elif operation == "coverage":
                result = recorder.declare_coverage(
                    actor, body["activity"], body["coverage"], body["reason"], **options
                )
            elif operation == "reopen":
                result = recorder.reopen(actor, body["reason"], **options)
            elif operation == "submit":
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
            return state(result if isinstance(result, dict) else None)
        except HTTPException:
            raise
        except (ValueError, KeyError, TypeError, OSError) as exc:
            message = str(exc)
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
