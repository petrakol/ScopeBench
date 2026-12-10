"""A deliberately local, token-protected recorder for one prepared handoff task."""

from __future__ import annotations

import hashlib
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from .recorder import Recorder
from .study import case_by_id, case_hash, digest, file_hash, load_study, participant_view, read_json


def artifact_path(assignment_path: Path, assignment: dict) -> Path:
    """Only a prepared workspace file can be submitted by the local page."""
    relative = Path(assignment["artifact_path"])
    workspace = (assignment_path.parent / "workspace").resolve()
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("artifact_path must be a relative prepared workspace path")
    path = (assignment_path.parent / relative).resolve()
    if not path.is_relative_to(workspace) or not path.is_file():
        raise ValueError("submitted artifact must be a file inside the prepared workspace")
    return path


def checkpoint_artifact(assignment_path: Path, assignment: dict) -> tuple[str, Path]:
    """Retain immutable content-addressed workspace versions without arbitrary paths."""
    data = artifact_path(assignment_path, assignment).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    directory = assignment_path.parent / "artifacts"
    if directory.is_symlink():
        raise ValueError("artifact history directory cannot be a symlink")
    directory.mkdir(exist_ok=True)
    target = directory / (digest + ".py")
    if target.is_symlink():
        raise ValueError("artifact history file cannot be a symlink")
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("stored artifact conflicts with its content hash")
    else:
        with target.open("xb") as handle:
            handle.write(data)
    return digest, target


def submitted_artifact(assignment_path: Path, assignment: dict, digest: str) -> Path:
    """Use recorded submitted bytes even when the working file is edited afterward."""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid submitted artifact hash")
    directory = assignment_path.parent / "artifacts"
    target = directory / (digest + ".py")
    if directory.is_symlink() or target.is_symlink():
        raise ValueError("stored submitted artifact cannot be a symlink")
    if target.exists():
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError("stored submitted artifact changed")
        return target
    path = artifact_path(assignment_path, assignment)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("current artifact does not match the submitted artifact hash")
    return path


def validated_assignment(assignment_path: Path) -> tuple[dict, dict]:
    assignment_path = assignment_path.resolve()
    assignment = read_json(assignment_path)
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
    assignment_path: Path,
    session_path: Path | None = None,
    respondent: str | None = None,
) -> FastAPI:
    assignment_path = assignment_path.resolve()
    assignment, participant = validated_assignment(assignment_path)
    # The server never returns the study/grader directory or arbitrary local files.
    participant = {
        k: participant[k]
        for k in (
            "case_id",
            "condition_id",
            "title",
            "task",
            "handoff",
            "available_evidence",
            "acceptance_criteria",
            "source",
        )
        if k in participant
    }
    artifact_path(assignment_path, assignment)
    session_path = session_path or assignment_path.parent / "session.json"
    existed = session_path.exists()
    if existed:
        recorder = Recorder(session_path)
        initial_state = recorder.snapshot()
        for key in ("assignment_id", "case_id", "condition_id", "case_hash", "condition_hash"):
            if initial_state[key] != assignment[key]:
                raise ValueError("session is not bound to this assignment")
    else:
        participants = [{"actor_id": assignment["participant_id"], "role": "reviewer"}]
        if respondent:
            if respondent == assignment["participant_id"]:
                raise ValueError("respondent and reviewer must have distinct actor IDs")
            participants.append({"actor_id": respondent, "role": "respondent"})
        recorder = Recorder.create(session_path, assignment, participants, evidence_kind="observed")
    token = secrets.token_urlsafe(32)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = token
    app.state.recorder = recorder
    app.state.recovery_required = bool(existed and recorder.snapshot().get("active"))

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = urlsplit("http://" + request.headers.get("host", "")).hostname
        if host not in {"127.0.0.1", "localhost"}:
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "local Host required"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "same Origin required"}, status_code=403)
        if request.method != "GET" and not secrets.compare_digest(
            request.headers.get("x-scopebench-token", ""), token
        ):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "session token required"}, status_code=403)
        response = await call_next(request)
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

    def state():
        path = artifact_path(assignment_path, assignment)
        return {
            "participant": participant,
            "session": recorder.snapshot(),
            "artifact": path.read_text(encoding="utf-8"),
            "artifact_name": assignment["artifact_path"],
            "recovery_required": app.state.recovery_required,
        }

    @app.get("/api/state")
    def get_state():
        return state()

    @app.post("/api/action")
    async def action(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("action must be an object")
            operation = body.get("action")
            if operation == "attach":
                # A new page cannot know whether an old tab kept working. This
                # mutation requires the token; ordinary GETs remain read-only.
                if recorder.snapshot().get("active"):
                    app.state.recovery_required = True
                return state()
            if app.state.recovery_required and operation != "recover":
                raise HTTPException(
                    409, "Recover the interrupted session before recording more work"
                )
            actor = body.get("actor_id", "")
            if operation == "start":
                recorder.start(actor, body["activity"])
            elif operation == "pause":
                recorder.pause(actor)
                artifact_hash, _ = checkpoint_artifact(assignment_path, assignment)
                recorder.artifact(actor, artifact_hash, "workspace checkpoint on pause")
            elif operation == "heartbeat":
                recorder.heartbeat(actor)
            elif operation == "question":
                recorder.question(actor, body["text"])
            elif operation == "answer":
                recorder.answer(actor, body["question_id"], body["text"])
            elif operation == "recover":
                recorder.recover()
                app.state.recovery_required = False
            elif operation == "correct":
                recorder.correct_interval(
                    body["interval_id"], float(body["start"]), float(body["end"]), body["reason"]
                )
            elif operation == "submit":
                # No silent auto-pause: active work must be explicitly stopped first.
                if recorder.snapshot()["active"]:
                    raise ValueError("pause all participants before submitting")
                digest, _ = checkpoint_artifact(assignment_path, assignment)
                recorder.artifact(
                    assignment["participant_id"], digest, "submitted artifact checkpoint"
                )
                recorder.submit(body["status"], artifact_hash=digest)
            else:
                raise ValueError("unknown action")
            return state()
        except HTTPException:
            raise
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    return app
