"""Loopback browser controls for the same resumable personal practice exercise."""

from __future__ import annotations

import asyncio
import json
import secrets
import shlex
import socket
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .practice import PracticeConflict, PracticeSession, SubmissionCaptureError, _load_practice
from .quickstart import open_local, workspace_link
from .storage import validate_run_parent

_FIELDS = {
    "attach": set(),
    "new_exercise": set(),
    "start": set(),
    "recover": set(),
    "lookup": set(),
    "set_maximum": {"maximum", "confirm_mismatch"},
    "submit": {"run_checks"},
    "repair": set(),
    "unresolved": {"reason"},
    "pause": set(),
    "resume_work": set(),
    "save": set(),
    "finish": set(),
    "heartbeat": set(),
}
_BODY_LIMIT = 8192
_RECEIPT_LIMIT = 256
# The page checkpoints every five seconds. A longer contact gap requires an
# explicit recovery; connection continuity is not a claim about human attention.
_CONTINUITY_SECONDS = 15.0


def _monotonic() -> float:
    return time.monotonic()


def resume_command(run: Path) -> str:
    return shlex.join(
        [
            sys.executable,
            "-m",
            "scopebench.cli",
            "handoff",
            "practice",
            "--browser",
            "--resume",
            str(run),
        ]
    )


def latest_practice(out: Path) -> Path | None:
    """Select recent saved work, refusing corruption rather than hiding that work."""
    root = validate_run_parent(out)
    candidates = [path for path in root.glob("review-*") if path.is_dir()]
    if not candidates:
        return None

    def modified(path: Path) -> tuple[int, str]:
        paths = [path, path / "practice.json"]
        checkpoints = path / "checkpoints"
        if checkpoints.is_dir() and not checkpoints.is_symlink():
            paths.extend(sorted(checkpoints.glob("*.json"))[-1:])
        return max(p.lstat().st_mtime_ns for p in paths if p.exists()), path.name

    selected = max(candidates, key=modified)
    try:
        if selected.is_symlink():
            raise ValueError("practice resume directory cannot be a symbolic link")
        _load_practice(selected)
    except (ValueError, OSError) as error:
        raise ValueError(
            "The most recent exercise could not be safely reopened. Its files were kept. "
            "Use --resume with another saved exercise, or --new to start separately."
        ) from error
    return selected


def create_app(session: PracticeSession, *, resumed: bool = False) -> FastAPI:
    """One writer per server; the session also rejects writers from other processes."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    token = secrets.token_urlsafe(32)
    app.state.token = token
    app.state.session = session
    lock = threading.RLock()
    receipts: OrderedDict[str, str] = OrderedDict()
    blocked = False
    attached_client: str | None = None
    last_contact: float | None = None
    switched = False

    def state(result: dict | None = None) -> dict:
        value = dict(result if result is not None else session.state())
        value["resume_command"] = resume_command(session.run)
        value["resumed"] = resumed
        return value

    def error(code: str, message: str, status: int) -> JSONResponse:
        return JSONResponse({"detail": {"code": code, "message": message}}, status_code=status)

    def conflict() -> JSONResponse:
        return error(
            "reopen_required",
            "This exercise needs to be reopened from its last saved checkpoint. "
            "Stop this local server with Ctrl-C, then run the saved resume command. "
            "No further actions were accepted on this page.",
            409,
        )

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        try:
            host = urlsplit("http://" + request.headers.get("host", "")).hostname
        except ValueError:
            host = None
        origin = request.headers.get("origin")
        if host not in {"127.0.0.1", "localhost"}:
            response = error("local_host_required", "A local Host is required.", 403)
        elif origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            response = error("same_origin_required", "The same local Origin is required.", 403)
        elif request.method != "GET" and not secrets.compare_digest(
            request.headers.get("x-scopebench-token", ""), token
        ):
            response = error(
                "session_token_expired",
                "This page has an old session token. Reload the page before continuing.",
                403,
            )
        else:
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
        html = Path(__file__).with_name("practice.html").read_text(encoding="utf-8")
        return HTMLResponse(workspace_link(html.replace("__SESSION_TOKEN__", token)))

    @app.get("/api/state")
    def get_state():
        nonlocal blocked
        with lock:
            if blocked:
                return conflict()
            try:
                return state()
            except (PracticeConflict, OSError):
                blocked = True
                return conflict()

    @app.post("/api/action")
    async def action(request: Request):
        nonlocal blocked, attached_client, last_contact, session, resumed, switched
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > _BODY_LIMIT:
                return error("invalid_action", "The action is too large. Shorten the reason.", 400)
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError, RecursionError):
            return error("invalid_action", "Send a valid practice action.", 400)
        if not isinstance(payload, dict):
            return error("invalid_action", "Send a valid practice action.", 400)
        operation = payload.get("operation_id")
        client = payload.get("client_id")
        revision = payload.get("expected_revision")
        name = payload.get("action")
        if (
            not isinstance(name, str)
            or name not in _FIELDS
            or not isinstance(operation, str)
            or not operation.strip()
            or len(operation) > 128
            or not isinstance(client, str)
            or not client.strip()
            or len(client) > 128
            or type(revision) is not int
            or revision < 0
            or set(payload)
            - {"action", "operation_id", "expected_revision", "client_id", "practice_id"}
            - _FIELDS[name]
        ):
            return error("invalid_action", "Choose an available action from this page.", 400)
        values = {key: payload[key] for key in _FIELDS[name] if key in payload}
        if name == "submit" and values.get("run_checks") is not True:
            return error(
                "execution_consent_required",
                "Confirm running the local Python checks before submitting.",
                400,
            )
        if name == "set_maximum" and (
            type(values.get("maximum")) is not int
            or not 1 <= values["maximum"] <= 999999999
            or type(values.get("confirm_mismatch", False)) is not bool
        ):
            return error("invalid_maximum", "Enter a positive whole-number limit.", 400)
        if name == "unresolved" and (
            not isinstance(values.get("reason"), str)
            or not values["reason"].strip()
            or len(values["reason"]) > 2000
        ):
            return error(
                "reason_required",
                "Describe what is blocking your review (up to 2,000 characters).",
                400,
            )
        intent = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with lock:
            if blocked:
                return conflict()
            try:
                current = state()
                if name != "attach" and client != attached_client:
                    return error(
                        "stale_client",
                        "Another page is now reviewing this exercise. "
                        "Reload this page to reconnect and recover its saved checkpoint.",
                        409,
                    )
                if current["active"] and (
                    (name == "attach" and client != attached_client)
                    or (
                        last_contact is not None
                        and _monotonic() - last_contact > _CONTINUITY_SECONDS
                    )
                ):
                    session.require_recovery()
                    current = state()
                if operation in receipts:
                    if receipts[operation] != intent:
                        return error(
                            "operation_conflict",
                            "This action identifier was already used. Refresh before continuing.",
                            409,
                        )
                    if client != attached_client:
                        return error(
                            "stale_client", "Reload this page to reconnect to the exercise.", 409
                        )
                    return {**current, "operation_replayed": True}
                if (switched or "practice_id" in payload) and payload.get("practice_id") != current[
                    "practice_id"
                ]:
                    return error(
                        "stale_exercise",
                        "This page belongs to an earlier exercise. Reload to see the current exercise.",
                        409,
                    )
                if revision != current["revision"]:
                    return error(
                        "stale_revision",
                        "This exercise changed in another request or tab. "
                        "Refresh and review the current state before continuing.",
                        409,
                    )
                if current["phase"] == "recovery" and name not in {
                    "attach",
                    "recover",
                    "new_exercise",
                }:
                    return error(
                        "recovery_required",
                        "The page lost recording continuity. Recover the last saved checkpoint "
                        "before continuing; the uncertain gap will not count as review time.",
                        409,
                    )
                if (
                    name == "set_maximum"
                    and current["policy_maximum"] is not None
                    and values["maximum"] != current["policy_maximum"]
                    and values.get("confirm_mismatch") is not True
                ):
                    return error(
                        "policy_mismatch",
                        "This setting differs from the policy you looked up. "
                        "Apply that policy or explicitly choose to test your entered setting.",
                        409,
                    )
                if name == "new_exercise":
                    if current["active"]:
                        return error(
                            "pause_required",
                            "Save or pause the current review before starting a separate exercise.",
                            409,
                        )
                    replacement = PracticeSession(session.out)
                    replacement.__enter__()
                    previous = session
                    session = replacement
                    app.state.session = replacement
                    resumed = False
                    switched = True
                    previous.close()
                    result = state()
                elif name == "attach":
                    attached_client = client
                    result = state()
                else:
                    result = state(session.dispatch(name, expected_revision=revision, **values))
                last_contact = _monotonic()
                receipts[operation] = intent
                if len(receipts) > _RECEIPT_LIMIT:
                    receipts.popitem(last=False)
                return result
            except PracticeConflict:
                blocked = True
                return conflict()
            except (SubmissionCaptureError, OSError):
                blocked = True
                return error(
                    "save_failed",
                    "The action could not be safely saved. Your earlier checkpoints were kept. "
                    "Stop this server and reopen the saved exercise before continuing.",
                    500,
                )
            except ValueError:
                return error(
                    "action_unavailable",
                    "This action is unavailable in the current review state. "
                    "Refresh the page and use its available controls.",
                    400,
                )

    return app


def browser_practice(
    out: Path,
    *,
    resume: Path | None = None,
    open_browser: bool = True,
    start_new: bool = False,
) -> int:
    if resume is not None and start_new:
        raise ValueError("choose either --resume or --new, rather than both")
    selected = resume if resume is not None else None if start_new else latest_practice(out)
    with PracticeSession(out, resume=selected) as session:
        app = create_app(session, resumed=selected is not None)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{listener.getsockname()[1]}/"

            class PracticeServer(uvicorn.Server):
                async def startup(self, sockets=None):
                    await super().startup(sockets=sockets)
                    if self.started:
                        print(f"Open your practice review: {url}", flush=True)
                        print(
                            "Keep this terminal open. Save in the browser before leaving. "
                            "Ctrl-C stops the server and keeps the last autosaved checkpoint."
                        )
                        print(f"Resume later: {resume_command(session.run)}", flush=True)
                        if open_browser and not await asyncio.to_thread(open_local, url):
                            print("Open the address above in your browser.", flush=True)

            server = PracticeServer(uvicorn.Config(app, access_log=False, log_level="warning"))
            try:
                server.run(sockets=[listener])
            except KeyboardInterrupt:
                pass
            finally:
                try:
                    session = app.state.session
                    current = session.state()
                    if current["active"]:
                        session.require_recovery()
                        print(
                            "Kept the last autosaved checkpoint. Reopening requires recovery; "
                            "time after that checkpoint will not be added.",
                            flush=True,
                        )
                    elif current["phase"] not in {"intro", "recovery", "finished"}:
                        session.dispatch("save", expected_revision=current["revision"])
                except (PracticeConflict, ValueError, OSError):
                    print(
                        "Kept the last saved checkpoint. Reopen the exercise to recover it.",
                        file=sys.stderr,
                    )
                print(f"Resume this exercise: {resume_command(session.run)}", flush=True)
                session.close()
    return 0
