"""Local browser input for the existing guided verification and assessment owner.

One worker runs the ordinary domain flow. The browser supplies one confirmed
answer per prompt. It never writes judgments or receipts independently.
"""

from __future__ import annotations

import asyncio
import html
import hashlib
import json
import re
import secrets
import shlex
import socket
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from . import assessment_flow as flow
from .quickstart import open_local, workspace_link
from .study import file_hash, read_json
from .storage import atomic_replace_json
from .recorder import _locked

LIMIT = 32768
CONTINUITY = 15.0


class Interaction:
    def __init__(self, directory: Path, action: str):
        self.directory = directory
        self.action = action
        self.initial_action = action
        self.owner: str | None = None
        self.condition = threading.Condition(threading.RLock())
        self.revision = 0
        self.messages: list[str] = []
        self.prompt: dict | None = None
        self.answer: str | None = None
        self.running = False
        self.interrupted = False
        self.status = "ready"
        self.result: int | None = None
        self.contact = time.monotonic()
        self.confirmed = self.contact
        self.closed = False
        self.thread: threading.Thread | None = None
        self.receipts: OrderedDict[str, str] = OrderedDict()
        self.verification = None
        self.report: Path | None = None
        self.review: list[dict] = []
        self.input_draft = directory / "work/followup-input.json"

    def load_input_draft(self):
        if not self.input_draft.exists():
            return None
        value = read_json(self.input_draft)
        if (
            not isinstance(value, dict)
            or set(value) != {"schema_version", "prompt_key", "text", "choice"}
            or value["schema_version"] != "scopebench.handoff.private_input.v1"
            or not isinstance(value["prompt_key"], str)
            or re.fullmatch(r"[0-9a-f]{64}", value["prompt_key"]) is None
            or not all(
                isinstance(value[k], str) and len(value[k]) <= 8000 for k in ["text", "choice"]
            )
        ):
            raise ValueError(
                "unsupported or invalid private follow-up draft; preserve it for inspection"
            )
        return value

    def input_key(self, prompt, context):
        return hashlib.sha256(
            json.dumps([self.action, self.submission_id, prompt, context]).encode()
        ).hexdigest()

    def write(self, text: str):
        with self.condition:
            self.messages.append(text)
            self.revision += 1
            self.condition.notify_all()

    def confirmed_clock(self):
        return self.confirmed

    def touch(self):
        if self.interrupted:
            return
        now = time.monotonic()
        if self.running and now - self.contact > CONTINUITY:
            self.interrupted = True
            self.condition.notify_all()
            return
        self.contact = self.confirmed = now
        self.condition.notify_all()

    def report_available(self):
        return (
            self.report is not None
            and not self.running
            and (
                self.action != "assess"
                or any(m.startswith("Assessment saved at ") for m in self.messages)
            )
        )

    def snapshot(self, client: str | None = None):
        owns = self.owner is not None and client == self.owner
        return {
            "revision": self.revision,
            "owns": owns,
            "owner_present": self.owner is not None,
            "status": self.status,
            "prompt": self.prompt if owns else None,
            "messages": list(self.messages) if owns else [],
            "running": self.running,
            "interrupted": self.interrupted,
            "result": self.result if owns else None,
            "review": self.review if owns else [],
            "allowed_actions": ["assess"]
            if self.initial_action == "assess"
            else ["verify", "assess"],
            "action": self.action,
            "has_report": owns and self.report_available(),
            "resume_command": shlex.join(
                [
                    sys.executable,
                    "-m",
                    "scopebench.cli",
                    "handoff",
                    "guided-assess" if self.initial_action == "assess" else "finish",
                    str(self.directory),
                    "--browser",
                ]
            ),
        }

    def read(self, prompt, checkpoint=None, choices=None, *, kind=None, progress=None):
        with self.condition:
            self.prompt = {
                "id": uuid4().hex,
                "text": prompt,
                "choices": choices,
                "context": next((m.strip() for m in reversed(self.messages) if m.strip()), ""),
            }
            self.prompt["kind"] = kind or (
                "acknowledge"
                if prompt.startswith("Press Enter")
                else "identifier"
                if " ID" in prompt
                else "integer"
                if prompt.startswith("Number of material errors")
                else "choice"
                if choices
                else "text"
            )
            self.prompt["progress"] = progress
            self.prompt["key"] = self.input_key(prompt, self.prompt["context"])
            draft = self.load_input_draft()
            if draft is not None and draft["prompt_key"] == self.prompt["key"]:
                self.prompt["draft"] = draft
            self.answer = None
            self.revision += 1
            self.condition.notify_all()
            last_checkpoint = self.confirmed
            while self.answer is None:
                if self.closed or self.interrupted or time.monotonic() - self.contact > CONTINUITY:
                    self.interrupted = True
                    raise KeyboardInterrupt
                self.condition.wait(timeout=0.25)
                if self.confirmed - last_checkpoint >= 4:
                    if checkpoint is not None:
                        checkpoint()
                    if self.verification is not None:
                        recorder, actor = self.verification
                        if any(row["actor_id"] == actor for row in recorder.snapshot()["active"]):
                            recorder.heartbeat(actor)
                    last_checkpoint = self.confirmed
            value = self.answer
            self.prompt = None
            self.answer = None
            return value

    def begin(self, selected: str):
        if self.running:
            raise ValueError("An assessment is already open on this page.")
        self.submission_id = flow._context(self.directory)[3]["submission_id"]
        self.action = selected
        self.running = True
        self.closed = self.interrupted = False
        self.status = "working"
        self.contact = self.confirmed = time.monotonic()
        self.messages = []
        self.review = []
        self.prompt = None
        self.result = None
        self.revision += 1

        def run():
            context = flow._interaction.set(self)
            try:
                self.result = flow.follow_up(self.directory, action=selected)
                paused = self.interrupted or any(
                    "Assessment paused." in message for message in self.messages
                )
                self.status = "paused" if paused else "finished"
            except (ValueError, OSError) as exc:
                self.write(str(exc))
                self.status = "blocked"
            finally:
                flow._interaction.reset(context)
                with self.condition:
                    self.prompt = None
                    self.running = False
                    self.revision += 1
                    self.condition.notify_all()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self):
        with self.condition:
            self.closed = self.interrupted = True
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError("Wait for the captured-code worker to finish before closing.")


def create_app(directory: Path, *, action: str = "choose") -> FastAPI:
    directory = directory.expanduser().resolve()
    if action not in {"choose", "verify", "assess"}:
        raise ValueError("choose verification or assessment")
    # Inspect sealed input without creating a packet, an interval or a finding.
    flow.run_records(directory / "run")
    interaction = Interaction(directory, action)
    token = secrets.token_urlsafe(32)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.interaction = interaction
    app.state.token = token

    def error(message, status=400):
        return JSONResponse({"detail": str(message)}, status_code=status)

    @app.middleware("http")
    async def local(request: Request, call_next):
        try:
            hostname = urlsplit("http://" + request.headers.get("host", "")).hostname
        except ValueError:
            hostname = None
        origin = request.headers.get("origin")
        if hostname not in {"127.0.0.1", "localhost"}:
            response = error("Use the printed local address.", 403)
        elif origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            response = error("Use the same local Origin.", 403)
        elif request.method != "GET" and not secrets.compare_digest(
            request.headers.get("x-scopebench-token", ""), token
        ):
            response = error("Reload this page before continuing.", 403)
        else:
            response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            }
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def page():
        return workspace_link(
            Path(__file__).with_name("assessment.html").read_text().replace("__TOKEN__", token)
        )

    @app.get("/api/state")
    def state(client_id: str | None = None):
        with interaction.condition:
            if client_id is not None and client_id == interaction.owner:
                interaction.touch()
            return interaction.snapshot(client_id)

    available_files: dict[str, tuple[Path, str]] = {}

    @app.get("/result", response_class=HTMLResponse)
    def result(client_id: str | None = None):
        if client_id != interaction.owner or not interaction.report_available():
            return error("Open a confirmed saved result from the working page.", 409)
        report = interaction.report
        assert report is not None
        summary = report.with_name(report.name + "-summary.html")
        content = summary.read_text(encoding="utf-8")
        from .cli import replay_report
        from .summary import _artifact_paths

        verified = replay_report(report)
        artifacts = set(_artifact_paths(verified, report, directory / "run").values())

        def link(match):
            value = html.unescape(match[1])
            if urlsplit(value).scheme or value.startswith("#"):
                return match[0]
            path = (summary.parent / unquote(value)).resolve()
            if not (path.is_relative_to(report.resolve()) or path in artifacts):
                return 'href="#"'
            if path.is_symlink() or not path.is_file():
                return 'href="#"'
            key = uuid4().hex
            available_files[key] = (path, file_hash(path))
            return (
                'href="/result-file?key=' + key + "&amp;client_id=" + quote(client_id or "") + '"'
            )

        return re.sub(r'href="([^"]+)"', link, content)

    @app.get("/result-file")
    def result_file(key: str, client_id: str | None = None):
        stored = available_files.get(key)
        path = stored[0] if stored else None
        if (
            client_id != interaction.owner
            or path is None
            or path.is_symlink()
            or not path.is_file()
            or stored is None
            or file_hash(path) != stored[1]
        ):
            return error("This evidence link is unavailable or changed.", 404)
        return FileResponse(
            path,
            media_type="text/plain"
            if path.suffix in {".py", ".md", ".json"}
            else "application/octet-stream",
        )

    @app.post("/api/action")
    async def action_request(request: Request):
        try:
            raw = b""
            async for chunk in request.stream():
                raw += chunk
                if len(raw) > LIMIT:
                    return error("The answer is too large.", 413)

            def unique(pairs):
                value = {}
                for key, item in pairs:
                    if key in value:
                        raise ValueError("duplicate request key")
                    value[key] = item
                return value

            def invalid(_):
                raise ValueError("nonfinite value")

            body = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
            required = {"operation_id", "expected_revision", "action", "client_id"}
            if (
                not isinstance(body, dict)
                or not required <= set(body)
                or set(body) - required - {"answer", "prompt_id", "mode", "takeover", "draft"}
            ):
                raise ValueError("The request has unsupported or missing fields.")
            if (
                not isinstance(body["operation_id"], str)
                or not 1 <= len(body["operation_id"]) <= 80
                or type(body["expected_revision"]) is not int
            ):
                raise ValueError("Reload the saved prompt before continuing.")
            client = body["client_id"]
            if (
                not isinstance(client, str)
                or not 1 <= len(client) <= 80
                or not all(c.isascii() and (c.isalnum() or c == "-") for c in client)
            ):
                raise ValueError("Reload the page to select a valid local writer.")
            fingerprint = json.dumps(body, sort_keys=True)
            with interaction.condition:
                if body["action"] != "attach" and client != interaction.owner:
                    return error(
                        "Another page owns this flow. Explicitly take over before writing.", 409
                    )
                receipt = interaction.receipts.get(body["operation_id"])
                if receipt is not None:
                    if client != interaction.owner:
                        return error("This page was replaced. Explicitly reconnect.", 409)
                    if receipt != fingerprint:
                        return error("This action ID belongs to another answer.", 409)
                    return interaction.snapshot(client)
                if interaction.revision != body["expected_revision"]:
                    return error("The prompt changed. Refresh before answering.", 409)
                if body["action"] == "attach":
                    if interaction.owner is not None and interaction.owner != client:
                        if body.get("takeover") is not True:
                            return error(
                                "Confirm takeover to pause the other page at its checkpoint.", 409
                            )
                        if interaction.running:
                            interaction.interrupted = True
                            interaction.condition.notify_all()
                    interaction.owner = client
                    interaction.revision += 1
                elif body["action"] == "choose":
                    if interaction.running:
                        raise ValueError(
                            "Pause the current follow-up before choosing another step."
                        )
                    interaction.status = "ready"
                    interaction.revision += 1
                elif body["action"] == "begin":
                    interaction.touch()
                    mode = body.get("mode")
                    if mode not in {"verify", "assess"} or (
                        interaction.initial_action == "assess" and mode != "assess"
                    ):
                        raise ValueError("Choose the displayed follow-up.")
                    interaction.begin(mode)
                elif body["action"] == "answer":
                    interaction.touch()
                    if (
                        interaction.interrupted
                        or not interaction.prompt
                        or interaction.prompt["id"] != body.get("prompt_id")
                        or interaction.answer is not None
                    ):
                        return error("This prompt is no longer active. Resume the saved flow.", 409)
                    value = body.get("answer")
                    if not isinstance(value, str) or len(value) > 8000:
                        raise ValueError("Use an answer of at most 8,000 characters.")
                    if value == "cancel" and "draft" in body:
                        draft = body["draft"]
                        if (
                            not isinstance(draft, dict)
                            or set(draft) != {"text", "choice"}
                            or not all(
                                isinstance(v, str) and len(v) <= 8000 for v in draft.values()
                            )
                        ):
                            raise ValueError("The private draft is invalid.")
                        atomic_replace_json(
                            interaction.input_draft,
                            {
                                "schema_version": "scopebench.handoff.private_input.v1",
                                "prompt_key": interaction.prompt["key"],
                                **draft,
                            },
                        )
                    elif value not in {"back", "cancel"}:
                        if (
                            interaction.load_input_draft() is not None
                            and interaction.load_input_draft()["prompt_key"]
                            == interaction.prompt["key"]
                        ):
                            interaction.input_draft.unlink()
                    interaction.answer = value
                    interaction.revision += 1
                    interaction.condition.notify_all()
                else:
                    raise ValueError("Choose attach, begin, choose or answer.")
                interaction.receipts[body["operation_id"]] = fingerprint
                while len(interaction.receipts) > 256:
                    interaction.receipts.popitem(last=False)
                return interaction.snapshot(client)
        except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
            return error(exc)

    return app


def browser_follow_up(directory: Path, *, action: str = "choose", open_browser: bool = True) -> int:
    directory = directory.expanduser().resolve()
    with _locked(directory / "work/follow-up-browser", blocking=False):
        app = create_app(directory, action=action)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        address = f"http://127.0.0.1:{sock.getsockname()[1]}/"

        class FollowUpServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    print(f"Open your saved-result workspace: {address}", flush=True)
                    print(
                        "Keep this terminal open. Pause in the browser before leaving. Ctrl-C keeps the last confirmed audit checkpoint."
                    )
                    if open_browser:
                        await asyncio.to_thread(open_local, address)

        try:
            FollowUpServer(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
        except KeyboardInterrupt:
            pass
        finally:
            app.state.interaction.stop()
            sock.close()
    return 0
