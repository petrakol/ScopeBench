"""Private observer worksheet bound to one immutable report snapshot."""

from __future__ import annotations

import asyncio
import json
import secrets
import shlex
import shutil
import socket
import sys
import threading
from pathlib import Path
from typing import Any, get_args
from urllib.parse import urlsplit
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .pilot import OBSERVATION_FIELDS, TOLERANCES, _seconds, diagnose_pilot, parse_tolerances
from .quickstart import open_local
from .recorder import _locked
from .records import Activity, derive, parse_session
from .storage import atomic_bundle, atomic_new_json, atomic_replace_json, validate_run_parent
from .study import IDENTIFIER, file_hash, read_json

LIMIT = 262144
TEXT_LIMIT = 8000
SCHEMA = "scopebench.pilot.reference_workspace.v1"


def context(report: Path) -> dict:
    from .cli import replay_report

    report = report.expanduser().resolve()
    if replay_report(report)["evidence_kind"] != "observed":
        raise ValueError("a timing worksheet requires an observed report")
    manifest = read_json(report / "manifest.json")
    receipt = manifest.get("collection_receipt")
    plan = receipt.get("plan") if isinstance(receipt, dict) else None
    pilot = plan.get("pilot") if isinstance(plan, dict) else None
    limits = pilot.get("predeclared_tolerances") if isinstance(pilot, dict) else None
    if limits is None:
        limits = dict.fromkeys(TOLERANCES)
    limits = parse_tolerances(limits)
    assignments = read_json(report / "inputs/assignments.json")
    keys = {
        (a["assignment_id"], r["actor_id"], r["activity"])
        for a in assignments
        for r in a["work_requirements"]
    }
    for value in read_json(report / "inputs/sessions.json"):
        for item in derive(parse_session(value))["intervals"]:
            if item["activity"] != "measurement":
                keys.add((value["assignment_id"], item["actor_id"], item["activity"]))
    return {
        "report": str(report),
        "manifest": file_hash(report / "manifest.json"),
        "limits": limits,
        "assignments": [a["assignment_id"] for a in assignments],
        "rows": [
            {
                "assignment_id": a,
                "actor_id": actor,
                "activity": stage,
                "reference_seconds": None,
                "recording_burden_seconds": None,
                "omitted_work_reason": None,
            }
            for a, actor, stage in sorted(keys)
        ],
    }


def _reference(value: Any, bound: dict, *, final: bool) -> dict:
    fields = {
        "schema_version",
        "source_report_manifest_sha256",
        "observer_id",
        "timing_reference_description",
        "permission_reference",
        "predeclared_tolerances",
        "observations",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("reference has unknown or missing fields")
    if value["schema_version"] != "scopebench.pilot.reference.v1":
        raise ValueError("unsupported reference version")
    if value["source_report_manifest_sha256"] != bound["manifest"]:
        raise ValueError("reference belongs to another report snapshot")
    if parse_tolerances(value["predeclared_tolerances"]) != bound["limits"]:
        raise ValueError("the sealed plan tolerances cannot be changed here")
    for name in ("observer_id", "timing_reference_description", "permission_reference"):
        text = value[name]
        if not isinstance(text, str) or len(text) > TEXT_LIMIT:
            raise ValueError(f"{name} must be text of at most {TEXT_LIMIT} characters")
        if final and not text.strip():
            raise ValueError(f"supply the actual {name}")
    if value["observer_id"] and not IDENTIFIER.fullmatch(value["observer_id"]):
        raise ValueError("observer ID needs 1–96 letters, digits, dots, dashes or underscores")
    rows = value["observations"]
    if not isinstance(rows, list) or len(rows) > 1000:
        raise ValueError("supply at most 1000 observation rows")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != OBSERVATION_FIELDS:
            raise ValueError("observation has unknown or missing fields")
        if row["assignment_id"] not in bound["assignments"]:
            raise ValueError("choose an assignment from this report")
        actor = row["actor_id"]
        if not isinstance(actor, str) or not IDENTIFIER.fullmatch(actor):
            raise ValueError("each person needs a valid pseudonymous ID")
        if not isinstance(row["activity"], str) or row["activity"] not in set(
            get_args(Activity)
        ) - {"measurement"}:
            raise ValueError("choose an operational stage")
        for field in ("reference_seconds", "recording_burden_seconds"):
            _seconds(row[field], field)
        reason = row["omitted_work_reason"]
        if reason is not None and (
            not isinstance(reason, str) or not reason.strip() or len(reason) > TEXT_LIMIT
        ):
            raise ValueError("a note must be nonblank text or unknown")
        key = (row["assignment_id"], actor, row["activity"])
        if key in seen:
            raise ValueError("each assignment, person and stage may appear only once")
        seen.add(key)
    required = {(r["assignment_id"], r["actor_id"], r["activity"]) for r in bound["rows"]}
    if not required <= seen:
        raise ValueError("keep the planned and recorded rows; leave missing values unknown")
    return value


class ReferenceWorkspace:
    def __init__(self, report: Path, out: Path, resume: Path | None = None):
        self.bound = context(report)
        if resume is None:
            self.directory = validate_run_parent(out) / f"reference-{uuid4().hex}"
            source = {
                "schema_version": "scopebench.pilot.reference.v1",
                "source_report_manifest_sha256": self.bound["manifest"],
                "observer_id": "",
                "timing_reference_description": "",
                "permission_reference": "",
                "predeclared_tolerances": self.bound["limits"],
                "observations": self.bound["rows"],
            }
            value = {
                "schema_version": SCHEMA,
                "revision": 0,
                "report": self.bound["report"],
                "reference": source,
                "locked": False,
            }
            atomic_bundle(self.directory, lambda p: atomic_new_json(p / "draft.json", value))
        else:
            if resume.is_symlink():
                raise ValueError("reference workspace cannot be a symbolic link")
            self.directory = resume.expanduser().resolve()
            self.read()
        self.path = self.directory / "draft.json"

    def read(self) -> dict:
        path = self.directory / "draft.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
            raise ValueError("reference draft is missing, linked or too large")
        value = read_json(path)
        if (
            not isinstance(value, dict)
            or set(value) != {"schema_version", "revision", "report", "reference", "locked"}
            or value["schema_version"] != SCHEMA
        ):
            raise ValueError("unsupported reference workspace")
        if (
            type(value["revision"]) is not int
            or value["revision"] < 0
            or type(value["locked"]) is not bool
        ):
            raise ValueError("invalid reference revision or lock")
        if value["report"] != self.bound["report"]:
            raise ValueError("workspace is bound to another report")
        _reference(value["reference"], self.bound, final=value["locked"])
        if file_hash(Path(value["report"]) / "manifest.json") != self.bound["manifest"]:
            raise ValueError("the report snapshot changed")
        return value

    def state(self) -> dict:
        value = self.read()
        result = self.directory / "result"
        if result.exists():
            saved = read_json(result / "reference.json")
            if saved != value["reference"] or not value["locked"]:
                raise ValueError("locked reference no longer matches the diagnostic")
        return value | {
            "assignments": self.bound["assignments"],
            "required_rows": [
                [r["assignment_id"], r["actor_id"], r["activity"]] for r in self.bound["rows"]
            ],
            "directory": str(self.directory),
            "result_url": "/result" if result.is_dir() else None,
        }

    def update(self, action: str, expected: int, value: Any) -> dict:
        with _locked(self.directory / "draft.lock"):
            saved = self.read()
            # Exact retry after an uncertain lock is safe and cannot change observations.
            if action == "lock" and saved["locked"] and saved["reference"] == value:
                self._diagnose(saved)
                return self.state()
            if (
                action == "save"
                and not saved["locked"]
                and saved["revision"] == expected + 1
                and saved["reference"] == value
            ):
                return self.state()
            if expected != saved["revision"]:
                raise ValueError("the draft changed; refresh before saving")
            if saved["locked"]:
                raise ValueError(
                    "these observations are locked; start a separate worksheet for corrections"
                )
            if action not in {"save", "lock"}:
                raise ValueError("unsupported worksheet action")
            _reference(value, self.bound, final=action == "lock")
            if action == "lock" and context(Path(self.bound["report"])) != self.bound:
                raise ValueError(
                    "report inputs changed; keep the draft and use the exact original snapshot"
                )
            saved.update(reference=value, revision=saved["revision"] + 1, locked=action == "lock")
            atomic_replace_json(self.directory / "draft.json", saved)
            if action == "lock":
                self._diagnose(saved)
            return self.state()

    def _diagnose(self, saved: dict) -> None:
        target = self.directory / "result"
        if target.exists():
            return
        source = self.directory / "reference.json"
        if source.exists():
            if read_json(source) != saved["reference"]:
                raise ValueError("the immutable reference differs from the locked observations")
        else:
            atomic_new_json(source, saved["reference"])

        # Publish one stable result target; interruption before rename is safe to retry.
        def build(stage: Path) -> None:
            generated = diagnose_pilot(Path(self.bound["report"]), source, stage / "generated")
            for item in generated.iterdir():
                item.rename(stage / item.name)
            shutil.rmtree(stage / "generated")

        atomic_bundle(target, build)


def create_app(workspace: ReferenceWorkspace) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = secrets.token_urlsafe(32)
    lock = threading.RLock()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        try:
            host = urlsplit("http://" + request.headers.get("host", "")).hostname
        except ValueError:
            return JSONResponse({"error": "use this worksheet’s local address"}, status_code=403)
        origin = request.headers.get("origin")
        if host not in {"127.0.0.1", "localhost"} or (
            origin is not None and origin != "http://" + request.headers.get("host", "")
        ):
            return JSONResponse({"error": "use this worksheet’s local address"}, status_code=403)
        if (
            request.method == "POST"
            and request.headers.get("x-scopebench-token") != app.state.token
        ):
            return JSONResponse({"error": "reopen the worksheet to reconnect"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def page():
        return (
            Path(__file__)
            .with_name("reference.html")
            .read_text()
            .replace("__TOKEN__", app.state.token)
        )

    @app.get("/api/state")
    def state():
        try:
            with lock:
                return workspace.state()
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.get("/result", response_class=HTMLResponse)
    def result():
        try:
            with lock:
                if not workspace.state()["result_url"]:
                    return HTMLResponse(
                        "Lock observations before seeing recorder results.", status_code=409
                    )
                return (workspace.directory / "result/diagnostic.html").read_text()
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/action")
    async def action(request: Request):
        try:
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > LIMIT:
                    raise ValueError("worksheet request exceeds 256 KiB")

            def unique(pairs):
                value = {}
                for key, item in pairs:
                    if key in value:
                        raise ValueError("duplicate JSON field")
                    value[key] = item
                return value

            value = json.loads(
                raw,
                object_pairs_hook=unique,
                parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite value")),
            )
            if (
                not isinstance(value, dict)
                or set(value) != {"action", "revision", "reference"}
                or type(value["revision"]) is not int
            ):
                raise ValueError("supply an action, revision and reference")
            with lock:
                return workspace.update(value["action"], value["revision"], value["reference"])
        except (ValueError, KeyError, TypeError, RecursionError, UnicodeError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    return app


def reference(
    report: Path, out: Path, resume: Path | None = None, open_browser: bool = True
) -> int:
    workspace = ReferenceWorkspace(report, out, resume)
    with _locked(workspace.directory / "server.lock", blocking=False), socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        app = create_app(workspace)
        command = shlex.join(
            [
                sys.executable,
                "-m",
                "scopebench.cli",
                "handoff",
                "reference",
                str(report.resolve()),
                "--resume",
                str(workspace.directory),
            ]
        )

        class Server(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    print(f"Open the observer worksheet at {url}", flush=True)
                    print(f"Save before leaving. Resume with {command}", flush=True)
                    if open_browser:
                        await asyncio.to_thread(open_local, url)

        try:
            Server(uvicorn.Config(app, access_log=False, log_level="warning")).run(
                sockets=[listener]
            )
        except KeyboardInterrupt:
            pass
    return 0
