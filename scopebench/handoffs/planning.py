"""Private pilot planning through the existing work-plan validators.

A saved worksheet is authoring material. It creates no session and grants no
permission. Exported versions are immutable and remain separate from drafts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import secrets
import socket
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .pilot import PILOT_TEXT_FIELDS, TOLERANCES, pilot_missing_decisions
from .quickstart import open_local, workspace_link
from .record import PLAN_SELECTION_SCHEMA, _command, _work_plan
from .recorder import _locked
from .storage import (
    atomic_bundle,
    atomic_new_json,
    atomic_replace_json,
    encoded_json,
    validate_run_parent,
)
from .study import default_study_dir, file_hash, load_study, read_json
from .workflow import provenance

SCHEMA = "scopebench.pilot.worksheet.v1"
TASKS = {"retry_clean", "retry_repair", "retry_policy"}
CONDITIONS = {"ordinary", "checklist", "evidence"}
ROLES = {"", "preparer", "reviewer", "respondent", "maintainer", "verifier", "facilitator"}
STAGES = {"preparation", "review", "clarification", "response", "repair", "recheck", "verification"}
TEXT_KEYS = PILOT_TEXT_FIELDS | TOLERANCES
LIMIT = 131072


def initial_worksheet() -> dict:
    return {
        "task": "",
        "condition": "",
        "people": [{"id": "", "role": "reviewer", "work": []}],
        **{key: "" for key in TEXT_KEYS},
        "workflow": "Partner API retry policy maintenance review",
        "source_commit": provenance()["source_commit"] or "",
    }


def parse_worksheet(value: object) -> dict:
    if not isinstance(value, dict) or set(value) != set(initial_worksheet()):
        raise ValueError("The worksheet has missing or unsupported fields.")
    for key in TEXT_KEYS | {"task", "condition"}:
        if not isinstance(value[key], str) or len(value[key]) > 8000:
            raise ValueError("Worksheet fields must be text of at most 8,000 characters.")
    if value["task"] not in TASKS | {""} or value["condition"] not in CONDITIONS | {""}:
        raise ValueError("Choose a supported pilot task and handoff.")
    people = value["people"]
    if not isinstance(people, list) or not 1 <= len(people) <= 100:
        raise ValueError("The worksheet needs between 1 and 100 people.")
    for i, person in enumerate(people):
        if not isinstance(person, dict) or set(person) != {"id", "role", "work"}:
            raise ValueError("Each person needs an ID, role and planned stages.")
        if not isinstance(person["id"], str) or len(person["id"]) > 96:
            raise ValueError("A person ID must be at most 96 characters.")
        if not isinstance(person["role"], str) or person["role"] not in ROLES:
            raise ValueError("Choose a supported operational role.")
        if i == 0 and person["role"] != "reviewer":
            raise ValueError("The first person is the assigned reviewer.")
        work = person["work"]
        if (
            not isinstance(work, list)
            or any(not isinstance(s, str) or s not in STAGES for s in work)
            or len(work) != len(set(work))
        ):
            raise ValueError("Choose each supported operational stage once per person.")
    return value


def completed_plan(worksheet: dict, confirmed: object) -> dict:
    value = parse_worksheet(worksheet)
    if confirmed is not True:
        raise ValueError(
            "Review the plan and confirm the actual operational scope before exporting."
        )
    if value["task"] not in TASKS or value["condition"] not in CONDITIONS:
        raise ValueError("Choose the assigned task and handoff.")
    pilot = {key: value[key].strip() or None for key in PILOT_TEXT_FIELDS}
    tolerances = {}
    for key in TOLERANCES:
        raw = value[key].strip()
        if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", raw):
            raise ValueError("Enter all three limits as finite nonnegative numbers.")
        number = float(raw)
        if not math.isfinite(number) or (number == 0 and any(c in "123456789" for c in raw)):
            raise ValueError("Limits must be finite and large enough to retain their value.")
        if key == "max_missing_actor_stages" and (not raw.isdecimal() or number > 9007199254740991):
            raise ValueError("Missed stages must be a whole count from 0 to 9007199254740991.")
        tolerances[key] = number
    pilot["predeclared_tolerances"] = tolerances
    if not re.fullmatch(r"[a-fA-F0-9]{40}", str(pilot["source_commit"])):
        raise ValueError("Use the full 40-character source revision.")
    people = value["people"]
    plan = _work_plan(
        {
            "participants": [{"actor_id": p["id"].strip(), "role": p["role"]} for p in people],
            "work_scope_declared": True,
            "work_requirements": [
                {"actor_id": p["id"].strip(), "activity": stage}
                for p in people
                for stage in p["work"]
            ],
            "pilot": pilot,
        },
        people[0]["id"].strip(),
    )
    if "review" not in people[0]["work"]:
        raise ValueError("Include Review for the assigned reviewer.")
    if value["task"] == "retry_policy" and (
        "clarification" not in people[0]["work"]
        or not any(p["role"] == "respondent" and "response" in p["work"] for p in people[1:])
    ):
        raise ValueError(
            "The missing-policy task needs the reviewer to ask and a separate policy owner to answer."
        )
    missing = pilot_missing_decisions(pilot)
    missing.extend(
        key for key in ("pilot_size_and_reason", "training_and_task_exposure") if not pilot.get(key)
    )
    if missing:
        raise ValueError("Complete these pilot decisions: " + ", ".join(missing))
    study = load_study(default_study_dir().with_name("software_handoff_pilot_v2"))
    plan["selection"] = {
        "schema_version": PLAN_SELECTION_SCHEMA,
        "study_id": study["study_id"],
        "study_hash": study["study_hash"],
        "case_id": value["task"],
        "condition_id": value["condition"],
        "reviewer_id": people[0]["id"].strip(),
    }
    return _work_plan(plan, people[0]["id"].strip())


def _read_draft(directory: Path) -> dict:
    path = directory / "draft.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("The saved planning draft is missing, linked or too large.")
    value = read_json(path)
    if (
        not isinstance(value, dict)
        or set(value) != {"schema_version", "revision", "worksheet", "page", "operation"}
        or value["schema_version"] != SCHEMA
    ):
        raise ValueError("Unsupported planning draft. Keep its original bytes.")
    if (
        type(value["revision"]) is not int
        or value["revision"] < 0
        or type(value["page"]) is not int
        or not 0 <= value["page"] <= 4
    ):
        raise ValueError("Invalid draft revision or step.")
    parse_worksheet(value["worksheet"])
    op = value["operation"]
    if op is not None and (
        not isinstance(op, dict)
        or set(op) != {"id", "sha256"}
        or not re.fullmatch(r"[a-zA-Z0-9-]{1,80}", str(op["id"]))
        or not re.fullmatch(r"[a-f0-9]{64}", str(op["sha256"]))
    ):
        raise ValueError("Invalid saved planning operation.")
    return value


EXPORT_SCHEMA = "scopebench.pilot.plan_export.v2"


def _worksheet_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def saved_export(directory: Path, identifier: str) -> dict:
    """Validate a saved plan version without changing its original bytes."""
    if not re.fullmatch(r"[A-Za-z0-9-]{1,80}", identifier):
        raise ValueError("Choose a saved plan version.")
    root = directory / "exports"
    export = root / identifier
    if root.is_symlink() or export.is_symlink() or not export.is_dir():
        raise ValueError("Use the original saved export directory.")
    target, receipt_path = export / "plan.json", export / "receipt.json"
    for path in (target, receipt_path):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
            raise ValueError("The saved export is missing, linked or too large.")
    receipt = read_json(receipt_path)
    legacy_fields = {"operation", "path", "reviewer_id", "command", "task", "condition"}
    versioned_fields = legacy_fields | {
        "schema_version",
        "plan_sha256",
        "worksheet_sha256",
        "exported_at",
    }
    if not isinstance(receipt, dict) or set(receipt) not in (legacy_fields, versioned_fields):
        raise ValueError("The export receipt has missing or unsupported fields.")
    operation = receipt["operation"]
    if (
        not isinstance(operation, dict)
        or set(operation) != {"id", "sha256"}
        or operation["id"] != identifier
        or not isinstance(operation["sha256"], str)
        or not re.fullmatch(r"[a-f0-9]{64}", operation["sha256"])
        or receipt["path"] != str(target)
        or not all(
            isinstance(receipt[k], str) for k in ("reviewer_id", "command", "task", "condition")
        )
    ):
        raise ValueError("The receipt does not identify this saved plan version.")
    plan_value = _work_plan(read_json(target), receipt["reviewer_id"])
    selected = plan_value.get("selection") or {}
    if selected and (
        selected["reviewer_id"] != receipt["reviewer_id"]
        or selected["case_id"] != receipt["task"]
        or selected["condition_id"] != receipt["condition"]
    ):
        raise ValueError("The saved plan allocation differs from its export receipt.")
    verified = receipt.get("schema_version") == EXPORT_SCHEMA
    if set(receipt) == versioned_fields:
        worksheet_path = export / "worksheet.json"
        if (
            worksheet_path.is_symlink()
            or not worksheet_path.is_file()
            or worksheet_path.stat().st_size > LIMIT
        ):
            raise ValueError("The saved worksheet is missing, linked or too large.")
        worksheet = parse_worksheet(read_json(worksheet_path))
        if _worksheet_hash(worksheet) != receipt["worksheet_sha256"]:
            raise ValueError("The saved worksheet changed after review.")
        if not verified or not isinstance(receipt["exported_at"], str):
            raise ValueError("Unsupported saved export version.")
        for name in ("plan_sha256", "worksheet_sha256"):
            if not isinstance(receipt[name], str) or not re.fullmatch(
                r"[a-f0-9]{64}", receipt[name]
            ):
                raise ValueError("The export receipt has an invalid fingerprint.")
        if file_hash(target) != receipt["plan_sha256"]:
            raise ValueError(
                "The saved plan changed after review. Keep the original and export a newly reviewed version."
            )
    return receipt | {"integrity_verified": verified}


def export_inventory(directory: Path, worksheet: dict) -> dict:
    root = directory / "exports"
    if not root.exists():
        return {"exports": [], "export_errors": []}
    if root.is_symlink() or not root.is_dir():
        return {
            "exports": [],
            "export_errors": [
                {"id": "exports", "error": "The export inventory is linked or unavailable."}
            ],
        }
    versions, errors = [], []
    entries: list[tuple[int, Path]] = []
    for path in root.iterdir():
        if path.name.startswith(".scopebench-") and path.name.endswith(".publish.lock"):
            continue
        try:
            entries.append((path.lstat().st_mtime_ns, path))
        except OSError:
            continue
    paths = [path for _, path in sorted(entries, key=lambda x: (x[0], x[1].name), reverse=True)]
    current = _worksheet_hash(worksheet)
    for path in paths[:100]:
        try:
            receipt = saved_export(directory, path.name)
            versions.append(receipt | {"draft_matches": receipt.get("worksheet_sha256") == current})
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append({"id": path.name, "error": str(exc)})
    return {"exports": versions, "export_errors": errors}


def prepare(out: Path, resume: Path | None = None) -> Path:
    if resume is not None:
        raw = resume.expanduser().absolute()
        if raw.is_symlink():
            raise ValueError("Resume the original planning directory.")
        directory = validate_run_parent(raw)
        _read_draft(directory)
        return directory
    parent = validate_run_parent(out)
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="plan-", dir=parent))
    atomic_new_json(
        directory / "draft.json",
        {
            "schema_version": SCHEMA,
            "revision": 0,
            "worksheet": initial_worksheet(),
            "page": 0,
            "operation": None,
        },
    )
    return directory


def create_app(directory: Path) -> FastAPI:
    directory = prepare(directory, resume=directory)
    token = secrets.token_urlsafe(32)
    from .workspace import LocalWorkspaces

    launchers: dict[str, LocalWorkspaces] = {}

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            for child in launchers.values():
                child.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.launchers = launchers
    app.state.token = token
    app.state.directory = directory

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        try:
            host = urlsplit("http://" + request.headers.get("host", ""))
        except ValueError:
            return JSONResponse(
                {"detail": "Use this planner on its local address."}, status_code=403
            )
        if (
            host.hostname != "127.0.0.1"
            or request.client is None
            or request.client.host not in {"127.0.0.1", "testclient"}
        ):
            return JSONResponse(
                {"detail": "Use this planner on its local address."}, status_code=403
            )
        origin = request.headers.get("origin")
        if origin is not None and origin != "http://" + request.headers.get("host", ""):
            return JSONResponse(
                {"detail": "The page origin does not match this planner."}, status_code=403
            )
        if request.method != "GET" and request.headers.get("x-scopebench-token") != token:
            return JSONResponse(
                {"detail": "Reopen the local planner page before saving."}, status_code=403
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
        return response

    def state():
        draft = _read_draft(directory)
        return {
            **draft,
            **export_inventory(directory, draft["worksheet"]),
            "directory": str(directory),
            "resume_command": _command("plan", "--resume", str(directory)),
        }

    @app.get("/", response_class=HTMLResponse)
    def page():
        return workspace_link(
            Path(__file__).with_name("planning.html").read_text().replace("__TOKEN__", token)
        )

    @app.get("/api/state")
    def get_state():
        with _locked(directory / "draft.json"):
            return state()

    @app.get("/api/export/{identifier}")
    def inspect_export(identifier: str):
        try:
            with _locked(directory / "draft.json"):
                receipt = saved_export(directory, identifier)
                if not receipt["integrity_verified"]:
                    raise ValueError(
                        "This legacy version needs a new reviewed export before reuse."
                    )
                worksheet = read_json(directory / "exports" / identifier / "worksheet.json")
                return {"export": receipt, "worksheet": worksheet}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/launch")
    async def launch(request: Request):
        try:
            raw = await request.body()
            if len(raw) > 1024:
                raise ValueError("The launch request is too large.")

            def unique(pairs):
                result = {}
                for key, child in pairs:
                    if key in result:
                        raise ValueError("Duplicate launch fields are refused.")
                    result[key] = child
                return result

            body = json.loads(raw, object_pairs_hook=unique)
            if (
                not isinstance(body, dict)
                or set(body) != {"export_id", "confirmed"}
                or body["confirmed"] is not True
            ):
                raise ValueError(
                    "The assigned reviewer must choose to record this local assignment."
                )
            identifier = body["export_id"]
            if not isinstance(identifier, str) or not re.fullmatch(
                r"[A-Za-z0-9-]{1,80}", identifier
            ):
                raise ValueError("Choose a saved plan version.")
            with _locked(directory / "draft.json"):
                receipt = saved_export(directory, identifier)
                if not receipt["integrity_verified"]:
                    raise ValueError(
                        "This legacy version has no saved integrity receipt. Review the draft and export a new version before recording."
                    )
                target = directory / "exports" / identifier / "plan.json"
                launch_root = directory / "launches" / identifier
                for item in (directory / "launches", launch_root, launch_root / "record"):
                    if item.is_symlink():
                        raise ValueError(
                            "The saved launch location is linked; keep it unchanged and inspect the original recording."
                        )
                record_root = launch_root / "record"
                candidates = list(record_root.iterdir()) if record_root.exists() else []
                if len(candidates) > 1:
                    raise ValueError(
                        "More than one recording exists for this plan version. Choose the intended recording from your saved workspace."
                    )
                manager = launchers.setdefault(identifier, LocalWorkspaces(launch_root))
                if candidates:
                    candidate = candidates[0]
                    if candidate.is_symlink() or not candidate.is_dir():
                        raise ValueError(
                            "The original launch is incomplete or linked. Keep it unchanged and inspect the saved workspace."
                        )
                    from .workflow import load_run

                    run = load_run(candidate / "run")
                    if run.get("plan") != read_json(target):
                        raise ValueError(
                            "The original recording differs from this reviewed plan. No new assignment was created."
                        )
                    return manager.start("record", directory=candidate)
                return manager.start("record", plan=target)
        except (ValueError, KeyError, TypeError, UnicodeError, OSError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/action")
    async def action(request: Request):
        try:
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > LIMIT:
                    raise ValueError("The worksheet exceeds 128 KiB. Shorten the entries.")

            def unique(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError("Duplicate JSON fields are refused.")
                    result[key] = value
                return result

            def constant(value):
                raise ValueError("Numbers must be finite.")

            body = json.loads(raw, object_pairs_hook=unique, parse_constant=constant)
            if not isinstance(body, dict) or set(body) != {
                "action",
                "operation_id",
                "expected_revision",
                "worksheet",
                "page",
                "confirmed",
            }:
                raise ValueError("The planning action has missing or unsupported fields.")
            if (
                body["action"] not in {"save", "export"}
                or not isinstance(body["operation_id"], str)
                or not re.fullmatch(r"[A-Za-z0-9-]{1,80}", body["operation_id"])
            ):
                raise ValueError("Unsupported planning operation.")
            if (
                type(body["expected_revision"]) is not int
                or body["expected_revision"] < 0
                or type(body["page"]) is not int
                or not 0 <= body["page"] <= 4
                or type(body["confirmed"]) is not bool
            ):
                raise ValueError("Invalid planning revision, step or confirmation.")
            parse_worksheet(body["worksheet"])
            fingerprint = hashlib.sha256(
                json.dumps(body, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            op = {"id": body["operation_id"], "sha256": fingerprint}
            with _locked(directory / "draft.json"):
                current = _read_draft(directory)
                exports = directory / "exports"
                if exports.is_symlink():
                    raise ValueError("The export directory cannot be a symbolic link.")
                export = exports / body["operation_id"]
                if export.is_symlink():
                    raise ValueError("An exported version cannot be a symbolic link.")
                if export.exists():
                    if (export / "receipt.json").is_symlink() or (
                        export / "plan.json"
                    ).is_symlink():
                        raise ValueError("An exported version cannot contain symbolic links.")
                    receipt = saved_export(directory, body["operation_id"])
                    if receipt["operation"] != op:
                        raise ValueError("This operation ID belongs to different content.")
                    return {**state(), "export": saved_export(directory, body["operation_id"])}
                if (
                    current["operation"] is not None
                    and current["operation"]["id"] == body["operation_id"]
                ):
                    if current["operation"] != op:
                        raise ValueError("This operation ID belongs to different content.")
                    return state()
                if current["revision"] != body["expected_revision"]:
                    raise HTTPException(
                        409,
                        "This draft changed in another page. Reopen to inspect the saved version; your current entries remain visible.",
                    )
                if body["action"] == "save":
                    updated = {
                        "schema_version": SCHEMA,
                        "revision": current["revision"] + 1,
                        "worksheet": body["worksheet"],
                        "page": body["page"],
                        "operation": op,
                    }
                    if len(encoded_json(updated)) > LIMIT:
                        raise ValueError("The saved draft exceeds 128 KiB. Shorten the entries.")
                    atomic_replace_json(directory / "draft.json", updated)
                    return state()
                plan_value = completed_plan(body["worksheet"], body["confirmed"])
                study = default_study_dir().with_name("software_handoff_pilot_v2")
                target = export / "plan.json"
                command = _command(
                    "record",
                    "--study",
                    str(study),
                    "--case",
                    body["worksheet"]["task"],
                    "--condition",
                    body["worksheet"]["condition"],
                    "--plan",
                    str(target),
                )
                receipt = {
                    "schema_version": EXPORT_SCHEMA,
                    "plan_sha256": hashlib.sha256(encoded_json(plan_value)).hexdigest(),
                    "worksheet_sha256": _worksheet_hash(body["worksheet"]),
                    "exported_at": datetime.now(timezone.utc).isoformat(),
                    "operation": op,
                    "path": str(target),
                    "reviewer_id": plan_value["participants"][0]["actor_id"],
                    "command": command,
                    "task": body["worksheet"]["task"],
                    "condition": body["worksheet"]["condition"],
                }

                def build(stage):
                    atomic_new_json(stage / "plan.json", plan_value)
                    atomic_new_json(stage / "receipt.json", receipt)
                    atomic_new_json(stage / "worksheet.json", body["worksheet"])

                atomic_bundle(export, build)
                return {**state(), "export": saved_export(directory, body["operation_id"])}
        except HTTPException:
            raise
        except (ValueError, KeyError, TypeError, RecursionError, UnicodeError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    return app


def plan(out: Path, *, resume: Path | None = None, open_browser: bool = True) -> int:
    directory = prepare(out, resume)
    with (
        _locked(directory / "planner-server", blocking=False),
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener,
    ):
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        app = create_app(directory)

        class PlannerServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    print(f"Open your pilot planner: {url}", flush=True)
                    print(f"Private draft: {directory}", flush=True)
                    print(
                        f"Resume later: {_command('plan', '--resume', str(directory))}", flush=True
                    )
                    print(
                        "Save in the page before closing. Ctrl-C stops the planner. Saving a plan never starts a recording.",
                        flush=True,
                    )
                    if open_browser:
                        await asyncio.to_thread(open_local, url)

        try:
            PlannerServer(uvicorn.Config(app, access_log=False, log_level="warning")).run(
                sockets=[listener]
            )
        except KeyboardInterrupt:
            pass
    return 0
