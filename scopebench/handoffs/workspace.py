"""Local navigation between the existing review tools.

Each tool keeps its own transport boundary and persisted records. Only fixed CLI
argument lists are launched. Browser input never becomes a shell command.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .quickstart import WORKSPACE_HOME_ENV, open_local
from .storage import validate_run_parent
from .study import read_json


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _local_open(url: str, *, timeout: float):
    return build_opener(ProxyHandler({}), _NoRedirect()).open(url, timeout=timeout)


class LocalWorkspaces:
    """Keep a single live child for each requested tool and saved input."""

    def __init__(self, root: Path):
        self.root = validate_run_parent(root.expanduser().absolute())
        self.children: dict[tuple, dict] = {}
        self.lock = threading.RLock()
        self.home_url = os.environ.get(WORKSPACE_HOME_ENV)

    def start(
        self,
        action: str,
        *,
        plan: Path | None = None,
        directory: Path | None = None,
        report: Path | None = None,
    ) -> dict:
        if action == "record" and directory is not None:
            existing = self._active_console(directory)
            if existing is not None:
                return existing
        args = [sys.executable, "-m", "scopebench.cli", "handoff"]
        if action in {"practice", "plan"}:
            args += [
                action,
                "--out",
                str(self.root / ("practice" if action == "practice" else "pilot-plans")),
            ]
            if action == "practice":
                args += ["--browser"]
            if directory is not None:
                args += ["--resume", str(directory.resolve())]
        elif action == "record":
            args += ["record", "--out", str(self.root / "record")]
            if directory is not None:
                args += ["--resume", str(directory.resolve())]
            elif plan is not None:
                args += ["--plan", str(plan.resolve()), "--confirmed-plan"]
            else:
                raise ValueError("Export and confirm a plan before starting a recording.")
        elif action in {"finish", "assess"} and directory is not None:
            args += [
                # Reuse the chooser while its in-page actions enforce operator roles.
                "finish",
                str(directory.resolve()),
                "--browser",
            ]
        elif action == "reference" and report is not None:
            args += [
                "reference",
                str(report.resolve()),
                "--out",
                str(self.root / "pilot-references"),
            ]
            if directory is not None:
                args += ["--resume", str(directory.resolve())]
        else:
            raise ValueError("Choose a supported local workspace and its saved input.")
        args += ["--no-open"]
        key = tuple(args)
        with self.lock:
            if directory is not None and action in {"practice", "plan", "reference"}:
                for candidate in self.children.values():
                    if candidate.get("action") != action or candidate["process"].poll() is not None:
                        continue
                    current_directory = self._child_directory(candidate)
                    if current_directory == str(directory.resolve()):
                        return {
                            "url": candidate["url"],
                            "action": action,
                            "directory": current_directory,
                        }
            item = self.children.get(key)
            if item and item["process"].poll() is None:
                return {
                    "url": item["url"],
                    "action": action,
                    "directory": item.get("directory") or (str(directory) if directory else None),
                }
            ready = threading.Event()
            process = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=os.environ
                | {"PYTHONUNBUFFERED": "1"}
                | ({WORKSPACE_HOME_ENV: self.home_url} if self.home_url else {}),
            )
            item = {"process": process, "url": None, "output": [], "thread": None, "action": action}
            self.children[key] = item

            def collect():
                assert process.stdout is not None
                for line in process.stdout:
                    if line.startswith("Recording directory: "):
                        item["directory"] = str(
                            Path(line.removeprefix("Recording directory: ").strip()).resolve()
                        )
                    item["output"] = (item["output"] + [line.strip()])[-12:]
                    match = re.search(r"http://127\.0\.0\.1:[0-9]+/", line)
                    if match:
                        item["url"] = match.group()
                        ready.set()
                process.stdout.close()
                ready.set()

            thread = threading.Thread(
                target=collect, name="scopebench-workspace-output", daemon=True
            )
            item["thread"] = thread
            thread.start()
            if not ready.wait(15) or item["url"] is None:
                self._stop(item)
                raise ValueError(
                    "The workspace could not start. " + " ".join(item["output"])[-1500:]
                )
            self._child_directory(item)
            return {
                "url": item["url"],
                "action": action,
                "directory": item.get("directory") or (str(directory) if directory else None),
            }

    @staticmethod
    def _child_directory(item: dict) -> str | None:
        try:
            if item.get("action") not in {"practice", "plan", "reference"}:
                directory = item.get("directory")
                return directory if isinstance(directory, str) else None
            with _local_open(item["url"] + "api/state", timeout=2) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return None
            state = json.loads(raw)
            value = (
                state.get("run_path") if item["action"] == "practice" else state.get("directory")
            )
            if isinstance(value, str):
                resolved = str(Path(value).resolve())
                item["directory"] = resolved
                return resolved
        except (ValueError, KeyError, TypeError, OSError):
            pass
        return None

    @staticmethod
    def _active_console(directory: Path) -> dict | None:
        """Reconnect only after the live server proves the saved recording binding."""
        directory = directory.expanduser().resolve()
        registry = directory / "active-console.json"
        try:
            if not registry.is_file() or registry.is_symlink() or registry.stat().st_size > 2048:
                return None
            value = read_json(registry)
            if (
                not isinstance(value, dict)
                or set(value) != {"schema_version", "url", "pid"}
                or value["schema_version"] != "scopebench.console.v1"
            ):
                return None
            pid = value["pid"]
            if type(pid) is not int or pid <= 0 or not isinstance(value["url"], str):
                return None
            url = urlsplit(value["url"])
            if (
                url.scheme != "http"
                or url.hostname != "127.0.0.1"
                or not url.port
                or url.path != "/"
                or url.query
                or url.fragment
                or url.username
                or url.password
            ):
                return None
            os.kill(pid, 0)
            with _local_open(value["url"] + "api/state", timeout=1) as response:
                payload = response.read(1048577)
                if len(payload) > 1048576:
                    return None
                state = json.loads(payload)
            session = read_json(directory / "work/session.json")
            if (
                not isinstance(state, dict)
                or not isinstance(state.get("session"), dict)
                or state.get("recording_directory") != str(directory)
                or state.get("session", {}).get("session_id") != session["session_id"]
                or state.get("session", {}).get("assignment_id") != session["assignment_id"]
            ):
                return None
            return {"url": value["url"], "action": "record", "directory": str(directory)}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @staticmethod
    def _stop(item: dict) -> None:
        process = item["process"]
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        thread = item["thread"]
        if thread is not None:
            thread.join(timeout=2)

    def close(self) -> None:
        with self.lock:
            for item in self.children.values():
                self._stop(item)
            self.children.clear()


def inventory(root: Path) -> list[dict]:
    """List supported saved work, without exposing participant contents."""
    from .study import read_json

    rows = []
    inspected = 0
    for folder, directories, files in os.walk(root, followlinks=False):
        path = Path(folder)
        directories[:] = [
            name
            for name in directories
            if name
            not in {
                "demo",
                "example",
                "evidence",
                "work",
                "run",
                "report",
                "reports",
                "result",
                ".git",
                ".venv",
                "inputs",
            }
            and not (path / name).is_symlink()
        ]
        inspected += 1
        if inspected > 2000:
            break
        marker, action, label, extra = None, None, None, {}
        if "practice.json" in files:
            marker, action, label = path / "practice.json", "practice", "Personal practice"
        elif "draft.json" in files and not (path / "draft.json").is_symlink():
            try:
                value = read_json(path / "draft.json")
                schema = value.get("schema_version") if isinstance(value, dict) else None
                if schema == "scopebench.pilot.worksheet.v1":
                    marker, action, label = path / "draft.json", "plan", "Pilot plan"
                elif schema == "scopebench.pilot.reference_workspace.v1":
                    marker, action, label = path / "draft.json", "reference", "Observer worksheet"
                    extra = {"report": value["report"]}
            except (ValueError, KeyError, OSError):
                continue
        elif (path / "run/run.json").is_file() and (path / "work/assignment.json").is_file():
            marker, action, label = path / "run/run.json", "record", "Recorded review"
        if marker is not None and not marker.is_symlink():
            try:
                modified = marker.stat().st_mtime
            except OSError:
                continue
            rows.append(
                {
                    "directory": str(path.resolve()),
                    "action": action,
                    "label": label,
                    "name": path.name,
                    "modified": modified,
                    **extra,
                }
            )
    return sorted(rows, key=lambda x: x["modified"], reverse=True)[:50]


def create_app(root: Path, demo: Path) -> FastAPI:
    root = validate_run_parent(root.expanduser().absolute())
    launcher = LocalWorkspaces(root)
    token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(app):
        yield
        await asyncio.to_thread(launcher.close)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.launcher = launcher
    app.state.token = token

    @app.get("/example/index.html", response_class=HTMLResponse)
    def example_page():
        page = (demo / "index.html").read_text().replace("connect-src 'none'", "connect-src 'self'")
        bridge = """<script>
window.scopebenchLaunch=async function(action){
 announce('Opening your local workspace…');
 const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),20000);
 try{const response=await fetch('/api/start',{method:'POST',headers:{'content-type':'application/json','x-scopebench-token':'__LAUNCH_TOKEN__'},body:JSON.stringify({action:action,directory:null}),signal:controller.signal});const value=await response.json();if(!response.ok)throw Error(value.error||'Workspace unavailable.');location.assign(value.url)}catch(e){dialog('The workspace could not open','<p>'+esc(e.message)+'</p><p>Your saved work has been kept. Return to your workspace to continue.</p>')}finally{clearTimeout(timer)}};
if(!document.querySelector('header a[href="/"]')){const home=document.createElement('a');home.href='/';home.textContent='Your saved workspace';home.style.cssText='display:inline-flex;align-items:center;min-height:44px;margin:12px 0;color:inherit';(document.querySelector('header')||document.body).append(home);}
</script>""".replace("__LAUNCH_TOKEN__", token)
        return page.replace("</body>", bridge + "</body>")

    app.mount("/example", StaticFiles(directory=demo, html=True), name="example")

    @app.middleware("http")
    async def local(request: Request, call_next):
        try:
            host = urlsplit("http://" + request.headers.get("host", "")).hostname
        except ValueError:
            host = None
        origin = request.headers.get("origin")
        if host not in {"127.0.0.1", "localhost"} or (
            origin is not None and origin != "http://" + request.headers.get("host", "")
        ):
            return JSONResponse({"error": "Use this workspace's local address."}, status_code=403)
        if request.method != "GET" and request.headers.get("x-scopebench-token") != token:
            return JSONResponse(
                {"error": "Reopen the workspace before continuing."}, status_code=403
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def page():
        return Path(__file__).with_name("workspace.html").read_text().replace("__TOKEN__", token)

    @app.get("/api/state")
    def state():
        return {"saved": inventory(root)}

    @app.post("/api/start")
    async def start(request: Request):
        try:
            raw = await request.body()
            if len(raw) > 4096:
                raise ValueError("Choose one saved workspace.")

            def unique(pairs):
                values = {}
                for key, item in pairs:
                    if key in values:
                        raise ValueError("Duplicate JSON field.")
                    values[key] = item
                return values

            value = json.loads(
                raw,
                object_pairs_hook=unique,
                parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Invalid number.")),
            )
            if not isinstance(value, dict) or set(value) != {"action", "directory"}:
                raise ValueError("Choose a workspace.")
            action, selected = value["action"], value["directory"]
            directory = None
            report = None
            if selected is not None:
                candidates = inventory(root)
                chosen = next(
                    (r for r in candidates if r["directory"] == selected and r["action"] == action),
                    None,
                )
                if chosen is None:
                    raise ValueError("That saved workspace is unavailable. Refresh the list.")
                directory = Path(chosen["directory"])
                report = Path(chosen["report"]) if "report" in chosen else None
            elif action not in {"practice", "plan"}:
                raise ValueError("Choose saved work or start practice or planning.")
            launcher.home_url = str(request.base_url)
            return await asyncio.to_thread(
                launcher.start, action, directory=directory, report=report
            )
        except (ValueError, TypeError, RecursionError, UnicodeError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    return app


def workspace(out: Path, *, open_browser: bool = True) -> int:
    from .quickstart import quickstart

    root = validate_run_parent(out.expanduser().absolute())
    with contextlib.redirect_stdout(io.StringIO()):
        demo = quickstart(root / "demo", open_browser=False)
    app = create_app(root, demo)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/example/index.html?workspace=1"

        class Server(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    print(f"Open ScopeBench: {url}", flush=True)
                    print(
                        "Keep this terminal open. Saved work can be reopened from this workspace.",
                        flush=True,
                    )
                    if open_browser:
                        await asyncio.to_thread(open_local, url)

        try:
            Server(uvicorn.Config(app, log_level="warning", access_log=False)).run(sockets=[sock])
        except KeyboardInterrupt:
            pass
        finally:
            app.state.launcher.close()
    return 0
