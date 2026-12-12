"""Verify a wheel outside checkout with only its locked runtime dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY_PACKS = ("software_handoff_v1", "software_handoff_pilot_v2", "personal_practice_v3")


def package_files() -> set[str]:
    """The tested source owns the application inventory; no duplicate module list."""
    return {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "scopebench").rglob("*")
        if path.is_file() and path.suffix in {".py", ".html"} and "__pycache__" not in path.parts
    }


SMOKE = """
import json
import importlib.util
import re
import sys
from importlib.metadata import distribution
from pathlib import Path
import scopebench
from scopebench.handoffs.study import default_study_dir, load_study
from scopebench.handoffs.web import create_app

package = Path(scopebench.__file__).resolve().parent
assert Path(sys.prefix).resolve() in package.parents, (sys.prefix, package)
assert (package / 'handoffs/review.html').is_file()
assert (package / 'handoffs/practice.html').is_file()
study_dir = default_study_dir().resolve()
assert Path(sys.prefix).resolve() in study_dir.parents, (sys.prefix, study_dir)
study = load_study(study_dir)
assert len(study['cases']) == 5
pilot_dir = study_dir.parent / 'software_handoff_pilot_v2'
pilot = load_study(pilot_dir)
assert len(pilot['cases']) >= 3
training = load_study(study_dir.parent / 'personal_practice_v3')
assert training['study_id'] == 'personal_practice_v3'
assert [case['case_id'] for case in training['cases']] == ['display_name']
assert (package / 'handoffs/summary.html').is_file()
for page in ('planning.html', 'reference.html', 'assessment.html'):
    assert (package / 'handoffs' / page).is_file()
from scopebench.handoffs.planning import initial_worksheet, completed_plan
from scopebench.handoffs.reference import ReferenceWorkspace
from scopebench.handoffs.assessment_browser import browser_follow_up
assert initial_worksheet()['people'][0]['role'] == 'reviewer'
assert callable(completed_plan) and callable(ReferenceWorkspace) and callable(browser_follow_up)

from scopebench.handoffs.assessment_flow import follow_up
from scopebench.handoffs.assessment_attempts import parse_assessment_attempt
from scopebench.handoffs.pilot import diagnose_pilot
assert callable(follow_up) and callable(diagnose_pilot) and callable(parse_assessment_attempt)
assert {c['condition_id'] for c in study['conditions']} == {'ordinary', 'checklist', 'evidence'}
metadata = distribution('scopebench')
entry = next(point for point in metadata.entry_points if point.name == 'scopebench')
assert entry.value == 'scopebench.cli:main'
runtime = set()
for requirement in metadata.requires or []:
    if 'extra ==' in requirement:
        continue
    runtime.add(re.split(r'[<=>!\\[\\s]', requirement, maxsplit=1)[0].lower().replace('_', '-'))
assert runtime == {'pydantic', 'fastapi', 'uvicorn'}, runtime
for development_module in ('pytest', 'httpx', 'mypy', 'pip_audit', 'ruff'):
    assert importlib.util.find_spec(development_module) is None, development_module
print(json.dumps({'wheel_package': str(package), 'resources': 'ok', 'runtime_dependencies': sorted(runtime)}))
"""

SERVER_SMOKE = """
import http.client
import json
import socket
import sys
import threading
from pathlib import Path
import uvicorn
from scopebench.handoffs.web import create_app
from scopebench.handoffs.study import default_study_dir
from scopebench.handoffs.verification import verify_artifact

work = Path(sys.argv[1])
app = create_app(work / 'assignment.json')
ready = threading.Event()
errors = []
class ReadyServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        ready.set()
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
    listener.bind(('127.0.0.1', 0))
    listener.listen()
    port = listener.getsockname()[1]
    server = ReadyServer(uvicorn.Config(app, log_level='error', access_log=False, timeout_graceful_shutdown=1))
    def serve():
        try:
            server.run(sockets=[listener])
        except BaseException as error:
            errors.append(str(error))
        finally:
            ready.set()
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        assert ready.wait(5) and server.started and not errors, errors
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        try:
            connection.request('GET', '/')
            response = connection.getresponse()
            assert response.status == 200 and 'ScopeBench' in response.read().decode()
        finally:
            connection.close()
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        try:
            connection.request('GET', '/api/state')
            response = connection.getresponse()
            state = json.loads(response.read())
            assert state['participant'] == {} and state['artifact'] is None
            assert state['next_action']['target'] == 'takeover'
        finally:
            connection.close()
    finally:
        server.should_exit = True
        thread.join(5)
        if thread.is_alive():
            server.force_exit = True
            thread.join(2)
        assert not thread.is_alive() and not errors, errors
# This is a fixed trusted development function, not an observed study record.
result = verify_artifact(default_study_dir(), 'clamp_correct', work / 'workspace/solution.py', allow_execution=True, assignment_id='wheel-assignment', session_id='wheel-session')
assert result['accepted'], result
"""


PRACTICE_BROWSER_SMOKE = """
import http.client
import json
import socket
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
import uvicorn
from scopebench.handoffs.practice import PracticeSession
from scopebench.handoffs.practice_browser import create_app

@contextmanager
def running(session, resumed=False):
    app = create_app(session, resumed=resumed)
    ready = threading.Event()
    errors = []
    class ReadyServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        port = listener.getsockname()[1]
        origin = f'http://127.0.0.1:{port}'
        server = ReadyServer(uvicorn.Config(app, log_level='error', access_log=False, timeout_graceful_shutdown=1))
        def serve():
            try:
                server.run(sockets=[listener])
            except BaseException as error:
                errors.append(str(error))
            finally:
                ready.set()
        def request(method, path, payload=None):
            connection = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
            try:
                connection.request(method, path,
                    body=json.dumps(payload) if payload is not None else None,
                    headers={'Content-Type': 'application/json', 'Origin': origin,
                        'x-scopebench-token': app.state.token})
                response = connection.getresponse()
                content = response.read().decode('utf-8')
                assert response.status == 200, (response.status, content)
                return content
            finally:
                connection.close()
        def action(name, **values):
            current = json.loads(request('GET', '/api/state'))
            return json.loads(request('POST', '/api/action', {
                'action': name, 'operation_id': uuid4().hex, 'client_id': 'installed-wheel',
                'expected_revision': current['revision'], **values}))
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            assert ready.wait(5) and server.started and not errors, errors
            yield request, action
        finally:
            server.should_exit = True
            thread.join(5)
            if thread.is_alive():
                server.force_exit = True
                thread.join(2)
            assert not thread.is_alive() and not errors, errors

parent = Path(sys.argv[1])
with PracticeSession(parent) as session, running(session) as (request, action):
    page = request('GET', '/')
    assert 'ScopeBench' in page and '__SESSION_TOKEN__' not in page
    original = json.loads(request('GET', '/api/state'))
    assert original['phase'] == 'intro' and not original['active']
    assert action('attach')['revision'] == original['revision']
    assert action('start')['active']
    assert action('lookup')['policy_maximum'] == 24
    assert action('set_maximum', maximum=24)['selected_maximum'] == 24
    submitted = action('submit', run_checks=True)
    assert submitted['latest_check']['summary'] == '6 of 6 passed'
    assert len(submitted['attempts']) == 1
    finished = action('finish')
    assert finished['phase'] == 'finished' and not finished['active']
    assert Path(finished['receipt_path']).is_file()
    assert json.loads(request('GET', '/api/state'))['phase'] == 'finished'
    assert 'ScopeBench' in request('GET', '/')
    saved_run = session.run
    before = {path.relative_to(saved_run): path.read_bytes()
        for path in saved_run.rglob('*') if path.is_file()}

with PracticeSession(parent, resume=saved_run) as resumed, running(resumed, resumed=True) as (request, action):
    current = json.loads(request('GET', '/api/state'))
    assert current['resumed'] and not current['active']
    assert current['selected_maximum'] == 24
    assert current['latest_check']['summary'] == '6 of 6 passed'
    assert len(current['attempts']) == 1 and current['receipt_path']
    assert action('attach')['phase'] == 'submitted'
    assert before == {path.relative_to(saved_run): path.read_bytes()
        for path in saved_run.rglob('*') if path.is_file()}
print('Installed browser practice, real HTTP, saved receipt and resume passed.')
"""


def frozen_study_inventory(root: Path = ROOT) -> dict[str, str]:
    """Bind every supported source pack after validating its complete freeze."""
    from scopebench.handoffs.study import file_hash, load_study

    inventory = {}
    for pack in STUDY_PACKS:
        directory = root / "studies" / pack
        study = load_study(directory)
        if study["study_id"] != pack:
            raise ValueError("study catalog name differs from frozen identity")
        inventory.update(
            {pack + "/" + name: sha for name, sha in study["manifest"]["files"].items()}
        )
        inventory[pack + "/freeze_manifest.json"] = file_hash(directory / "freeze_manifest.json")
    return inventory


def verify_inventory(wheel: Path) -> None:
    study_files = frozen_study_inventory()
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    metadata = {name.split("/", 1)[0] for name in names if name.endswith(".dist-info/WHEEL")}
    if len(metadata) != 1 or not next(iter(metadata)).startswith("scopebench-"):
        raise ValueError("expected one ScopeBench distribution")
    distribution = next(iter(metadata)).removesuffix(".dist-info")
    study_prefix = f"{distribution}.data/data/share/scopebench/studies/"
    allowed = package_files() | {study_prefix + name for name in study_files}
    unexpected = {
        name
        for name in names
        if name not in allowed and not name.startswith(f"{distribution}.dist-info/")
    }
    missing = allowed - set(names)
    if unexpected or missing:
        raise ValueError(
            f"wheel inventory differs: unexpected={sorted(unexpected)}, missing={sorted(missing)}"
        )
    with zipfile.ZipFile(wheel) as archive:
        for name, expected in study_files.items():
            if hashlib.sha256(archive.read(study_prefix + name)).hexdigest() != expected:
                raise ValueError(f"frozen study resource differs from source: {name}")


def run(command: list[str], *, cwd: Path, env: dict[str, str], timeout: float = 30) -> None:
    """Bound every install and smoke operation with its failing command visible."""
    try:
        subprocess.run(command, check=True, cwd=cwd, env=env, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"package check timed out after {timeout}s: {command[0:3]}") from error


def check_wheel(wheel: Path) -> None:
    verify_inventory(wheel)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="scopebench-wheel-") as temporary:
        root = Path(temporary)
        environment = root / "venv"
        venv.EnvBuilder(
            with_pip=False, system_site_packages=False, symlinks=os.name != "nt"
        ).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        command = environment / ("Scripts/scopebench.exe" if os.name == "nt" else "bin/scopebench")
        requirements = root / "runtime.txt"
        run(
            [
                "uv",
                "export",
                "--quiet",
                "--locked",
                "--no-dev",
                "--no-emit-project",
                "--format",
                "requirements.txt",
                "--output-file",
                str(requirements),
            ],
            cwd=ROOT,
            env=env,
            timeout=60,
        )
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--require-hashes",
                "--no-deps",
                "-r",
                str(requirements),
            ],
            cwd=root,
            env=env,
            timeout=180,
        )
        run(
            ["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)],
            cwd=root,
            env=env,
            timeout=60,
        )
        run([str(python), "-c", SMOKE], cwd=root, env=env)
        for arguments in (["--help"], ["handoff", "--help"], ["handoff", "validate-study"]):
            run([str(command), *arguments], cwd=root, env=env)
        # Resolve the new command modules in the clean installed environment.
        for mode, answer, expected in (("practice", "", 2), ("record", "n\n", 0)):
            destination = root / f"unstarted-{mode}"
            result = subprocess.run(
                [
                    str(command),
                    "handoff",
                    mode,
                    "--out",
                    str(destination),
                    *(
                        ["--case", "clamp_correct", "--condition", "ordinary"]
                        if mode == "record"
                        else []
                    ),
                ],
                input=answer,
                text=True,
                cwd=root,
                env=env,
                capture_output=True,
                timeout=15,
            )
            assert result.returncode == expected, (mode, result.stdout, result.stderr)
            assert not destination.exists()
        work = root / "work"
        run(
            [
                str(command),
                "handoff",
                "prepare",
                "--case",
                "clamp_correct",
                "--condition",
                "ordinary",
                "--participant",
                "wheel-reviewer",
                "--out",
                str(work),
            ],
            cwd=root,
            env=env,
        )
        assignment = json.loads((work / "assignment.json").read_text(encoding="utf-8"))
        assert assignment["case_id"] == "clamp_correct"
        assert (work / "workspace/solution.py").is_file()
        participant = json.loads((work / "participant.json").read_text(encoding="utf-8"))
        assert "grader" not in participant
        run([str(python), "-c", SERVER_SMOKE, str(work)], cwd=root, env=env)
        run(
            [str(python), "-c", PRACTICE_BROWSER_SMOKE, str(root / "browser practice work")],
            cwd=root,
            env=env,
        )
        reports = root / "handoff-results"
        run([str(command), "handoff", "demo", "--out", str(reports)], cwd=root, env=env)
        report = json.loads((reports / "report.json").read_text(encoding="utf-8"))
        assert report["evidence_kind"] == "fixture"
        assert report["schema_version"] == "scopebench.handoff.report.v5"
        manifest = json.loads((reports / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema_version"] == "scopebench.handoff.report_manifest.v5"
        assert manifest["captured_at"]
        assert json.loads((reports / "inputs/assessment_attempts.json").read_text()) == []
        assert report["assigned_attempts"] == 3
        assert report["winner"] is None
        assert len(report["conditions"]) == 1
        condition = report["conditions"][0]
        assert condition["verified_completions"] == 1
        assert condition["unresolved"] == 1 and condition["missing_sessions"] == 1
        assert condition["total_active_human_minutes"] is None
        run([str(command), "handoff", "replay", str(reports)], cwd=root, env=env)

        # Exercise the first-run command from the installed wheel, including its
        # packaged presentation resource and repeat-safe output allocation.
        previews = root / "first run previews"
        quickstart = [
            str(command),
            "handoff",
            "quickstart",
            "--no-open",
            "--out",
            str(previews),
        ]
        run(quickstart, cwd=root, env=env)
        first_runs = list(previews.glob("*/index.html"))
        assert len(first_runs) == 1, first_runs
        first = first_runs[0].parent
        preview = (first / "index.html").read_text(encoding="utf-8")
        assert "<html" in preview.lower() and "fixture" in preview.lower()
        evidence = first / "evidence"
        run([str(command), "handoff", "replay", str(evidence)], cwd=root, env=env)
        summary = first / "readable-summary.html"
        run(
            [str(command), "handoff", "summary", str(evidence), "--out", str(summary), "--no-open"],
            cwd=root,
            env=env,
        )
        assert "Authored fixture example" in summary.read_text(encoding="utf-8")
        run([str(command), "handoff", "replay", str(evidence)], cwd=root, env=env)
        first_bytes = {
            path.relative_to(first): path.read_bytes()
            for path in first.rglob("*")
            if path.is_file()
        }
        run(quickstart, cwd=root, env=env)
        assert len(list(previews.glob("*/index.html"))) == 2
        assert first_bytes == {
            path.relative_to(first): path.read_bytes()
            for path in first.rglob("*")
            if path.is_file()
        }
    print(
        "Wheel inventory, clean runtime installation, real local HTTP, trusted checks, "
        "browser practice, replay and repeat-safe quickstart passed."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    if wheel.suffix != ".whl":
        parser.error("wheel must be a .whl file")
    check_wheel(wheel)


if __name__ == "__main__":
    main()
