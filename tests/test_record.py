"""A person's opt-in and saved evidence through the terminal entry point."""

import http.client
import json
import re
import signal
import stat
import subprocess
import sys
import time

import pytest

from scopebench.cli import main
from scopebench.handoffs.cli import replay_report
from scopebench.handoffs.workflow import load_run


@pytest.mark.parametrize("answers", [("",), ("yes", ""), ("no",)])
def test_cancel_recording_before_creating_output(tmp_path, monkeypatch, answers):
    responses = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    parent = tmp_path / "real recordings"
    assert main(["handoff", "record", "--out", str(parent)]) == 0
    assert not parent.exists()


def test_record_serves_actual_workspace_and_captures_report_on_stop(tmp_path):
    parent = tmp_path / "real recordings"
    logfile = tmp_path / "terminal.log"
    with logfile.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "scopebench.cli",
                "handoff",
                "record",
                "--no-open",
                "--out",
                str(parent),
            ],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            process.stdin.write("yes\nsynthetic-tester\n")
            process.stdin.close()
            deadline = time.monotonic() + 8
            port = None
            while time.monotonic() < deadline and process.poll() is None:
                match = re.search(
                    r"Open your review at http://127\.0\.0\.1:(\d+)/", logfile.read_text()
                )
                if match:
                    port = int(match.group(1))
                    break
                time.sleep(0.03)
            assert port, logfile.read_text()
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                connection.request("GET", "/")
                page = connection.getresponse().read().decode()
                token = re.search(r"const token = '([^']+)';", page).group(1)
                for action in (
                    {"action": "start", "actor_id": "synthetic-tester", "activity": "review"},
                    {"action": "pause", "actor_id": "synthetic-tester"},
                    {"action": "submit", "status": "unresolved", "reason": "software test"},
                ):
                    connection.request(
                        "POST",
                        "/api/action",
                        json.dumps(action),
                        {"Content-Type": "application/json", "x-scopebench-token": token},
                    )
                    response = connection.getresponse()
                    assert response.status == 200, response.read()
                    response.read()
            finally:
                connection.close()
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=8) == 0, logfile.read_text()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    (directory,) = parent.iterdir()
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert "Reviewer work recorded so far" in logfile.read_text()
    run = load_run(directory / "run")
    (assignment,) = run["assignments"]
    assert assignment["work_scope_declared"] is False
    assert assignment["participant_id"] == "synthetic-tester"
    assert run["plan"]["local_recording_requested_by"] == "synthetic-tester"
    report = replay_report(directory / "report")
    assert report["evidence_kind"] == "observed"
    assert report["conditions"][0]["unresolved"] == 1
    assert report["conditions"][0]["total_active_human_minutes"] is None
    assert not list((directory / "run/checks").iterdir())
    assert (directory / "NEXT_STEPS.md").is_file()
