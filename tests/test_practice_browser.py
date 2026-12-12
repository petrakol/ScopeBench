"""Personal practice over real loopback HTTP, including uncertain requests."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import uvicorn

from scopebench.handoffs import practice_browser
from scopebench.handoffs.practice import PracticeSession, _load_practice


@contextmanager
def running(session, *, resumed=False):
    app = practice_browser.create_app(session, resumed=resumed)
    ready = threading.Event()
    failures = []

    class ReadyServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = ReadyServer(
            uvicorn.Config(app, access_log=False, log_level="error", timeout_graceful_shutdown=1)
        )

        def serve():
            try:
                server.run(sockets=[listener])
            except BaseException as error:
                failures.append(error)
            finally:
                ready.set()

        def request(method, path, payload=None, headers=None):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                connection.request(
                    method,
                    path,
                    body=(
                        payload
                        if isinstance(payload, bytes)
                        else json.dumps(payload)
                        if payload is not None
                        else None
                    ),
                    headers={"Content-Type": "application/json", **(headers or {})},
                )
                response = connection.getresponse()
                body = response.read().decode("utf-8")
                return SimpleNamespace(
                    status=response.status,
                    headers=dict(response.getheaders()),
                    body=body,
                    json=lambda: json.loads(body),
                )
            finally:
                connection.close()

        def action(name, *, revision=None, operation_id=None, client_id="first-page", **values):
            current = request("GET", "/api/state")
            assert current.status == 200, current.body
            return request(
                "POST",
                "/api/action",
                {
                    "action": name,
                    "client_id": client_id,
                    "operation_id": operation_id or uuid4().hex,
                    "expected_revision": current.json()["revision"]
                    if revision is None
                    else revision,
                    **values,
                },
                {"X-ScopeBench-Token": app.state.token, "Origin": f"http://127.0.0.1:{port}"},
            )

        thread = threading.Thread(target=serve, name="practice-http-test", daemon=True)
        thread.start()
        try:
            assert ready.wait(3), "practice server did not become ready"
            assert server.started and not failures, failures
            yield SimpleNamespace(
                request=request,
                action=action,
                app=app,
                origin=f"http://127.0.0.1:{port}",
                session=session,
            )
        finally:
            server.should_exit = True
            thread.join(3)
            if thread.is_alive():
                server.force_exit = True
                thread.join(2)
            assert not thread.is_alive(), "practice server did not stop"
            assert not failures, failures


@pytest.fixture(autouse=True)
def historical_retry_exercise(monkeypatch):
    """Keep the existing retry acceptance cases exercising legacy resumes."""
    from scopebench.handoffs import practice

    monkeypatch.setattr(practice, "DEFAULT_CASE", "retry_cap", raising=False)


@pytest.fixture
def local_http(tmp_path):
    with PracticeSession(tmp_path) as session, running(session) as http:
        yield http


def test_real_transport_keeps_initial_page_idle_and_enforces_local_boundary(local_http):
    http = local_http
    before = _load_practice(http.session.run)[2]
    page = http.request("GET", "/")
    assert page.status == 200
    assert "__SESSION_TOKEN__" not in page.body
    assert http.app.state.token in page.body
    for key, value in {
        "cache-control": "no-store",
        "x-content-type-options": "nosniff",
        "referrer-policy": "no-referrer",
    }.items():
        assert page.headers[key] == value
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    for headers in (
        {"Host": "remote.example"},
        {"Origin": "https://remote.example"},
        {"Origin": "null"},
    ):
        assert http.request("GET", "/api/state", headers=headers).status == 403
    for headers in ({}, {"X-ScopeBench-Token": "an-expired-token"}):
        assert http.request("POST", "/api/action", {"action": "start"}, headers).status == 403
    state = http.request("GET", "/api/state").json()
    assert state["phase"] == "intro" and not state["active"]
    assert state["recorded_seconds"] == 0
    assert "--browser --resume" in state["resume_command"]
    assert http.action("attach").status == 200
    assert _load_practice(http.session.run)[2] == before


def test_guided_review_retains_failed_attempt_and_stays_open_after_finish(local_http):
    http = local_http
    assert http.action("attach").status == 200
    assert http.action("start").json()["active"]
    policy = http.action("lookup").json()
    assert policy["policy_maximum"] == 30
    mismatch = http.action("set_maximum", maximum=1)
    assert mismatch.status == 409 and mismatch.json()["detail"]["code"] == "policy_mismatch"
    assert http.request("GET", "/api/state").json()["revision"] == policy["revision"]
    assert http.action("set_maximum", maximum=1, confirm_mismatch=True).status == 200
    no_consent = http.action("submit", run_checks=False)
    assert no_consent.status == 400
    first = http.action("submit", run_checks=True).json()
    assert first["latest_check"]["summary"] == "2 of 6 passed"
    assert "attempt 2" in first["latest_check"]["first_failed_example"]
    assert first["attempts"][0]["choice_summary"] == "Maximum 1 second"
    assert len(first["attempts"][0]["check_details"]) == 6
    assert "return min(2 ** (attempt - 1), 1)" in first["attempts"][0]["captured_source"]
    assert http.action("repair").status == 200
    assert http.action("set_maximum", maximum=30).status == 200
    second = http.action("submit", run_checks=True).json()
    assert second["latest_check"]["summary"] == "6 of 6 passed"
    assert len(second["attempts"]) == 2
    assert second["attempts"][0] == first["attempts"][0]
    assert second["attempts"][1]["selected_maximum"] == 30
    finished = http.action("finish").json()
    assert finished["phase"] == "finished" and not finished["active"]
    assert finished["receipt_path"]
    assert finished["revision"] > second["revision"]
    assert http.request("GET", "/").status == 200
    assert http.request("GET", "/api/state").json()["phase"] == "finished"
    _, checkpoint, _ = _load_practice(http.session.run)
    assert sum(e["event_type"] == "submit" for e in checkpoint["session"]["events"]) == 2


def test_invalid_controls_stale_tabs_and_uncertain_retry_cannot_duplicate_work(local_http):
    http = local_http
    assert http.action("attach").status == 200
    original = http.request("GET", "/api/state").json()
    deep_body = b"[" * 1500 + b"]" * 1500
    assert (
        http.request(
            "POST", "/api/action", deep_body, {"X-ScopeBench-Token": http.app.state.token}
        ).status
        == 400
    )
    assert http.request("GET", "/api/state").json()["revision"] == original["revision"]
    for name, values in (
        ("a", {}),
        ("set_maximum", {"maximum": True}),
        ("unresolved", {"reason": " "}),
    ):
        assert http.action(name, **values).status == 400
        assert http.request("GET", "/api/state").json()["revision"] == original["revision"]
    operation = uuid4().hex
    started = http.action("start", revision=original["revision"], operation_id=operation)
    assert started.status == 200
    revision = started.json()["revision"]
    retried = http.action("start", revision=original["revision"], operation_id=operation)
    assert retried.status == 200 and retried.json()["operation_replayed"]
    assert retried.json()["revision"] == revision
    conflict = http.action("pause", revision=original["revision"], operation_id=operation)
    assert conflict.status == 409 and conflict.json()["detail"]["code"] == "operation_conflict"
    stale = http.action("lookup", revision=original["revision"])
    assert stale.status == 409 and stale.json()["detail"]["code"] == "stale_revision"
    assert http.request("GET", "/api/state").json()["revision"] == revision


def test_committed_submission_with_delayed_lost_http_response_replays_once(local_http, monkeypatch):
    http = local_http
    http.action("attach")
    http.action("start")
    before = http.action("set_maximum", maximum=30).json()
    committed, release = threading.Event(), threading.Event()
    dispatch = http.session.dispatch

    def delayed(name, **values):
        result = dispatch(name, **values)
        if name == "submit":
            committed.set()
            assert release.wait(2), "test did not release the delayed response"
        return result

    monkeypatch.setattr(http.session, "dispatch", delayed)
    operation = uuid4().hex
    connection = HTTPConnection("127.0.0.1", int(http.origin.rsplit(":", 1)[1]), timeout=0.05)
    try:
        connection.request(
            "POST",
            "/api/action",
            body=json.dumps(
                {
                    "action": "submit",
                    "run_checks": True,
                    "client_id": "first-page",
                    "operation_id": operation,
                    "expected_revision": before["revision"],
                }
            ),
            headers={
                "Content-Type": "application/json",
                "X-ScopeBench-Token": http.app.state.token,
                "Origin": http.origin,
            },
        )
        assert committed.wait(2), "submission did not commit"
        with pytest.raises(TimeoutError):
            connection.getresponse()
    finally:
        connection.close()
        release.set()
    retried = http.action(
        "submit", revision=before["revision"], operation_id=operation, run_checks=True
    )
    assert retried.status == 200 and retried.json()["operation_replayed"]
    assert len(retried.json()["attempts"]) == 1
    assert retried.json()["attempts"][0]["check_status"] == "passed"
    _, checkpoint, _ = _load_practice(http.session.run)
    assert sum(e["event_type"] == "submit" for e in checkpoint["session"]["events"]) == 1


def test_refresh_requires_checkpoint_recovery_and_excludes_old_page_writes(local_http):
    http = local_http
    assert http.action("attach").status == 200
    http.action("start")
    http.action("lookup")
    saved = http.action("set_maximum", maximum=30).json()
    http.action("heartbeat")
    second = http.action("attach", client_id="refreshed-page").json()
    assert second["phase"] == "recovery" and not second["active"]
    assert second["selected_maximum"] == saved["selected_maximum"]
    denied = http.action("lookup")
    assert denied.status == 409 and denied.json()["detail"]["code"] == "stale_client"
    assert http.action("resume_work", client_id="refreshed-page").status == 409
    recovered = http.action("recover", client_id="refreshed-page").json()
    assert not recovered["active"] and recovered["paused"]
    assert http.action("resume_work", client_id="refreshed-page").json()["active"]
    assert http.action("save", client_id="refreshed-page").json()["phase"] == "finished"


def test_interrupted_v2_run_reopens_without_counting_downtime_or_reusing_token(tmp_path):
    with PracticeSession(tmp_path) as first, running(first) as http:
        http.action("attach")
        http.action("start")
        http.action("lookup")
        http.action("set_maximum", maximum=1, confirm_mismatch=True)
        run, token = first.run, http.app.state.token
    with PracticeSession(tmp_path, resume=run) as second, running(second, resumed=True) as http:
        state = http.request("GET", "/api/state").json()
        assert state["phase"] == "recovery" and state["resumed"]
        assert not state["active"] and state["selected_maximum"] == 1
        assert http.request("POST", "/api/action", {}, {"X-ScopeBench-Token": token}).status == 403
        http.action("attach")
        assert http.action("recover").status == 200
        assert http.action("resume_work").status == 200
        assert http.action("set_maximum", maximum=30).status == 200
        assert http.action("submit", run_checks=True).json()["latest_check"]["summary"] == (
            "6 of 6 passed"
        )


def test_saved_unchecked_unresolved_draft_requires_explicit_checks_and_keeps_history(tmp_path):
    with PracticeSession(tmp_path) as first:
        first.dispatch("start")
        first.dispatch("lookup")
        first.dispatch("set_maximum", maximum=30)
        first.dispatch("unresolved", reason="Saved policy question")
        first.dispatch("finish")
        run = first.run
        retained = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}
        original_attempt = first.state()["attempts"][0]

    with PracticeSession(tmp_path, resume=run) as resumed, running(resumed, resumed=True) as http:
        assert http.request("GET", "/").status == 200
        assert http.action("attach").status == 200
        state = http.request("GET", "/api/state").json()
        assert state["resumed"] and state["phase"] == "submitted"
        assert state["status"] == "unresolved" and state["selected_maximum"] == 30
        assert state["latest_check"] is None and not state["active"]
        assert retained == {
            p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()
        }

        reviewing = http.action("repair").json()
        assert reviewing["phase"] == "review" and reviewing["active"]
        assert len(reviewing["attempts"]) == 1 and reviewing["latest_check"] is None
        assert http.action("submit", run_checks=False).status == 400
        assert len(http.request("GET", "/api/state").json()["attempts"]) == 1
        checked = http.action("submit", run_checks=True).json()
        assert checked["latest_check"]["summary"] == "6 of 6 passed"
        assert len(checked["attempts"]) == 2
        assert checked["attempts"][0] == original_attempt
        assert http.action("finish").json()["phase"] == "finished"
        assert all((run / relative).read_bytes() == value for relative, value in retained.items())


def test_save_failure_refuses_further_mutation_and_exposes_no_private_error(
    local_http, monkeypatch
):
    http = local_http
    http.action("attach")
    http.action("start")
    before = _load_practice(http.session.run)[2]

    def failed_save():
        raise OSError("private /Users/example/participant-secret/file")

    monkeypatch.setattr(http.session, "_save", failed_save)
    response = http.action("lookup")
    assert response.status == 409
    assert response.json()["detail"]["code"] == "reopen_required"
    assert "participant-secret" not in response.body
    assert _load_practice(http.session.run)[2] == before
    assert http.request("GET", "/api/state").status == 409


def test_heartbeat_lapse_requires_recovery_before_any_more_time_is_recorded(
    local_http, monkeypatch
):
    http = local_http
    clock = [100.0]
    monkeypatch.setattr(practice_browser, "_monotonic", lambda: clock[0])
    http.action("attach")
    http.action("start")
    clock[0] += 5
    saved = http.action("heartbeat").json()
    _, checkpoint, number = _load_practice(http.session.run)
    clock[0] += practice_browser._CONTINUITY_SECONDS + 1
    refused = http.action("heartbeat")
    assert refused.status == 409
    assert refused.json()["detail"]["code"] == "recovery_required"
    current = http.request("GET", "/api/state").json()
    assert current["phase"] == "recovery" and not current["active"]
    assert current["revision"] == saved["revision"] == number
    assert _load_practice(http.session.run)[1]["session"] == checkpoint["session"]
    recovered = http.action("recover").json()
    assert not recovered["active"] and recovered["paused"]
    assert http.action("resume_work").json()["active"]


def test_server_shutdown_preserves_active_checkpoint_instead_of_charging_closed_page_gap(
    tmp_path, monkeypatch
):
    captured = {}

    class ClosedPageServer:
        def __init__(self, config):
            self.session = config.app.state.session

        def run(self, sockets):
            self.session.dispatch("start")
            self.session.dispatch("heartbeat")
            captured["run"] = self.session.run
            captured["checkpoint"] = _load_practice(self.session.run)[1]

    monkeypatch.setattr(practice_browser.uvicorn, "Server", ClosedPageServer)
    assert practice_browser.browser_practice(tmp_path, open_browser=False) == 0
    after = _load_practice(captured["run"])[1]
    assert after == captured["checkpoint"]
    with PracticeSession(tmp_path, resume=captured["run"]) as reopened:
        assert reopened.state()["phase"] == "recovery"
        assert not reopened.state()["active"]


def test_latest_selection_resumes_recent_work_and_refuses_corrupt_newest(tmp_path):
    assert practice_browser.latest_practice(tmp_path) is None
    with PracticeSession(tmp_path) as first:
        first_run = first.run
    assert practice_browser.latest_practice(tmp_path) == first_run
    with PracticeSession(tmp_path) as second:
        second_run = second.run
        second.dispatch("start")
        second.dispatch("save")
    assert practice_browser.latest_practice(tmp_path) == second_run
    (second_run / "practice.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="--new"):
        practice_browser.latest_practice(tmp_path)
    assert _load_practice(first_run)[2] == 1


def test_separate_exercise_keeps_old_checkpoint_and_refuses_old_page(tmp_path):
    with PracticeSession(tmp_path) as saved:
        saved.dispatch("start")
        saved.dispatch("lookup")
        saved.dispatch("pause")
        old = saved.run
        before = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
        with running(saved, resumed=True) as http:
            http.action("attach")
            previous = http.request("GET", "/api/state").json()
            operation = uuid4().hex
            changed = http.action(
                "new_exercise", operation_id=operation, practice_id=previous["practice_id"]
            )
            assert changed.status == 200, changed.body
            current = changed.json()
            try:
                assert current["practice_id"] != previous["practice_id"]
                assert current["phase"] == "intro" and not current["resumed"]
                assert current["policy_maximum"] is None and not current["attempts"]
                retry = http.action(
                    "new_exercise",
                    revision=previous["revision"],
                    operation_id=operation,
                    practice_id=previous["practice_id"],
                )
                assert retry.status == 200 and retry.json()["operation_replayed"]
                assert retry.json()["practice_id"] == current["practice_id"]
                stale = http.action("start", practice_id=previous["practice_id"])
                assert stale.status == 409 and stale.json()["detail"]["code"] == "stale_exercise"
                assert http.action("start").status == 409
                assert http.action("start", practice_id=current["practice_id"]).status == 200
                assert before == {
                    p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()
                }
                assert len(list(tmp_path.glob("review-*"))) == 2
            finally:
                http.app.state.session.close()


def test_starting_separate_practice_requires_a_saved_or_paused_review(local_http):
    local_http.action("attach")
    current = local_http.action("start").json()
    result = local_http.action("new_exercise", practice_id=current["practice_id"])
    assert result.status == 409 and result.json()["detail"]["code"] == "pause_required"
    assert local_http.request("GET", "/api/state").json()["practice_id"] == current["practice_id"]


def test_unrelated_name_training_runs_repairs_and_preserves_personal_history(tmp_path, monkeypatch):
    from scopebench.handoffs import practice

    monkeypatch.setattr(practice, "DEFAULT_CASE", "display_name")
    with PracticeSession(tmp_path) as session, running(session) as http:
        initial = http.request("GET", "/api/state").json()
        assert initial["task_kind"] == "display_name"
        assert initial["limit_unit"] == "characters"
        assert "retry" not in initial["task"].lower()
        assert "retry" not in initial["source"]
        assert initial["policy_maximum"] is None
        assert _load_practice(session.run)[0]["schema_version"] == "scopebench.practice.v3"
        http.action("attach")
        http.action("start")
        assert http.action("lookup").json()["policy_maximum"] == 24
        http.action("set_maximum", maximum=1, confirm_mismatch=True)
        failed = http.action("submit", run_checks=True).json()
        assert failed["latest_check"]["summary"] == "2 of 6 passed"
        assert failed["captured_wait_example"] is None
        assert failed["captured_example"]["captured"] == "A"
        http.action("repair")
        http.action("set_maximum", maximum=24)
        passed = http.action("submit", run_checks=True).json()
        assert passed["latest_check"]["summary"] == "6 of 6 passed"
        assert len(passed["attempts"]) == 2
        assert passed["attempts"][0]["artifact_hash"] != passed["attempts"][1]["artifact_hash"]
        finished = http.action("finish").json()
        receipt = json.loads(Path(finished["receipt_path"]).read_text())
        assert receipt["team_effort_seconds"] is None
        assert receipt["human_assessment"] == "unassessed"
