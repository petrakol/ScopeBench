"""The launcher crosses actual child-process and local HTTP boundaries."""

import json

import pytest
from pathlib import Path
from urllib.request import urlopen

from fastapi.testclient import TestClient

from scopebench.handoffs.workspace import LocalWorkspaces, create_app, inventory


def test_workspace_launches_one_real_child_and_reopens_saved_practice(tmp_path):
    launch = LocalWorkspaces(tmp_path)
    try:
        first = launch.start("practice")
        assert launch.start("practice")["url"] == first["url"]
        with urlopen(first["url"] + "api/state", timeout=3) as response:
            state = json.load(response)
        assert state["phase"] == "intro"
        saved = inventory(tmp_path)
        assert len(saved) == 1 and saved[0]["action"] == "practice"
        path = Path(saved[0]["directory"])
        assert launch.start("practice", directory=path)["url"] == first["url"]
        assert len(launch.children) == 1
        before = (path / "practice.json").read_bytes()
    finally:
        processes = [item["process"] for item in launch.children.values()]
        launch.close()
    assert all(p.poll() is not None for p in processes)
    reopened = LocalWorkspaces(tmp_path)
    try:
        result = reopened.start("practice", directory=path)
        with urlopen(result["url"] + "api/state", timeout=3) as response:
            assert json.load(response)["phase"] == "intro"
        assert (path / "practice.json").read_bytes() == before
    finally:
        reopened.close()


def test_workspace_transport_refuses_foreign_origin_and_arbitrary_local_paths(tmp_path):
    demo = tmp_path / "demo"
    demo.mkdir()
    (demo / "index.html").write_text(
        '<html><head><meta http-equiv="Content-Security-Policy" content="connect-src \'none\'"></head><body>Example</body></html>'
    )
    app = create_app(tmp_path / "runs", demo)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/").status_code == 200
        page = client.get("/example/index.html").text
        assert "scopebenchLaunch" in page and "Your saved workspace" in page
        assert "connect-src 'self'" in page and "connect-src 'none'" not in page
        assert "connect-src 'none'" in (demo / "index.html").read_text()
        headers = {"x-scopebench-token": app.state.token}
        payload = {"action": "record", "directory": "/tmp/some-other-review"}
        assert client.post("/api/start", json=payload).status_code == 403
        assert (
            client.post(
                "/api/start", json=payload, headers=headers | {"origin": "https://outside.example"}
            ).status_code
            == 403
        )
        assert client.post("/api/start", json=payload, headers=headers).status_code == 409
        assert (
            client.post(
                "/api/start",
                content='{"action":"practice","action":"plan","directory":null}',
                headers=headers,
            ).status_code
            == 409
        )
        assert client.get("/api/state").json() == {"saved": []}


def test_saved_live_planner_reuses_its_owner_without_rewriting_draft(tmp_path):
    launch = LocalWorkspaces(tmp_path)
    try:
        first = launch.start("plan")
        saved = [item for item in inventory(tmp_path) if item["action"] == "plan"]
        assert len(saved) == 1
        directory = Path(saved[0]["directory"])
        before = (directory / "draft.json").read_bytes()
        reopened = launch.start("plan", directory=directory)
        assert reopened["url"] == first["url"]
        assert len(launch.children) == 1
        with urlopen(reopened["url"] + "api/state", timeout=3) as response:
            assert json.load(response)["directory"] == str(directory)
        assert (directory / "draft.json").read_bytes() == before
    finally:
        processes = [item["process"] for item in launch.children.values()]
        launch.close()
    assert all(process.poll() is not None for process in processes)


@pytest.mark.parametrize("first_action,second_action", [("finish", "assess"), ("assess", "finish")])
def test_verification_and_assessment_reuse_one_followup_owner(
    tmp_path, first_action, second_action
):
    from test_assessment_flow import recorded

    directory, recorder = recorded(tmp_path)
    before = recorder.path.read_bytes()
    launcher = LocalWorkspaces(tmp_path)
    try:
        first = launcher.start(first_action, directory=directory)
        second = launcher.start(second_action, directory=directory)
        assert second["url"] == first["url"]
        assert len(launcher.children) == 1
        with urlopen(second["url"] + "api/state", timeout=3) as response:
            state = json.load(response)
        assert state["allowed_actions"] == ["verify", "assess"]
        assert state["prompt"] is None and not state["owns"]
        assert recorder.path.read_bytes() == before
    finally:
        children = [item["process"] for item in launcher.children.values()]
        launcher.close()
    assert all(process.poll() is not None for process in children)


def test_child_return_route_accepts_only_the_inherited_loopback_workspace(monkeypatch):
    from scopebench.handoffs.quickstart import workspace_link, WORKSPACE_HOME_ENV

    original = "<html><header>Review</header><main>Private work</main></html>"
    for value in [
        "https://outside.example/",
        "http://127.0.0.1:50001/private",
        "http://127.0.0.1:50001/?secret=1",
        "javascript:alert(1)",
        "http://user@127.0.0.1:50001/",
    ]:
        monkeypatch.setenv(WORKSPACE_HOME_ENV, value)
        assert workspace_link(original) == original
    monkeypatch.setenv(WORKSPACE_HOME_ENV, "http://127.0.0.1:50001/")
    result = workspace_link(original)
    assert 'href="http://127.0.0.1:50001/"' in result
    assert "Pause active work before leaving." in result and "Private work" in result
