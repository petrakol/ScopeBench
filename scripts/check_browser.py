"""Exercise the local recording page in native Chromium using synthetic fixtures.

Optional developer acceptance: requires Playwright in the invoking environment
and a Chromium executable. It is not a runtime dependency or a human study.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import uvicorn

from scopebench.handoffs.quickstart import quickstart
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.study import prepare_assignment, read_json
from scopebench.handoffs.summary import write_summary
from scopebench.handoffs.web import create_app


@contextmanager
def local_server(app):
    ready = threading.Event()
    errors = []

    class ReadyServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server = ReadyServer(
            uvicorn.Config(app, log_level="error", access_log=False, timeout_graceful_shutdown=1)
        )

        def serve():
            try:
                server.run(sockets=[listener])
            except BaseException as error:
                errors.append(str(error))
            finally:
                ready.set()

        thread = threading.Thread(target=serve, name="scopebench-browser-check", daemon=True)
        thread.start()
        try:
            if not ready.wait(5) or not server.started or errors:
                raise RuntimeError(f"browser-check server did not start: {errors}")
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(5)
            if thread.is_alive():
                server.force_exit = True
                thread.join(2)
            if thread.is_alive() or errors:
                raise RuntimeError(f"browser-check server did not stop cleanly: {errors}")


def check_browser(
    output: Path, chromium: str, *, headed: bool = False, native_macos: bool = False
) -> dict:
    if native_macos and platform.system() != "Darwin":
        raise RuntimeError("Native macOS acceptance requires running this command on a Mac.")
    started = time.monotonic()
    try:
        from playwright.sync_api import expect, sync_playwright
    except ImportError as error:
        raise RuntimeError(
            "Run this optional check in an environment containing Playwright."
        ) from error

    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="scopebench-browser-fixture-") as temporary:
        work = Path(temporary) / "work"
        assignment = prepare_assignment(None, "clamp_correct", "ordinary", "reviewer", work)
        assignment.update(
            evidence_kind="fixture",
            participants=[
                {"actor_id": "reviewer", "role": "reviewer"},
                {"actor_id": "preparer", "role": "preparer"},
                {"actor_id": "owner", "role": "respondent"},
                {"actor_id": "assessor", "role": "assessor"},
            ],
            work_scope_declared=True,
            work_requirements=[
                {"actor_id": "reviewer", "activity": "review"},
                {"actor_id": "reviewer", "activity": "verification"},
                {"actor_id": "preparer", "activity": "preparation"},
                {"actor_id": "owner", "activity": "response"},
            ],
        )
        # This is precollection synthetic test setup, never an observed recording.
        (work / "assignment.json").write_text(json.dumps(assignment), encoding="utf-8")
        app = create_app(work / "assignment.json")
        with local_server(app) as url, sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(
                    executable_path=chromium, headless=not headed, args=["--no-sandbox"]
                )
            except Exception as error:
                raise RuntimeError(
                    f"Native Chromium could not start at {chromium}. "
                    "Check the browser binary and its system dependencies; no browser acceptance ran."
                ) from error
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1100})
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(url, wait_until="networkidle")
                expect(page.locator("#start")).to_be_enabled()
                expect(page.locator("#task-panels")).to_be_hidden()

                def click(identifier):
                    page.locator("#" + identifier).click()
                    expect(page.locator("#main")).to_have_attribute("aria-busy", "false")

                def choose(actor, activity):
                    page.locator("#actor").select_option(actor)
                    page.locator("#activity").select_option(activity)

                choose("preparer", "preparation")
                click("start")
                expect(page.locator("#task-panels")).to_be_visible()
                click("pause")
                choose("reviewer", "review")
                click("start")
                expect(page.locator("#start")).to_be_disabled()
                page.locator("#question").fill(
                    "Automated fixture question; not a human observation."
                )

                # Commit a question, lose its response, then reconcile the same intent.
                dropped = False

                def lose_response(route):
                    nonlocal dropped
                    body = route.request.post_data_json
                    if body.get("action") == "question" and not dropped:
                        dropped = True
                        response = route.fetch()
                        assert response.status == 200
                        route.abort("failed")
                    else:
                        route.continue_()

                page.route("**/api/action", lose_response)
                page.locator("#ask").click()
                expect(page.locator("#retry")).to_be_visible()
                click("retry")
                expect(page.locator("#question")).to_have_value("")
                assert (
                    sum(
                        e["event_type"] == "question"
                        for e in app.state.recorder.snapshot()["events"]
                    )
                    == 1
                )
                page.unroute("**/api/action", lose_response)

                choose("owner", "response")
                click("start")
                page.locator("#answer").fill("Automated fixture response.")
                click("answer-button")
                expect(page.locator("#interactions")).to_contain_text("Automated fixture response.")
                click("pause")
                choose("reviewer", "verification")
                click("switch")
                click("pause")
                page.locator("#outcome").select_option("resolved")
                page.locator("#finish-reason").fill("First synthetic candidate.")
                click("submit")
                first = app.state.recorder.snapshot()["submissions"][-1]
                original = (work / "workspace/solution.py").read_text(encoding="utf-8")
                (work / "workspace/solution.py").write_text(
                    original + "\n# newer workspace\n", encoding="utf-8"
                )
                click("refresh")
                expect(page.locator("#artifact-heading")).to_have_text("Captured submitted source")
                assert "newer workspace" not in page.locator("#artifact").inner_text()

                page.locator("#reopen-reason").fill(
                    "Synthetic ordinary verification after capture."
                )
                click("reopen")
                choose("reviewer", "verification")
                click("start")
                click("pause")
                for requirement in assignment["work_requirements"]:
                    choose(requirement["actor_id"], requirement["activity"])
                    page.locator("#coverage-status").select_option("recorded")
                    page.locator("#coverage-reason").fill("Synthetic browser fixture coverage.")
                    click("coverage")
                page.locator("#outcome").select_option("resolved")
                page.locator("#finish-reason").fill("Final synthetic candidate.")
                click("submit")
                choose("assessor", "measurement")
                click("start")
                click("pause")
                final = app.state.recorder.snapshot()
                assert final["evidence_kind"] == "fixture"
                assert len(final["submissions"]) == 2
                assert final["submissions"][0] == first
                assert final["timing_complete"], final
                assert any(i["activity"] == "measurement" for i in final["intervals"])
                assert not errors, errors

                for width, height, name in [
                    (1440, 1100, "review-desktop"),
                    (390, 844, "review-mobile"),
                ]:
                    page.set_viewport_size({"width": width, "height": height})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
                    page.screenshot(path=str(output / (name + ".png")), full_page=True)
                # A second attachment is a real browser recovery case, not an ASGI simulation.
                choose("reviewer", "review")
                page.locator("#reopen-reason").fill("Synthetic interruption check.")
                click("reopen")
                click("start")
                second = browser.new_page()
                second.goto(url, wait_until="networkidle")
                expect(second.locator("#recovery")).to_be_visible()
                click("refresh")
                expect(page.locator("#recovery")).to_be_visible()
                click("recover")
                expect(page.locator("#incomplete")).to_be_visible()
                second.close()

                landing = browser.new_page(viewport={"width": 1440, "height": 1000})
                landing.set_content(
                    (Path(__file__).resolve().parents[1] / "index.html").read_text(encoding="utf-8")
                )
                expect(
                    landing.get_by_role("heading", name="ScopeBench", exact=True)
                ).to_be_visible()
                for width, height, name in [
                    (1440, 1000, "landing-desktop"),
                    (390, 844, "landing-mobile"),
                ]:
                    landing.set_viewport_size({"width": width, "height": height})
                    assert landing.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                        name
                    )
                    landing.screenshot(path=str(output / (name + ".png")), full_page=True)
                # Exercise the actual generated demo and the new summary owner.
                demo_run = quickstart(Path(temporary) / "demos", open_browser=False)
                demo_page = browser.new_page()
                demo_page.goto((demo_run / "index.html").as_uri())
                expect(
                    demo_page.get_by_role("heading", name="The work behind one completed review")
                ).to_be_visible()
                demo_page.get_by_text("Inspect the handoff and code", exact=True).click()
                expect(demo_page.locator("header pre")).to_contain_text("def clamp")
                demo_page.get_by_text("Inspect the handoff and code", exact=True).press("Tab")
                assert demo_page.evaluate("document.activeElement?.tagName !== 'BODY'")

                # This private synthetic recording checks an observed-format summary
                # with pending human acceptance. It is never a participant observation.
                from scopebench.handoffs.cli import write_report
                from scopebench.handoffs.web import checkpoint_artifact

                summary_work = Path(temporary) / "summary-work"
                summary_assignment = prepare_assignment(
                    None, "clamp_correct", "ordinary", "synthetic-reviewer", summary_work
                )
                summary_recorder = Recorder.create(
                    summary_work / "session.json",
                    summary_assignment,
                    summary_assignment["participants"],
                )
                summary_recorder.start("synthetic-reviewer", "review", at=100)
                summary_recorder.pause("synthetic-reviewer", at=160)
                fingerprint = checkpoint_artifact(
                    summary_work / "assignment.json", summary_assignment
                )
                summary_recorder.submit("resolved", artifact_hash=fingerprint, at=161)
                report_dir = Path(temporary) / "summary-report"
                write_report(
                    [summary_assignment], [read_json(summary_work / "session.json")], [], report_dir
                )
                summary_page = browser.new_page()
                summary_page.goto(write_summary(report_dir).as_uri())
                expect(summary_page.get_by_role("heading", level=1)).to_be_visible()
                expect(summary_page.locator("body")).to_contain_text("fixed checks")
                for checked_page, stem in [(demo_page, "demo"), (summary_page, "summary")]:
                    for width, height, size in [(1440, 1100, "desktop"), (390, 844, "mobile")]:
                        checked_page.set_viewport_size({"width": width, "height": height})
                        assert checked_page.evaluate(
                            "document.documentElement.scrollWidth <= innerWidth"
                        ), stem
                        checked_page.screenshot(
                            path=str(output / f"{stem}-{size}.png"), full_page=True
                        )
                assert not errors, errors
                receipt = {
                    "kind": "automated_browser_fixture",
                    "human_evidence": False,
                    "browser": browser.version,
                    "chromium_executable": str(Path(chromium).resolve()),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "python": sys.version.split()[0],
                    "native_macos": platform.system() == "Darwin",
                    "playwright": version("playwright"),
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                    "widths": [1440, 390],
                    "checks": [
                        "loading",
                        "roles",
                        "stage_switch",
                        "question_retry",
                        "linked_answer",
                        "immutable_capture",
                        "reopen",
                        "coverage",
                        "study_overhead",
                        "multi_tab_recovery",
                        "responsive_rendering",
                        "landing_rendering",
                        "generated_demo_rendering",
                        "summary_pending_acceptance_rendering",
                        "demo_keyboard_focus",
                    ],
                    "visual_review": "Screenshots require human/agent inspection; geometry alone is not visual acceptance.",
                }
                (output / "browser-check.json").write_text(
                    json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
                )
                return receipt
            finally:
                browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    default_chromium = shutil.which("chromium") or (
        str(mac_chrome) if mac_chrome.is_file() else None
    )
    parser.add_argument("--chromium", default=default_chromium)
    parser.add_argument(
        "--native-macos",
        action="store_true",
        help="Require actual macOS before starting acceptance.",
    )
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()
    if not args.chromium:
        parser.error("Provide --chromium with a native Chromium executable.")
    try:
        print(
            json.dumps(
                check_browser(
                    args.out, args.chromium, headed=args.headed, native_macos=args.native_macos
                ),
                indent=2,
            )
        )
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"browser-check: {error}\n")


if __name__ == "__main__":
    main()
