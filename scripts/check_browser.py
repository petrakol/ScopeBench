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

from scopebench.handoffs.practice import PracticeSession
from scopebench.handoffs.practice_browser import create_app as create_practice_app
from scopebench.handoffs.quickstart import quickstart
from scopebench.handoffs.record import _recording_context, publish_report
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.study import (
    file_hash,
    load_study,
    participant_view,
    prepare_assignment,
    read_json,
)
from scopebench.handoffs.summary import write_summary
from scopebench.handoffs.web import create_app
from scopebench.handoffs.workflow import initialize_run, provenance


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


def screenshots(page, output: Path, stem: str) -> None:
    for width, height, size in [(1440, 1100, "desktop"), (390, 844, "mobile")]:
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), stem
        page.screenshot(path=str(output / f"{stem}-{size}.png"), full_page=True)


def practice_journey(browser, root: Path, output: Path, expect, errors: list[str]) -> None:
    """Use actual practice controls over TCP; no wall-clock wait models human work."""
    with (
        PracticeSession(root / "practice") as session,
        local_server(create_practice_app(session)) as url,
    ):
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.set_default_timeout(5000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        expect(page.locator("#start-review")).to_be_enabled()
        expect(page.locator("#saved-context")).to_be_hidden()

        def click(identifier):
            page.locator("#" + identifier).click()
            expect(page.locator("main")).to_have_attribute("aria-busy", "false")

        assert session.state()["task_kind"] == "display_name"
        assert "retry" not in session.state()["source"]
        click("start-review")
        expect(page.locator("#review-title")).to_be_focused()
        page.locator("#task-requirements > summary").click()
        expect(page.locator("#task-text")).to_contain_text("name must be text")
        page.get_by_text("Compare original and current draft", exact=True).click()
        expect(page.locator("#original-source")).to_contain_text("def display_name")
        click("show-unresolved")
        expect(page.locator("#unresolved-dialog")).to_be_visible()
        click("cancel-unresolved")
        assert not session.state()["attempts"]
        click("show-unresolved")
        page.locator("#blocker").fill("Synthetic unresolved policy decision.")
        page.locator("#confirm-unresolved").check()
        click("save-unresolved")
        expect(page.locator("#results-title")).to_be_focused()
        first = session.state()["attempts"][0]
        expect(page.locator("#attempts > tr").nth(0)).to_contain_text(first["reason"])
        expect(page.locator("#continue-check-draft")).to_have_text("Continue and check draft")
        expect(page.locator("#repair-change")).to_have_text("Review or edit draft")
        expect(page.locator("#result-check-details")).to_be_hidden()
        click("repair-change")
        click("lookup-policy")
        expect(page.locator("#policy-value")).to_have_text("24 characters")
        page.locator("#maximum").fill("1")
        click("apply-maximum")
        expect(page.locator("#mismatch-dialog")).to_be_visible()
        click("keep-maximum")
        expect(page.locator("#next-action")).to_be_focused()
        expect(page.locator("#source")).to_contain_text("return name.strip()[:1]")
        click("check-current")
        expect(page.locator("#checks-dialog")).to_be_visible()
        click("cancel-checks")
        click("check-current")
        click("confirm-checks")
        expect(page.locator("#results-title")).to_be_focused()
        expect(page.locator("#result-summary")).to_have_text("2 of 6 passed")
        expect(page.locator("#failure-example")).to_contain_text("For name 'Ada'")
        page.locator("#result-check-details > summary").click()
        expect(page.locator("#check-details > li")).to_have_count(6)
        page.locator("#attempts-title").click()
        failed = page.locator("#attempts > tr").nth(1)
        expect(failed).to_contain_text("Maximum 1 character")
        failed.get_by_text("Inspect captured submission", exact=True).click()
        expect(failed.locator("pre")).to_contain_text("return name.strip()[:1]")
        failed.get_by_text("Inspect check details", exact=True).click()
        expect(failed.locator("li")).to_have_count(6)
        screenshots(page, output, "practice-failed")
        click("repair-change")
        page.locator("#maximum").fill("2")
        click("save-review")
        expect(page.locator("#save-dialog")).to_be_visible()
        click("return-to-edit")
        expect(page.locator("#maximum")).to_be_focused()
        click("reset-maximum")
        click("pause-review")
        expect(page.locator("#timer-status")).to_contain_text("Timer paused")
        click("resume-review")

        # Lose a committed edit response and retry its original operation once.
        dropped = False
        committed_revision = None

        def lose_response(route):
            nonlocal dropped, committed_revision
            if route.request.post_data_json.get("action") == "set_maximum" and not dropped:
                dropped = True
                response = route.fetch()
                assert response.status == 200
                committed_revision = response.json()["revision"]
                route.abort("failed")
            else:
                route.continue_()

        page.route("**/api/action", lose_response)
        page.locator("#maximum").fill("24")
        page.locator("#apply-maximum").click()
        expect(page.locator("#retry-action")).to_be_visible()
        expect(page.locator("#error-message")).to_be_focused()
        expect(page.locator("#apply-maximum")).to_be_disabled()
        expect(page.locator("#timer-status")).to_contain_text("Continuity uncertain")
        assert page.evaluate(
            "renderClock(); document.getElementById('work-time').textContent === seconds(state.recorded_seconds)"
        )
        click("retry-action")
        page.unroute("**/api/action", lose_response)
        assert session.state()["revision"] == committed_revision
        expect(page.locator("#source")).to_contain_text("return name.strip()[:24]")

        # A failed fresh read disables writes; reconnecting requires checkpoint recovery.
        def lose_read(route):
            route.abort("failed")

        page.route("**/api/state", lose_read)
        page.reload(wait_until="networkidle")
        expect(page.locator("#error-message")).to_be_visible()
        expect(page.locator("#apply-maximum")).to_be_disabled()
        page.unroute("**/api/state", lose_read)
        click("refresh-state")
        expect(page.locator("#recover")).to_be_visible()
        expect(page.locator("#recover-title")).to_be_focused()
        click("recover-review")
        click("resume-review")
        expect(page.locator("#confirmed-time")).to_contain_text("Last confirmed recorded work")
        click("check-current")
        click("confirm-checks")
        expect(page.locator("#result-summary")).to_have_text("6 of 6 passed")
        expect(page.locator("#attempts > tr")).to_have_count(3)
        assert session.state()["attempts"][0] == first
        click("finish-review")
        expect(page.locator("#saved-title")).to_be_focused()
        expect(page.locator("#saved-history > tr")).to_have_count(3)
        expect(page.locator("#saved-history > tr").nth(0)).to_contain_text(first["reason"])
        expect(page.locator("#saved-history > tr").nth(1)).to_contain_text("2 of 6 passed")
        expect(page.locator("#saved-history > tr").nth(2)).to_contain_text("6 of 6 passed")
        screenshots(page, output, "practice-saved")
        assert session.receipt_path and session.receipt_path.is_file()
        assert not session.state()["active"]
        page.close()

    # Reopen an actual saved v2 attempt with a policy-matching draft and no checks.
    with PracticeSession(root / "practice-resumed", exercise="retry_cap") as previous:
        previous.dispatch("start")
        previous.dispatch("lookup")
        previous.dispatch("set_maximum", maximum=30)
        previous.dispatch("unresolved", reason="Synthetic earlier unresolved decision.")
        previous.dispatch("save")
        run = previous.run
        original_attempt = previous.state()["attempts"][0]
        assert previous.receipt_path
        original_receipt = previous.receipt_path.read_bytes()
        receipt_path = previous.receipt_path

    with (
        PracticeSession(root / "practice-resumed", resume=run) as session,
        local_server(create_practice_app(session, resumed=True)) as url,
    ):
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.set_default_timeout(5000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        expect(page.locator("#entry-choice")).to_be_visible()
        page.locator("#open-previous").click()
        expect(page.locator("#entry-choice")).to_be_hidden()
        expect(page.locator("#continue-check-draft")).to_be_enabled()
        expect(page.locator("#saved-context-title")).to_contain_text("resumed your saved exercise")
        expect(page.locator("#saved-context-description")).to_contain_text("30 seconds")
        expect(page.locator("#results-title")).to_have_text(
            "Your draft uses a maximum of 30 seconds."
        )
        expect(page.locator("#result-explanation")).to_contain_text(
            "original reason stays in history"
        )
        page.locator("#attempts-title").click()
        original_row = page.locator("#attempts > tr").first
        original_row.get_by_text("Reason saved with this attempt", exact=True).click()
        expect(original_row.get_by_text(original_attempt["reason"], exact=True)).to_be_visible()
        expect(page.locator("#result-check-details")).to_be_hidden()
        expect(page.locator("#confirmed-time")).to_be_hidden()
        expect(page.locator("#clock-help")).to_contain_text(
            "opening this page adds no recorded work"
        )
        screenshots(page, output, "practice-resumed-unchecked")

        click("continue-check-draft")
        expect(page.locator("#checks-dialog")).to_be_visible()
        expect(page.locator("#confirm-checks")).to_be_focused()
        assert len(session.state()["attempts"]) == 1
        assert not session.state()["check_history"]
        click("cancel-checks")
        expect(page.locator("#next-action")).to_be_focused()
        assert len(session.state()["attempts"]) == 1
        click("check-current")
        click("confirm-checks")
        expect(page.locator("#result-summary")).to_have_text("6 of 6 passed")
        expect(page.locator("#continue-check-draft")).to_be_hidden()
        expect(page.locator("#result-check-details")).to_be_visible()
        assert len(session.state()["attempts"]) == 2
        assert session.state()["attempts"][0] == original_attempt
        assert receipt_path.read_bytes() == original_receipt
        click("finish-review")
        page.close()


def saved_followup_fixture(root: Path, *, observed_protocol: bool = False) -> tuple[Path, dict]:
    """Create a trusted authored submission without asserting human observations."""
    from scopebench.handoffs.web import checkpoint_artifact

    directory = root / "saved-review"
    work = directory / "work"
    assignment = prepare_assignment(None, "clamp_correct", "ordinary", "reviewer", work)
    assignment.update(
        evidence_kind="observed" if observed_protocol else "fixture",
        work_scope_declared=True,
        participants=[{"actor_id": "reviewer", "role": "reviewer"}],
        work_requirements=[{"actor_id": "reviewer", "activity": "review"}],
    )
    (work / "assignment.json").write_text(json.dumps(assignment), encoding="utf-8")
    initialize_run([work / "assignment.json"], directory / "run")
    recorder = Recorder.create(
        work / "session.json",
        assignment,
        assignment["participants"],
        evidence_kind=assignment["evidence_kind"],
    )
    recorder.start("reviewer", "review", at=100)
    recorder.pause("reviewer", at=160)
    recorder.declare_coverage(
        "reviewer", "review", "recorded", "Synthetic fixture coverage", at=161
    )
    fingerprint = checkpoint_artifact(work / "assignment.json", assignment)
    recorder.submit("resolved", fingerprint, reason="Synthetic captured candidate", at=162)
    return directory, assignment


def planning_journey(browser, root: Path, output: Path, expect, errors: list[str]) -> None:
    from scopebench.handoffs import planning
    from scopebench.handoffs.storage import atomic_replace_json

    directory = planning.prepare(root / "planner")
    saved = read_json(directory / "draft.json")
    worksheet = saved["worksheet"]
    # Authored setup fills method fields, then actual controls confirm/export/reuse.
    for key in planning.TEXT_KEYS:
        worksheet[key] = "Synthetic browser acceptance declaration"
    worksheet.update(
        task="retry_clean",
        condition="ordinary",
        source_commit="1" * 40,
        people=[{"id": "reviewer", "role": "reviewer", "work": ["review"]}],
    )
    for key in planning.TOLERANCES:
        worksheet[key] = "0"
    saved["page"] = 4
    atomic_replace_json(directory / "draft.json", saved)
    with local_server(planning.create_app(directory)) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.set_default_timeout(5000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url, wait_until="networkidle")
            expect(page.locator("#pl-download")).to_be_disabled()
            page.locator("#pl-scope").check()
            page.locator("#pl-download").click()
            expect(page.locator("#exported")).to_be_visible()
            expect(page.locator("#launch-recording")).to_be_disabled()
            plans = list(directory.glob("exports/*/plan.json"))
            assert len(plans) == 1
            retained = plans[0].read_bytes()
            selection = read_json(plans[0])["selection"]
            assert selection["case_id"] == "retry_clean"
            assert selection["condition_id"] == "ordinary"
            screenshots(page, output, "planner-confirmed-export")
            page.locator("#reuse-method").click()
            expect(page.locator("#pl-task")).to_have_value("")
            expect(page.locator("#pl-condition")).to_have_value("")
            page.get_by_role("button", name="Save draft now", exact=True).click()
            expect(page.locator("#status")).to_contain_text("Saved locally")
            reused = read_json(directory / "draft.json")["worksheet"]
            assert reused["workflow"] == worksheet["workflow"]
            assert reused["people"] == worksheet["people"]
            assert reused["max_absolute_timing_error_seconds"] == "0"
            assert reused["task"] == reused["condition"] == ""
            assert plans[0].read_bytes() == retained
            screenshots(page, output, "planner-reused-method")
        finally:
            page.close()


def assessment_journey(browser, root: Path, output: Path, expect, errors: list[str]) -> None:
    from scopebench.handoffs.assessment_browser import create_app as assessment_app
    from scopebench.handoffs.workflow import run_records

    directory, _ = saved_followup_fixture(root / "assessment")
    app = assessment_app(directory, action="assess")
    try:
        with local_server(app) as url:
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.set_default_timeout(5000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            try:

                def choice(text):
                    page.locator("#choices").get_by_role("button", name=text, exact=True).click()

                page.goto(url, wait_until="networkidle")
                page.locator("#attach").click()
                page.locator("#assess").click()
                choice("Yes")
                page.locator("#short-answer").fill("synthetic-assessor")
                page.locator("#send").click()
                choice("No")  # The fixture does not establish actual independence.
                expect(page.locator("#progress")).to_have_text("Criterion 1 of 3")
                page.locator('input[name="finding"][value="unknown"]').check()
                page.locator("#answer").fill("Private unfinished acceptance reasoning")
                page.locator("#pause").click()
                expect(page.locator("#again")).to_be_visible()
                page.locator("#again").click()
                # Explicitly exercise several normal state refreshes after opening the chooser.
                for _ in range(3):
                    page.evaluate("refresh()")
                expect(page.locator("#assess")).to_be_visible()
                expect(page.locator("#verify")).to_be_hidden()
                page.locator("#assess").click()
                choice("Yes")
                page.locator("#short-answer").fill("synthetic-assessor")
                page.locator("#send").click()
                expect(page.locator("#answer")).to_have_value(
                    "Private unfinished acceptance reasoning"
                )
                expect(page.locator('input[name="finding"][value="unknown"]')).to_be_checked()
                expect(page.locator("#back")).to_be_visible()
                screenshots(page, output, "assessment-private-draft-resume")
                for index in range(1, 4):
                    expect(page.locator("#progress")).to_have_text(f"Criterion {index} of 3")
                    page.locator('input[name="finding"][value="yes"]').check()
                    page.locator("#answer").fill(f"Synthetic criterion {index} reasoning")
                    page.locator("#send").click()
                expect(page.locator("#review")).to_be_visible()
                expect(page.locator("#review-items")).to_contain_text(
                    "Synthetic criterion 1 reasoning"
                )
                screenshots(page, output, "assessment-review-findings")
                choice("Yes")
                page.locator("#short-answer").fill("0")
                page.locator("#send").click()
                page.locator("#answer").fill("Synthetic software acceptance judgment")
                page.locator("#send").click()
                expect(page.locator("#again")).to_be_visible()
                judgments = run_records(directory / "run")[2]
                assert len(judgments) == 1
                assert judgments[0]["independence_declared"] is False
                assert len(judgments[0]["criteria"]) == 3
                assert not (directory / "work/followup-input.json").exists()
            finally:
                page.close()
    finally:
        app.state.interaction.stop()


def reference_journey(browser, root: Path, output: Path, expect, errors: list[str]) -> None:
    import hashlib
    from scopebench.handoffs.cli import write_report
    from scopebench.handoffs.reference import ReferenceWorkspace, create_app as reference_app

    # The observer validates the observed-protocol branch with authored inputs.
    # These temporary records are software checks, never participant evidence.
    directory, assignment = saved_followup_fixture(root / "observer", observed_protocol=True)
    report = directory / "report"
    write_report([assignment], [read_json(directory / "work/session.json")], [], report)
    workspace = ReferenceWorkspace(report, root / "observer-references")
    csv_path = root / "independent-source.csv"
    csv_path.write_text(
        "assignment_id,actor_id,activity,reference_seconds,recording_burden_seconds,omitted_work_reason\n"
        f"{assignment['assignment_id']},reviewer,review,60,0,Synthetic independent source fixture\n",
        encoding="utf-8",
    )
    with local_server(reference_app(workspace)) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.set_default_timeout(5000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url, wait_until="networkidle")
            assert page.request.get(url + "/report-summary").status == 409
            page.locator("#entry > details > summary").click()
            page.locator("#csv-file").set_input_files(csv_path)
            page.locator("#import").click()
            expect(page.locator("#form")).to_be_visible()
            expect(page.locator("#time-0")).to_have_value("60")
            assert workspace.read()["reference"]["observations"][0]["reference_seconds"] is None
            page.locator("#observer").fill("synthetic-observer")
            page.locator("#method").fill("Synthetic software check of independently supplied CSV")
            page.locator("#permission").fill("Synthetic fixture permission declaration")
            page.locator("#save").click()
            expect(page.locator("#status")).to_contain_text("Private draft saved")
            page.locator("#confirm").check()
            page.locator("#lock").click()
            expect(page.locator("#locked")).to_be_visible()
            original = (workspace.directory / "reference.json").read_bytes()
            source_hash = hashlib.sha256(original).hexdigest()
            manifest_hash = hashlib.sha256((report / "manifest.json").read_bytes()).hexdigest()
            screenshots(page, output, "observer-locked-source")
            page.locator('#locked a[href="/result"]').click()
            expect(page.get_by_role("heading", level=1)).to_be_visible()
            page.locator('a[href="/report-summary"]').click()
            expect(page.get_by_role("heading", level=1)).to_have_text("Recorded review work")
            response = page.request.get(url + "/evidence/manifest.json")
            assert response.status == 200
            assert hashlib.sha256(response.body()).hexdigest() == manifest_hash
            screenshots(page, output, "observer-bound-report")
            page.goto(url, wait_until="networkidle")
            page.locator("#correction > details > summary").click()
            page.locator("#correction-reason").fill(
                "Synthetic correction against retained original source"
            )
            page.locator("#correct").click()
            expect(page.locator("#form")).to_be_visible()
            corrected = page.request.get(url + "/api/state").json()
            assert corrected["report"] == str(report.resolve())
            assert corrected["reference"]["correction"]["source_reference_sha256"] == source_hash
            assert corrected["reference"]["correction"]["comparison_previously_disclosed"] is True
            page.locator("#time-0").fill("55")
            page.locator("#save").click()
            expect(page.locator("#status")).to_contain_text("Correction draft saved")
            assert (workspace.directory / "reference.json").read_bytes() == original
            screenshots(page, output, "observer-reasoned-correction")
        finally:
            page.close()


def acceptance_source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    files = [root / "pyproject.toml", root / "uv.lock", Path(__file__).resolve()]
    for directory in (root / "scopebench", root / "studies"):
        files.extend(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix in {".py", ".html", ".json", ".md"}
        )
    return {path.relative_to(root).as_posix(): file_hash(path) for path in sorted(set(files))}


def check_browser(
    output: Path, chromium: str, *, headed: bool = False, native_macos: bool = False
) -> dict:
    if native_macos and platform.system() != "Darwin":
        raise RuntimeError("Native macOS acceptance requires running this command on a Mac.")
    started = time.monotonic()
    source_hashes = acceptance_source_hashes()
    try:
        from playwright.sync_api import expect, sync_playwright
    except ImportError as error:
        raise RuntimeError(
            "Run this optional check in an environment containing Playwright."
        ) from error

    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="scopebench-browser-fixture-") as temporary:
        recording = Path(temporary) / "recording"
        work = recording / "work"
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
        initialize_run([work / "assignment.json"], recording / "run")
        app = create_app(work / "assignment.json", recording_context=_recording_context(recording))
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
                expect(page.locator("#incomplete")).to_be_hidden()

                def click(identifier):
                    page.locator("#" + identifier).click()
                    expect(page.locator("#main")).to_have_attribute("aria-busy", "false")

                def choose(actor, activity):
                    page.locator("#actor").select_option(actor)
                    page.locator("#activity").select_option(activity)

                choose("preparer", "preparation")
                click("start")
                expect(page.locator("#task-panels")).to_be_hidden()
                expect(page.locator("#reveal")).to_be_disabled()
                click("pause")
                choose("reviewer", "review")
                click("start")
                expect(page.locator("#task-panels")).to_be_hidden()
                click("reveal")
                expect(page.locator("#task-panels")).to_be_visible()
                expect(page.locator("#task-heading")).to_be_focused()
                packet = participant_view(load_study(), "clamp_correct", "ordinary")
                expect(page.locator("#criteria > li")).to_have_text(packet["acceptance_criteria"])
                expect(page.locator("#evidence > li")).to_have_text(packet["available_evidence"])
                expect(page.locator("#workspace-file")).to_have_value(
                    str(work / "workspace/solution.py")
                )
                expect(page.locator("#workspace-file")).to_have_attribute("readonly", "")
                screenshots(page, output, "review-working")
                # Save through the actual editor while review is timed. A DOM
                # exception after a successful save must fail native acceptance.
                page.locator("#draft-editor > summary").click()
                edited = (
                    page.locator("#source-draft").input_value()
                    + "\n# Saved through the browser acceptance fixture.\n"
                )
                page.locator("#source-draft").fill(edited)
                click("save-draft")
                expect(page.locator("#capture-preview")).to_be_visible()
                expect(page.locator("#preview-source")).to_have_text(edited)
                expect(page.locator("#task-panels")).to_be_visible()
                expect(page.locator("#pause")).to_be_enabled()
                assert (work / "workspace/solution.py").read_text(encoding="utf-8") == edited
                assert not errors, errors
                screenshots(page, output, "review-browser-editor")
                click("pause")
                expect(page.locator("#capture-preview")).to_be_visible()
                expect(page.locator("#preview-source")).to_have_text(edited)
                click("start")
                click("reveal")
                expect(page.locator("#start")).to_be_disabled()
                page.locator("#question-details > summary").click()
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
                expect(page.locator("#message")).to_be_focused()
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
                expect(page.locator("#task-panels")).to_be_hidden()
                click("start")
                page.locator("#question-id").select_option(
                    next(
                        event["event_id"]
                        for event in app.state.recorder.snapshot()["events"]
                        if event["event_type"] == "question"
                    )
                )
                page.locator("#answer").fill("Automated fixture response.")
                click("answer-button")
                expect(page.locator("#interactions")).to_contain_text("Automated fixture response.")
                click("pause")
                choose("reviewer", "verification")
                click("switch")
                click("pause")
                click("preview")
                page.locator("#outcome").select_option("resolved")
                page.locator("#finish-reason").fill("First synthetic candidate.")
                click("submit")
                expect(page.locator("#receipt-heading")).to_be_focused()
                expect(page.locator("#receipt-summary")).to_contain_text(
                    "Not established by submission"
                )
                expect(page.locator("#next-steps")).to_contain_text(
                    _recording_context(recording)["next_commands"]["finish"]
                )
                page.locator("#receipt-artifact-panel > summary").click()
                first = app.state.recorder.snapshot()["submissions"][-1]
                expect(page.locator("#receipt-artifact")).to_have_text(edited)
                original = (work / "workspace/solution.py").read_text(encoding="utf-8")
                (work / "workspace/solution.py").write_text(
                    original + "\n# newer workspace\n", encoding="utf-8"
                )
                click("refresh")
                expect(page.locator("#artifact-heading")).to_have_text("Captured submitted source")
                assert "newer workspace" not in page.locator("#receipt-artifact").inner_text()

                page.locator("#reopen-reason").fill(
                    "Synthetic ordinary verification after capture."
                )
                click("reopen")
                choose("reviewer", "verification")
                click("start")
                click("pause")
                page.locator("#coverage-details > summary").click()
                for requirement in assignment["work_requirements"]:
                    choose(requirement["actor_id"], requirement["activity"])
                    page.locator("#coverage-status").select_option("recorded")
                    page.locator("#coverage-reason").fill("Synthetic browser fixture coverage.")
                    click("coverage")
                choose("reviewer", "verification")
                click("preview")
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
                saved_report = publish_report(recording)
                recorded_summary = browser.new_page()
                recorded_summary.goto(
                    saved_report.with_name(saved_report.name + "-summary.html").as_uri()
                )
                expect(recorded_summary.get_by_role("heading", level=1)).to_be_visible()
                screenshots(recorded_summary, output, "recording-summary")
                recorded_summary.close()
                # Another page cannot replace the owner merely by reading state.
                choose("reviewer", "review")
                page.locator("#reopen-reason").fill("Synthetic interruption check.")
                click("reopen")
                click("start")
                second = browser.new_page()
                second.goto(url, wait_until="networkidle")
                expect(second.locator("#ownership")).to_be_visible()
                expect(second.locator("#recovery")).to_be_hidden()
                assert not app.state.recovery_required
                second.locator("#takeover").click()
                expect(second.locator("#recovery")).to_be_visible()
                expect(second.locator("#recovery-heading")).to_be_focused()
                click("refresh")
                expect(page.locator("#ownership")).to_be_visible()
                expect(page.locator("#start")).to_be_disabled()
                second.locator("#recover").click()
                expect(second.locator("#recording-heading")).to_be_focused()
                expect(second.locator("#incomplete")).to_be_visible()
                screenshots(second, output, "review-recovered")
                second.close()
                practice_journey(browser, Path(temporary), output, expect, errors)
                planning_journey(browser, Path(temporary), output, expect, errors)
                assessment_journey(browser, Path(temporary), output, expect, errors)
                reference_journey(browser, Path(temporary), output, expect, errors)

                landing = browser.new_page(viewport={"width": 1440, "height": 1000})
                landing.set_content(
                    (Path(__file__).resolve().parents[1] / "index.html").read_text(encoding="utf-8")
                )
                expect(
                    landing.get_by_role(
                        "heading", name="Did AI save your team work, or just move it?", exact=True
                    )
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
                    demo_page.get_by_role(
                        "heading", name="Did AI save your team work, or just move it?"
                    )
                ).to_be_visible()
                expect(demo_page.locator("#count-team")).to_be_disabled()
                demo_page.get_by_role("radio", name="Evidence links").check()
                demo_page.get_by_role("button", name="Count everyone’s work").click()
                expect(
                    demo_page.get_by_role(
                        "heading", name="One minute saved in review. Three added to the team."
                    )
                ).to_be_visible()
                expect(demo_page.get_by_role("heading", level=1)).to_be_focused()
                demo_page.reload()
                expect(demo_page.locator("table")).to_contain_text("13 min")
                demo_page.get_by_role("button", name="Can we trust this result?").click()
                demo_page.get_by_role("button", name="Show public solutions").click()
                expect(
                    demo_page.get_by_role(
                        "heading", name="Could a perfect score still hide a defect?"
                    )
                ).to_be_visible()
                expect(demo_page.locator("#app")).to_contain_text("additional policy")
                demo_page.get_by_role("button", name="See my example decision").click()
                expect(demo_page.locator("#app")).to_contain_text(
                    "You initially chose the evidence links"
                )
                with demo_page.expect_download() as downloaded:
                    demo_page.get_by_role("button", name="Save this explanation").click()
                decision = json.loads(downloaded.value.path().read_text())
                assert decision["evidence_kind"] == "illustrative"
                assert decision["adoption_recommendation"] is None
                demo_page.get_by_role("button", name="Open practice instructions").click()
                expect(demo_page.get_by_role("dialog")).to_contain_text("./start practice")
                demo_page.get_by_role("button", name="Close", exact=True).click()
                demo_page.get_by_role("button", name="Start the example again").click()
                expect(demo_page.locator("#count-team")).to_be_disabled()
                demo_page.get_by_role("radio", name="I need more information").check()
                demo_page.reload()
                expect(
                    demo_page.get_by_role("radio", name="I need more information")
                ).to_be_checked()
                demo_page.get_by_text("Explore the evidence", exact=True).click()
                demo_page.get_by_role("button", name="Code checks", exact=True).click()
                demo_page.get_by_role("button", name="Compare handoff formats").click()
                expect(
                    demo_page.get_by_role("dialog").get_by_role(
                        "link", name="Open exact original file"
                    )
                ).to_have_attribute("href", "example/candidate-0.py")
                demo_page.get_by_role("button", name="Close", exact=True).click()
                demo_page.goto((demo_run / "index.html").as_uri())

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
                final_source_hashes = acceptance_source_hashes()
                if final_source_hashes != source_hashes:
                    changed = sorted(
                        path
                        for path in source_hashes.keys() | final_source_hashes.keys()
                        if source_hashes.get(path) != final_source_hashes.get(path)
                    )
                    raise RuntimeError(
                        "Application source changed during browser acceptance: "
                        + ", ".join(changed)
                        + ". Retain this run and rerun the final reviewed source."
                    )
                receipt = {
                    "schema_version": "scopebench.browser_acceptance.v1",
                    "kind": "automated_browser_fixture",
                    "human_evidence": False,
                    "provenance": provenance(),
                    "source_hashes": source_hashes,
                    "runner_sha256": file_hash(Path(__file__)),
                    "browser": browser.version,
                    "headless": not headed,
                    "chromium_executable": str(Path(chromium).resolve()),
                    "chromium_executable_sha256": file_hash(Path(chromium).resolve()),
                    "screenshots": [
                        {"file": path.name, "sha256": file_hash(path), "bytes": path.stat().st_size}
                        for path in sorted(output.glob("*.png"))
                    ],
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
                        "explicit_reviewer_reveal",
                        "prepared_workspace_path",
                        "submission_receipt_and_bound_commands",
                        "same_run_report_publication",
                        "read_only_second_page_and_explicit_takeover",
                        "multi_tab_recovery",
                        "recovered_operational_time_remains_visible",
                        "task_packet_criteria_and_evidence_lists",
                        "practice_authorized_task_and_original_source",
                        "practice_unresolved_failed_repaired_history",
                        "practice_all_check_details_and_captured_sources",
                        "practice_unsaved_edit_and_dialog_focus",
                        "practice_committed_response_retry",
                        "practice_disconnected_read_and_recovery",
                        "practice_confirmed_time_during_uncertainty",
                        "practice_saved_receipt_rendering",
                        "responsive_rendering",
                        "landing_rendering",
                        "generated_demo_rendering",
                        "summary_pending_acceptance_rendering",
                        "demo_keyboard_focus",
                        "browser_editor_active_preview_and_paused_capture",
                        "planner_confirmed_export_and_method_reuse",
                        "combined_assessor_finding_reason_and_private_draft_resume",
                        "observer_csv_preview_lock_bound_report_and_reasoned_correction",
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
