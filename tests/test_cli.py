"""Public entry-point behavior and frozen wheel resources."""

import hashlib
import json
import shlex
import subprocess
import zipfile
from pathlib import Path

import pytest

from scopebench.cli import main
from scopebench.handoffs import cli, workflow
from scopebench.handoffs import quickstart as introduction
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.storage import atomic_new_bytes
from scopebench.handoffs.study import prepare_assignment
from scopebench.handoffs.workflow import initialize_run, load_run
from scripts.check_wheel import STUDY_PACKS, verify_inventory


def test_root_help(capsys):
    assert main([]) == 0
    assert "handoff" in capsys.readouterr().out


def test_handoff_help_is_forwarded(capsys):
    with pytest.raises(SystemExit) as result:
        main(["handoff", "--help"])
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "prepare" in output and "replay" in output and "quickstart" in output


def test_practice_browser_options_reach_workspace(tmp_path, monkeypatch):
    from scopebench.handoffs import practice_browser

    calls = []
    monkeypatch.setattr(
        practice_browser, "browser_practice", lambda *a, **kw: calls.append((a, kw)) or 0
    )
    assert (
        main(["handoff", "practice", "--browser", "--new", "--no-open", "--out", str(tmp_path)])
        == 0
    )
    assert calls == [((tmp_path,), {"resume": None, "open_browser": False, "start_new": True})]


@pytest.mark.parametrize("option", ["--no-open", "--new"])
def test_practice_browser_only_options_fail_before_creating_work(tmp_path, capsys, option):
    out = tmp_path / "absent"
    with pytest.raises(SystemExit) as result:
        main(["handoff", "practice", "--terminal", option, "--out", str(out)])
    assert result.value.code == 2
    assert "add --browser" in capsys.readouterr().err
    assert not out.exists()


def test_practice_new_and_resume_fail_before_creating_work(tmp_path, capsys):
    with pytest.raises(SystemExit) as result:
        main(["handoff", "practice", "--browser", "--new", "--resume", str(tmp_path / "absent")])
    assert result.value.code == 2
    assert "choose a fresh exercise" in capsys.readouterr().err


def test_installed_demo_points_to_browser_practice(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = introduction.quickstart(tmp_path / "demo", open_browser=False)
    output = capsys.readouterr().out
    command = next(
        line.removeprefix("Try a review yourself: ")
        for line in output.splitlines()
        if line.startswith("Try a review yourself: ")
    )
    assert shlex.split(command)[-2:] == ["practice", "--browser"]
    assert "guided review workspace in your browser" in (run / "index.html").read_text()


def test_quickstart_is_repeatable_and_keeps_replay_bundle_separate(tmp_path, capsys, monkeypatch):
    def forbidden_browser(*args, **kwargs):
        pytest.fail("--no-open must not launch a browser")

    monkeypatch.setattr(introduction, "open_local", forbidden_browser)
    out = tmp_path / "démonstration with spaces"
    out.mkdir()
    (out / "previous-work.txt").write_text("keep this")
    runs = []
    for _ in range(2):
        assert main(["handoff", "quickstart", "--no-open", "--out", str(out)]) == 0
        output = capsys.readouterr().out
        assert "Synthetic demonstration: no human observations or model runs." in output
        preview = Path(
            next(
                line.removeprefix("Preview: ")
                for line in output.splitlines()
                if line.startswith("Preview: ")
            )
        )
        run = preview.parent
        runs.append(run)
        assert run.parent == out
        assert set(p.name for p in run.iterdir()) == {"index.html", "evidence", "example"}
        report = cli.replay_report(run / "evidence")
        assert report["assigned_attempts"] == 3
        assert report["evidence_kind"] == "fixture"
        condition = report["conditions"][0]
        assert condition["verified_completions"] == 1
        assert condition["unresolved"] == 1 and condition["missing_sessions"] == 1
        assert condition["total_active_human_minutes"] is None
        html = preview.read_text(encoding="utf-8")
        assert "Synthetic records" in html
        assert "Total effort across all assignments: Unknown." in html
        takeaway = (
            "Counting only completed reviews gives 2m 20s. "
            "Including unfinished reviews brings recorded work to 4m 40s."
        )
        assert takeaway in html and takeaway in output
        assert "preparation took 40s and review took 4m 0s" in html
        assert "Implemented the clamp and checked a middle value" in html
        assert "return min(max(value, lower), upper)" in html
        assert "Try a review yourself:" in output
        assert 'href="evidence/report.md"' in html and "Fixture completion" in html
        replay_line = next(
            line.removeprefix("Replay this evidence: ")
            for line in output.splitlines()
            if line.startswith("Replay this evidence: ")
        )
        replay = subprocess.run(
            shlex.split(replay_line), capture_output=True, text=True, timeout=15
        )
        assert replay.returncode == 0, replay.stderr
        assert "reproduce exactly" in replay.stdout
        if len(runs) == 1:
            original = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert runs[0] != runs[1]
    assert (out / "previous-work.txt").read_text() == "keep this"
    assert original == {
        p.relative_to(runs[0]): p.read_bytes() for p in runs[0].rglob("*") if p.is_file()
    }


def test_quickstart_preserves_legacy_demo_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    legacy = Path(".scopebench-runs/demo")
    cli.demo(legacy)
    original = {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob("*") if p.is_file()}
    fresh = introduction.quickstart(legacy, open_browser=False)
    assert fresh.parent == legacy.resolve().with_name("demo-runs")
    cli.replay_report(fresh / "evidence")
    alias = tmp_path / "saved-inputs"
    alias.symlink_to(legacy.resolve() / "inputs", target_is_directory=True)
    for destination in (legacy / "inputs" / "new", alias / "new"):
        with pytest.raises(ValueError, match="output is inside a saved report"):
            introduction.quickstart(destination, open_browser=False)
    assert not (legacy / "inputs" / "new").exists()
    assert original == {
        p.relative_to(legacy): p.read_bytes() for p in legacy.rglob("*") if p.is_file()
    }
    cli.replay_report(legacy)


@pytest.mark.parametrize("result", [True, False])
def test_quickstart_opens_local_preview_or_gives_recovery(tmp_path, capsys, monkeypatch, result):
    previews = []

    def opener(preview):
        previews.append(preview)
        return result

    monkeypatch.setattr(introduction, "open_local", opener)
    run = introduction.quickstart(tmp_path)
    assert previews == [run / "index.html"]
    assert ("Browser did not open." in capsys.readouterr().out) is (result is not True)
    cli.replay_report(run / "evidence")


@pytest.mark.parametrize("system,opener", [("Darwin", "open"), ("Linux", "xdg-open")])
@pytest.mark.parametrize(
    "result", [0, 1, OSError("missing opener"), subprocess.TimeoutExpired("opener", 5)]
)
def test_preview_opener_is_bounded_and_fails_nonfatally(
    tmp_path, monkeypatch, system, opener, result
):
    calls = []

    def run(arguments, **kwargs):
        calls.append((arguments, kwargs))
        if isinstance(result, Exception):
            raise result
        return subprocess.CompletedProcess(arguments, result)

    monkeypatch.setattr(introduction.platform, "system", lambda: system)
    monkeypatch.setattr(introduction.subprocess, "run", run)
    preview = tmp_path / "démonstration with spaces.html"
    assert introduction.open_local(preview) is (result == 0)
    assert calls == [
        (
            [opener, str(preview)],
            {"stdin": subprocess.DEVNULL, "capture_output": True, "timeout": 5, "check": False},
        )
    ]


def test_preview_without_supported_opener_keeps_manual_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(introduction.platform, "system", lambda: "unsupported")
    assert introduction.open_local(tmp_path / "index.html") is False


def test_quickstart_preview_failure_does_not_publish_partial_run(tmp_path, monkeypatch):
    def fail_preview(*args, **kwargs):
        raise OSError("injected preview failure")

    monkeypatch.setattr(introduction, "render_preview", fail_preview)
    with pytest.raises(OSError, match="injected preview failure"):
        introduction.quickstart(tmp_path / "demos", open_browser=False)
    assert not list((tmp_path / "demos").glob("*/index.html"))
    assert not [p for p in (tmp_path / "demos").iterdir() if p.is_dir()]


def test_demo_preview_escapes_report_fields_and_command(tmp_path):
    report = cli.demo(tmp_path / "evidence")
    report["attempts"][1]["status"] = '<img src=x onerror="status">'
    packet = {
        "task": "Task",
        "handoff": "<b>authored</b>",
        "source": '<script>alert("case")</script>',
    }
    preview = introduction.render_preview(report, packet, 'python "<artifact>" && exit', "practice")
    assert "<script>" not in preview and "<img src=x" not in preview
    assert "&lt;script&gt;alert(&quot;case&quot;)&lt;/script&gt;" in preview
    assert "&lt;b&gt;authored&lt;/b&gt;" in preview
    assert "python &quot;&lt;artifact&gt;&quot; &amp;&amp; exit" in preview
    # The lesson must follow the actual replay when a fixture's time changes.
    report["attempts"][0]["observed_operational_seconds_lower_bound"] = 65
    report["conditions"][0]["observed_operational_seconds_lower_bound"] = 205
    assert "completed reviews gives 1m 5s" in introduction._takeaway(report)
    assert "recorded work to 3m 25s" in introduction._takeaway(report)


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit) as result:
        main(["unknown-workflow"])
    assert result.value.code == 2


def test_verification_reports_a_nonobject_session_cleanly(tmp_path, capsys):
    work = tmp_path / "work"
    prepare_assignment(None, "clamp_correct", "ordinary", "reviewer", work)
    session = work / "session.json"
    session.write_text("null")
    output = tmp_path / "checks.json"
    with pytest.raises(SystemExit) as result:
        main(
            [
                "handoff",
                "verify",
                "--assignment",
                str(work / "assignment.json"),
                "--session",
                str(session),
                "--out",
                str(output),
            ]
        )
    assert result.value.code == 2
    assert "session input must be a JSON object" in capsys.readouterr().err
    assert not output.exists()


def prepared_work(tmp_path, actor="reviewer"):
    work = tmp_path / actor
    assignment = prepare_assignment(
        None,
        "clamp_correct",
        "ordinary",
        actor,
        work,
        participants=[{"actor_id": actor, "role": "reviewer"}],
        work_scope_declared=True,
        work_requirements=[{"actor_id": actor, "activity": "review"}],
    )
    return work, assignment


def submit_work(work, assignment, source=None):
    if source is not None:
        (work / "workspace/solution.py").write_text(source, encoding="utf-8")
    raw = (work / "workspace/solution.py").read_bytes()
    artifact = hashlib.sha256(raw).hexdigest()
    atomic_new_bytes(work / "artifacts" / (artifact + ".py"), raw)
    recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
    actor = assignment["participant_id"]
    recorder.start(actor, "review", at=100)
    recorder.pause(actor, at=160)
    recorder.declare_coverage(actor, "review", "recorded", "synthetic test coverage", at=161)
    recorder.submit("resolved", artifact_hash=artifact, at=162)
    return recorder


def actual_criteria(tmp_path):
    """Engineering-test declarations, never represented as observed human data."""
    path = tmp_path / "criteria.json"
    path.write_text(
        json.dumps(
            [
                {
                    "criterion_id": f"criterion-{i}",
                    "satisfied": True,
                    "rationale": "synthetic test finding",
                }
                for i in range(1, 4)
            ]
        )
    )
    return path


def assess_arguments(work, criteria, out, assessor="assessor"):
    return [
        "handoff",
        "assess",
        "--assignment",
        str(work / "assignment.json"),
        "--session",
        str(work / "session.json"),
        "--assessor",
        assessor,
        "--independent",
        "--accepted",
        "--rationale",
        "synthetic test judgment",
        "--criteria",
        str(criteria),
        "--out",
        str(out),
    ]


def test_run_seal_keeps_missing_assignment_in_report(tmp_path):
    work, assignment = prepared_work(tmp_path)
    second, _ = prepared_work(tmp_path, "reviewer2")
    run = tmp_path / "run"
    assert (
        main(
            [
                "handoff",
                "run-init",
                "--assignment",
                str(work / "assignment.json"),
                "--assignment",
                str(second / "assignment.json"),
                "--out",
                str(run),
            ]
        )
        == 0
    )
    submit_work(work, assignment)
    out = tmp_path / "report"
    assert main(["handoff", "report", "--run", str(run), "--out", str(out)]) == 0
    report = cli.replay_report(out)
    assert report["assigned_attempts"] == 2
    assert report["conditions"][0]["missing_sessions"] == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["collection_receipt"]["roster_hash"] == load_run(run)["roster_hash"]


def test_run_seal_refuses_recorded_work_and_roster_tampering(tmp_path):
    work, assignment = prepared_work(tmp_path)
    run = tmp_path / "run"
    initialize_run([work / "assignment.json"], run)
    raw = (run / "run.json").read_text()
    (run / "run.json").write_text(raw.replace('"not_supplied"', '"supplied_local_plan"'))
    with pytest.raises(ValueError, match="sealed run changed"):
        load_run(run)
    submit_work(work, assignment)
    with pytest.raises(ValueError, match="before recorded work"):
        initialize_run([work / "assignment.json"], tmp_path / "late")
    assert not (tmp_path / "late").exists()


def test_report_publication_failure_has_no_partial_final_bundle(tmp_path, monkeypatch):
    out = tmp_path / "report"
    original = Path.write_text

    def fail_markdown(path, *args, **kwargs):
        if path.name == "report.md":
            raise OSError("injected write failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_markdown)
    with pytest.raises(OSError, match="injected"):
        cli.demo(out)
    assert not out.exists()
    assert not list(tmp_path.glob(".scopebench-report-stage-*"))
    monkeypatch.setattr(Path, "write_text", original)
    cli.demo(out)
    cli.replay_report(out)


def test_replay_rejects_malformed_manifest_cleanly(tmp_path, capsys):
    out = tmp_path / "report"
    cli.demo(out)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["files"] = list(manifest["files"])
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit) as result:
        main(["handoff", "replay", str(out)])
    assert result.value.code == 2
    assert "must map names" in capsys.readouterr().err


def test_checker_failure_is_unknown_and_exit_three(tmp_path, capsys):
    work, assignment = prepared_work(tmp_path)
    submit_work(
        work, assignment, "import math\ndef clamp(value, lower, upper):\n    return value\n"
    )
    out = tmp_path / "check.json"
    assert (
        main(
            [
                "handoff",
                "verify",
                "--assignment",
                str(work / "assignment.json"),
                "--session",
                str(work / "session.json"),
                "--allow-code-execution",
                "--out",
                str(out),
            ]
        )
        == 3
    )
    output = capsys.readouterr().out
    assert "quality_determined=False" in output and "Unknown task quality" in output
    result = json.loads(out.read_text())
    assert result["verification_status"] == "error" and result["material_errors"] == 0


def test_assessor_packet_has_no_verdict_and_hides_condition(tmp_path):
    work, assignment = prepared_work(tmp_path)
    recorder = submit_work(work, assignment)
    out = tmp_path / "packet"
    assert (
        main(
            [
                "handoff",
                "assessor-packet",
                "--assignment",
                str(work / "assignment.json"),
                "--session",
                str(work / "session.json"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    packet = json.loads((out / "packet.json").read_text())
    assert packet["submission_id"] == recorder.snapshot()["submission_id"]
    assert not ({"condition_id", "reviewer_id", "handoff", "accepted"} & set(packet))
    assert (out / "submitted_solution.py").read_bytes() == (
        work / "workspace/solution.py"
    ).read_bytes()
    template = json.loads((out / "criteria.template.json").read_text())
    assert all(c["satisfied"] is None and not c["rationale"] for c in template)
    with pytest.raises(SystemExit):
        main(assess_arguments(work, out / "criteria.template.json", tmp_path / "invalid.json"))
    assert not (tmp_path / "invalid.json").exists()


def test_assess_rejects_blank_identity_before_creating_evidence(tmp_path):
    work, assignment = prepared_work(tmp_path)
    submit_work(work, assignment)
    output = tmp_path / "human.json"
    with pytest.raises(SystemExit) as result:
        main(assess_arguments(work, actual_criteria(tmp_path), output, assessor="   "))
    assert result.value.code == 2
    assert not output.exists()


def test_assessment_correction_retains_both_bound_records(tmp_path):
    work, assignment = prepared_work(tmp_path)
    recorder = submit_work(work, assignment)
    criteria = actual_criteria(tmp_path)
    first, second = tmp_path / "human1.json", tmp_path / "human2.json"
    assert main(assess_arguments(work, criteria, first)) == 0
    original = first.read_bytes()
    first_record = json.loads(original)
    args = assess_arguments(work, criteria, second) + [
        "--supersedes",
        first_record["record_id"],
        "--supersession-reason",
        "synthetic clerical correction",
    ]
    assert main(args) == 0
    correction = json.loads(second.read_text())
    assert first.read_bytes() == original
    assert correction["submission_id"] == recorder.snapshot()["submission_id"]
    assert correction["supersedes"] == first_record["record_id"]


@pytest.mark.parametrize("operational", [False, True])
def test_planned_assessor_independence_depends_on_actual_work(tmp_path, operational):
    work = tmp_path / "work"
    assignment = prepare_assignment(
        None,
        "clamp_correct",
        "ordinary",
        "reviewer",
        work,
        participants=[
            {"actor_id": "reviewer", "role": "reviewer"},
            {"actor_id": "assessor", "role": "assessor"},
        ],
        work_scope_declared=True,
        work_requirements=[{"actor_id": "reviewer", "activity": "review"}],
    )
    raw = (work / "workspace/solution.py").read_bytes()
    artifact = hashlib.sha256(raw).hexdigest()
    atomic_new_bytes(work / "artifacts" / (artifact + ".py"), raw)
    recorder = Recorder.create(work / "session.json", assignment, assignment["participants"])
    recorder.start("reviewer", "review", at=100)
    recorder.pause("reviewer", at=160)
    recorder.start("assessor", "repair" if operational else "measurement", at=161)
    recorder.pause("assessor", at=181)
    recorder.declare_coverage("reviewer", "review", "recorded", "synthetic coverage", at=182)
    recorder.submit("resolved", artifact_hash=artifact, at=183)
    output = tmp_path / "human.json"
    args = assess_arguments(work, actual_criteria(tmp_path), output)
    if operational:
        with pytest.raises(SystemExit) as result:
            main(args)
        assert result.value.code == 2 and not output.exists()
    else:
        assert main(args) == 0
        record = json.loads(output.read_text())
        assert record["independence_declared"]
        recorder.start("assessor", "measurement", at=184)
        duplicate = tmp_path / "duplicate-duration.json"
        with pytest.raises(SystemExit):
            main(
                assess_arguments(work, actual_criteria(tmp_path), duplicate)
                + ["--assessment-seconds", "20"]
            )
        assert not duplicate.exists()


def test_export_requires_permission_and_preserves_artifacts_with_path_redaction(tmp_path):
    work, assignment = prepared_work(tmp_path)
    run = tmp_path / "run"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"private_recruitment_note": "PRIVATE_CONTACT_FOR_TEST"}))
    initialize_run([work / "assignment.json"], run, plan)
    submit_work(work, assignment)
    assert (
        main(
            [
                "handoff",
                "verify",
                "--assignment",
                str(work / "assignment.json"),
                "--session",
                str(work / "session.json"),
                "--allow-code-execution",
                "--out",
                str(run / "checks/automatic.json"),
            ]
        )
        == 0
    )
    assert main(assess_arguments(work, actual_criteria(tmp_path), run / "checks/human.json")) == 0
    report = tmp_path / "report"
    assert main(["handoff", "report", "--run", str(run), "--out", str(report)]) == 0
    out = tmp_path / "public"
    base = [
        "handoff",
        "export",
        "--report",
        str(report),
        "--work-root",
        str(tmp_path),
        "--out",
        str(out),
    ]
    with pytest.raises(SystemExit):
        main(base)
    assert not out.exists()
    permission = tmp_path / "permission.json"
    permission.write_text(
        json.dumps(
            {
                "schema_version": "scopebench.handoff.permission.v1",
                "publication_authorized": True,
                "participant_ids": ["reviewer", "assessor"],
                "include_interactions": True,
                "include_artifacts": True,
                "include_judgments": True,
                "include_study_material": True,
                "collection_closed": True,
                "authorization_reference": "synthetic software-test permission declaration",
            }
        )
    )
    original = (report / "inputs/assignments.json").read_bytes()
    with pytest.raises(SystemExit):
        main(base + ["--permission", str(permission)])
    assert not out.exists()
    assert not list(tmp_path.glob(".scopebench-public-stage-*"))
    authorized = json.loads(permission.read_text())
    authorized["include_collection_plan"] = True
    permission.write_text(json.dumps(authorized))
    assert main(base + ["--permission", str(permission)]) == 0
    assert (report / "inputs/assignments.json").read_bytes() == original
    public = json.loads((out / "report/inputs/assignments.json").read_text())
    assert all("study_dir" not in a and "artifact_path" not in a for a in public)
    cli.replay_report(out / "report")
    public_receipt = json.loads((out / "report/manifest.json").read_text())["collection_receipt"]
    assert public_receipt["plan"]["private_recruitment_note"] == "PRIVATE_CONTACT_FOR_TEST"
    inventory = json.loads((out / "inventory.json").read_text())["files"]
    assert any(p.startswith("artifacts/") for p in inventory)
    assert any(p.endswith("freeze_manifest.json") for p in inventory)
    assert all(
        hashlib.sha256((out / p).read_bytes()).hexdigest() == sha for p, sha in inventory.items()
    )


def test_source_receipt_detects_untracked_runtime_source(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, timeout=3)
    (tmp_path / "tracked.txt").write_text("source fixture")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True, timeout=3)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=ScopeBench test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
        timeout=3,
    )
    package = tmp_path / "scopebench/handoffs"
    package.mkdir(parents=True)
    (package / "untracked_helper.py").write_text("FIXTURE = True\n")
    monkeypatch.setattr(workflow, "__file__", str(package / "workflow.py"))
    receipt = workflow.provenance()
    assert receipt["source_dirty"] is True and receipt["source_status"] == "dirty"
    workflow.validate_provenance(receipt)
    receipt["source_status"] = "clean"
    with pytest.raises(ValueError, match="disagree"):
        workflow.validate_provenance(receipt)


def test_export_owner_rejects_fixture_label_on_observed_snapshot(tmp_path):
    work, assignment = prepared_work(tmp_path)
    submit_work(work, assignment)
    report = tmp_path / "report"
    cli.write_report([assignment], [json.loads((work / "session.json").read_text())], [], report)
    value = json.loads((report / "report.json").read_text())
    value["evidence_kind"] = "fixture"
    (report / "report.json").write_text(json.dumps(value))
    manifest = json.loads((report / "manifest.json").read_text())
    manifest["files"]["report.json"] = hashlib.sha256(
        (report / "report.json").read_bytes()
    ).hexdigest()
    (report / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "public"
    with pytest.raises(ValueError, match="report does not match"):
        workflow.export_evidence(report, tmp_path, None, out)
    assert not out.exists()


@pytest.fixture
def wheel_payload():
    root = Path(__file__).resolve().parents[1]
    distribution = "scopebench-0.0.0"
    study_prefix = f"{distribution}.data/data/share/scopebench/studies/software_handoff_v1/"
    payload = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in (root / "scopebench").rglob("*")
        if path.is_file() and path.suffix in {".py", ".html"}
    }
    for name in STUDY_PACKS:
        study = root / "studies" / name
        payload.update(
            {
                f"{distribution}.data/data/share/scopebench/studies/{name}/"
                + path.relative_to(study).as_posix(): path.read_bytes()
                for path in study.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
            }
        )
    payload[f"{distribution}.dist-info/WHEEL"] = b"Wheel-Version: 1.0\n"
    return payload, study_prefix


def write_wheel(tmp_path, payload):
    target = tmp_path / "scopebench-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(target, "w") as archive:
        for name, content in payload.items():
            archive.writestr(name, content)
    return target


def test_wheel_inventory_accepts_exact_frozen_source(tmp_path, wheel_payload):
    payload, _ = wheel_payload
    verify_inventory(write_wheel(tmp_path, payload))


@pytest.mark.parametrize("resource", ["candidates/clamp_correct.py", "freeze_manifest.json"])
def test_wheel_inventory_rejects_changed_resource(tmp_path, wheel_payload, resource):
    payload, prefix = wheel_payload
    payload[prefix + resource] += b"\n"
    with pytest.raises(ValueError, match="frozen study resource differs from source"):
        verify_inventory(write_wheel(tmp_path, payload))


def test_wheel_inventory_rejects_internally_consistent_stale_study(tmp_path, wheel_payload):
    payload, prefix = wheel_payload
    resource = "candidates/clamp_correct.py"
    payload[prefix + resource] = b"def clamp(value, lower, upper):\n    return value\n"
    manifest = json.loads(payload[prefix + "freeze_manifest.json"])
    manifest["files"][resource] = hashlib.sha256(payload[prefix + resource]).hexdigest()
    payload[prefix + "freeze_manifest.json"] = json.dumps(manifest).encode()
    with pytest.raises(ValueError, match="frozen study resource differs from source"):
        verify_inventory(write_wheel(tmp_path, payload))


@pytest.mark.parametrize("invalid", ["missing", "cross_assessor", "wrong_submission"])
def test_assessment_references_are_rejected_before_publication(tmp_path, invalid):
    work, assignment = prepared_work(tmp_path)
    recorder = submit_work(work, assignment)
    criteria = actual_criteria(tmp_path)
    original_path = tmp_path / "original.json"
    assert main(assess_arguments(work, criteria, original_path)) == 0
    original = original_path.read_bytes()
    reference = json.loads(original)["record_id"]
    actor = "assessor"
    if invalid == "missing":
        reference = "absent-record"
    elif invalid == "cross_assessor":
        actor = "different-assessor"
    else:
        recorder.reopen("reviewer", "Synthetic second submission", at=200)
        recorder.submit("resolved", artifact_hash=json.loads(original)["artifact_hash"], at=201)
    output = tmp_path / "invalid-correction.json"
    with pytest.raises(SystemExit) as failure:
        main(
            assess_arguments(work, criteria, output, assessor=actor)
            + [
                "--supersedes",
                reference,
                "--supersession-reason",
                "Synthetic correction reason",
            ]
        )
    assert failure.value.code == 2
    assert not output.exists()
    assert original_path.read_bytes() == original


def test_explicit_adjudication_publishes_all_original_judgments(tmp_path):
    work, assignment = prepared_work(tmp_path)
    submit_work(work, assignment)
    criteria = actual_criteria(tmp_path)
    first, second, final = (tmp_path / name for name in ("first.json", "second.json", "final.json"))
    assert main(assess_arguments(work, criteria, first)) == 0
    assert main(assess_arguments(work, criteria, second, assessor="second-assessor")) == 0
    originals = [first.read_bytes(), second.read_bytes()]
    ids = [json.loads(value)["record_id"] for value in originals]
    assert (
        main(
            assess_arguments(work, criteria, final, assessor="adjudicator")
            + [
                "--adjudicates",
                ids[0],
                "--adjudicates",
                ids[1],
            ]
        )
        == 0
    )
    assert [first.read_bytes(), second.read_bytes()] == originals
    assert json.loads(final.read_text())["adjudicates"] == ids


def test_attempt_report_snapshot_replays_exact_evidence_and_capture_time(tmp_path):
    from test_handoff_core import assignment, finished, assessment_segment

    plan = assignment()
    current = finished(tmp_path, plan).snapshot()
    receipt = assessment_segment(plan, current, seconds=7.0, unknown=True)
    output = tmp_path / "attempt-report"
    report = cli.write_report([plan], [current], [], output, assessment_attempts=[receipt])
    assert cli.replay_report(output) == report
    assert report["assessment_attempt_records"] == [receipt]
    assert report["conditions"][0]["assessment_seconds_lower_bound"] == 7
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema_version"] == "scopebench.handoff.report_manifest.v5"
    assert "assessment_attempts.py" in manifest["analysis_code"]
    assert "inputs/assessment_attempts.json" in manifest["files"]
    manifest["captured_at"] = "2026-12-11T00:00:00"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="explicit UTC"):
        cli.replay_report(output)


def test_direct_correction_loads_nested_attempt_bound_evidence_from_sealed_run(tmp_path):
    work, assignment = prepared_work(tmp_path)
    run = tmp_path / "run"
    initialize_run([work / "assignment.json"], run)
    submit_work(work, assignment)
    criteria = actual_criteria(tmp_path)
    first = run / "checks/first.json"
    assert main(assess_arguments(work, criteria, first)) == 0
    judgment = json.loads(first.read_text())
    judgment.update(
        schema_version="scopebench.handoff.assessment.v3", assessment_attempt_id="audit"
    )
    bundle = run / "assessment-attempts/completed-segment"
    bundle.mkdir(parents=True)
    nested = bundle / "judgment.json"
    nested.write_text(json.dumps(judgment))
    receipt = {
        key: judgment[key]
        for key in (
            "assignment_id",
            "session_id",
            "submission_id",
            "case_id",
            "case_hash",
            "study_hash",
            "artifact_hash",
            "assessor_id",
            "independence_declared",
            "session_evidence_kind",
            "criteria",
        )
    }
    receipt.update(
        schema_version="scopebench.handoff.assessment_attempt.v1",
        record_id="completed-segment",
        attempt_id="audit",
        segment_index=1,
        status="completed",
        assessment_seconds_lower_bound=5.0,
        time_unknown=False,
        timing_source="attempt_elapsed",
        judgment_record_id=judgment["record_id"],
        recorded_at="2026-12-11T00:00:00+00:00",
    )
    (bundle / "attempt.json").write_text(json.dumps(receipt))
    first.unlink()
    original = nested.read_bytes()
    corrected = run / "checks/correction.json"
    assert (
        main(
            assess_arguments(work, criteria, corrected)
            + [
                "--supersedes",
                judgment["record_id"],
                "--supersession-reason",
                "Synthetic own correction",
            ]
        )
        == 0
    )
    assert nested.read_bytes() == original
    report = tmp_path / "nested-report"
    assert main(["handoff", "report", "--run", str(run), "--out", str(report)]) == 0
    restored = cli.replay_report(report)
    assert restored["conditions"][0]["assessment_seconds_lower_bound"] == 5
    assert len(restored["outcome_records"]) == 2


def test_quickstart_retry_example_binds_actual_checks_and_keeps_fixture_report(tmp_path):
    """The interactive result comes from these captured files and the real verifier."""
    from scopebench.handoffs.study import file_hash, read_json

    run = introduction.quickstart(tmp_path, open_browser=False)
    example = run / "example"
    manifest = read_json(example / "manifest.json")
    checks = read_json(example / "checks.json")
    assert manifest["evidence_kind"] == "authored_demo_with_automated_checks"
    assert manifest["human_assessment"] is None
    assert manifest["accounting_manifest_sha256"] == file_hash(run / "evidence/manifest.json")
    assert [sum(row["passed"] for row in result["checks"]) for result in checks] == [19, 21, 21, 23]
    for number, result in enumerate(checks):
        candidate = example / f"candidate-{number}.py"
        assert result["artifact_hash"] == file_hash(candidate)
        assert result["case_id"] == "retry_repair"
        assert result["evidence_kind"] == "automated_checks"
        assert result["verification_status"] == "completed"
        assert result["session_evidence_kind"] == "fixture"
        assert result["error"] is None
    assert not (example / "policy-checks.json").exists()
    for name, digest in manifest["files"].items():
        assert file_hash(example / name) == digest
    report = cli.replay_report(run / "evidence")
    assert report["assigned_attempts"] == 3 and report["evidence_kind"] == "fixture"


def test_retry_example_failure_keeps_demo_publication_atomic(tmp_path, monkeypatch):
    from scopebench.handoffs import example

    def fail(*args, **kwargs):
        raise ValueError("injected verifier failure")

    monkeypatch.setattr(example, "verify_artifact", fail)
    with pytest.raises(ValueError, match="injected verifier failure"):
        introduction.quickstart(tmp_path / "demos", open_browser=False)
    assert not list((tmp_path / "demos").glob("*/index.html"))
    assert not [path for path in (tmp_path / "demos").iterdir() if path.is_dir()]


def test_inline_example_json_cannot_close_a_script():
    import json

    from scopebench.handoffs.example import inline_json

    value = {"packet": '</script><img src=x onerror="danger">&\u2028'}
    encoded = inline_json(value)
    assert "<" not in encoded and "&" not in encoded
    assert json.loads(encoded) == value


def test_public_example_uses_real_counterexample_and_saves_exact_evidence(tmp_path):
    from scopebench.handoffs.study import file_hash, read_json

    run = introduction.quickstart(tmp_path / "demo", open_browser=False)
    witness = read_json(run / "example/boundary-checks.json")
    assert witness["artifact_hash"] == file_hash(run / "example/boundary-candidate.py")
    assert all(check["passed"] for check in witness["checks"])
    assert not all(check["passed"] for check in witness["policy_checks"])
    assert not witness["accepted"]
    assert witness["session_evidence_kind"] == "fixture"
    manifest = read_json(run / "example/manifest.json")
    assert manifest["schema_version"] == "scopebench.offline_example.v2"
    assert manifest["human_assessment"] is None
    assert manifest["files"]["requirements.txt"] == file_hash(run / "example/requirements.txt")


def test_public_build_contains_only_authored_downloads_and_no_runtime_paths(tmp_path):
    from scripts.build_public_demo import build_public_demo

    output = tmp_path / "public.html"
    build_public_demo(output)
    page = output.read_text()
    assert str(tmp_path) not in page
    start = page.index("const data=") + len("const data=")
    data = json.loads(page[start : page.index(";\n", start)])
    assert data["publicArtifacts"]["example/requirements.txt"] == data["case"]["task"]
    boundary = json.loads(data["publicArtifacts"]["example/boundary-checks.json"])
    assert not boundary["accepted"]
    assert data["commands"]["practice"].endswith("./start practice")
    assert "scopebench-public-" not in page
    assert "./start demo" in data["accounting"]


def aggregate_source(tmp_path):
    """Private sentinel content for an authorized aggregate-only disclosure test."""
    work, assignment = prepared_work(tmp_path, actor="PRIVATE_REVIEWER_ID")
    source = (work / "workspace/solution.py").read_text() + "\n# PRIVATE_SOURCE_COMMENT\n"
    plan = tmp_path / "private-plan.json"
    plan.write_text(json.dumps({"private_note": "PRIVATE_CONTACT_VALUE"}))
    run = tmp_path / "run"
    initialize_run([work / "assignment.json"], run, plan)
    submit_work(work, assignment, source)
    report = tmp_path / "report"
    assert main(["handoff", "report", "--run", str(run), "--out", str(report)]) == 0
    consent = {
        "schema_version": "scopebench.handoff.permission.v2",
        "publication_authorized": True,
        "content_scope": "condition_aggregates_only",
        "condition_ids": ["ordinary"],
        "report_manifest_sha256": hashlib.sha256(
            (report / "manifest.json").read_bytes()
        ).hexdigest(),
        "collection_closed": True,
        "authorization_reference": "PRIVATE_AUTHORIZATION_REFERENCE",
    }
    return report, consent


def test_aggregate_export_excludes_private_content_and_binds_source(tmp_path):
    report, consent = aggregate_source(tmp_path)
    original = {p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()}
    permission = tmp_path / "aggregate-permission.json"
    permission.write_text(json.dumps(consent))
    out = tmp_path / "aggregate-disclosure"
    # No work-root is necessary because no artifact, task or raw record is exported.
    assert (
        main(
            [
                "handoff",
                "export",
                "--summary-only",
                "--report",
                str(report),
                "--permission",
                str(permission),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert {p.name for p in out.iterdir()} == {
        "summary.json",
        "summary.md",
        "disclosure.json",
        "inventory.json",
    }
    public = "\n".join(p.read_text() for p in out.iterdir())
    for private in [
        "PRIVATE_REVIEWER_ID",
        "PRIVATE_SOURCE_COMMENT",
        "PRIVATE_CONTACT_VALUE",
        "PRIVATE_AUTHORIZATION_REFERENCE",
        str(tmp_path),
        "def clamp",
    ]:
        assert private not in public
    summary = json.loads((out / "summary.json").read_text())
    source = json.loads((report / "report.json").read_text())["conditions"][0]
    condition = summary["conditions"][0]
    assert condition["format"] == "Ordinary summary"
    for field in [
        "assigned_attempts",
        "verified_completions",
        "quality_unknown_cases",
        "timing_complete",
        "observed_operational_seconds_lower_bound",
        "total_active_human_minutes",
    ]:
        assert condition[field] == source[field]
    disclosure = json.loads((out / "disclosure.json").read_text())
    assert disclosure["source_manifest_sha256"] == consent["report_manifest_sha256"]
    assert summary["source_manifest_sha256"] == consent["report_manifest_sha256"]
    assert disclosure["private_source_replay_possible_from_export"] is False
    assert "raw_sessions" in disclosure["omitted_content_classes"]
    inventory = json.loads((out / "inventory.json").read_text())
    for path, digest in inventory["files"].items():
        assert hashlib.sha256((out / path).read_bytes()).hexdigest() == digest
    assert original == {
        p.relative_to(report): p.read_bytes() for p in report.rglob("*") if p.is_file()
    }
    cli.replay_report(report)


@pytest.mark.parametrize(
    "change",
    [
        {"publication_authorized": False},
        {"content_scope": "full_evidence"},
        {"collection_closed": False},
        {"report_manifest_sha256": "0" * 64},
        {"condition_ids": []},
        {"condition_ids": ["ordinary", "ordinary"]},
        {"authorization_reference": " "},
        {"schema_version": "scopebench.handoff.permission.v1"},
        {"include_raw_records": True},
    ],
)
def test_aggregate_export_refuses_wrong_permission_scope_without_writes(tmp_path, change):
    report, consent = aggregate_source(tmp_path)
    consent.update(change)
    permission = tmp_path / "permission.json"
    permission.write_text(json.dumps(consent))
    out = tmp_path / "denied-export"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "handoff",
                "export",
                "--summary-only",
                "--report",
                str(report),
                "--permission",
                str(permission),
                "--out",
                str(out),
            ]
        )
    assert exc.value.code == 2
    assert not out.exists()
    assert not list(tmp_path.glob(".scopebench-denied-export-stage-*"))


def test_aggregate_export_needs_permission_and_does_not_replace_full_scope(tmp_path):
    report, consent = aggregate_source(tmp_path)
    out = tmp_path / "public"
    with pytest.raises(ValueError, match="complete explicit aggregate permission"):
        workflow.export_evidence(report, None, None, out, summary_only=True)
    assert not out.exists()
    permission = tmp_path / "permission.json"
    permission.write_text(json.dumps(consent))
    with pytest.raises(ValueError, match="--work-root"):
        workflow.export_evidence(report, None, permission, out)
    assert not out.exists()
    with pytest.raises(ValueError, match="complete explicit permission"):
        workflow.export_evidence(report, tmp_path, permission, out)
    assert not out.exists()


def test_aggregate_export_refuses_a_tampered_source_report(tmp_path):
    report, consent = aggregate_source(tmp_path)
    value = json.loads((report / "report.json").read_text())
    value["conditions"][0]["verified_completions"] = 5
    (report / "report.json").write_text(json.dumps(value))
    permission = tmp_path / "permission.json"
    permission.write_text(json.dumps(consent))
    out = tmp_path / "invalid-export"
    with pytest.raises(ValueError, match="frozen file changed"):
        workflow.export_evidence(report, None, permission, out, summary_only=True)
    assert not out.exists()


def test_aggregate_export_omits_custom_labels_and_retains_unknown_totals(tmp_path):
    report, consent = aggregate_source(tmp_path)
    assignments = json.loads((report / "inputs/assignments.json").read_text())
    sessions = json.loads((report / "inputs/sessions.json").read_text())
    assignments[0]["condition_id"] = sessions[0]["condition_id"] = "PRIVATE_CONDITION_LABEL"
    assignments[0]["participants"][0]["role"] = "PRIVATE_ROLE_LABEL"
    sessions[0]["participants"][0]["role"] = "PRIVATE_ROLE_LABEL"
    # These are test copies. The original source and its frozen study stay unchanged.
    coverage = next(e for e in sessions[0]["events"] if e["event_type"] == "coverage")
    coverage["coverage"] = "unknown"
    private = tmp_path / "private-custom-report"
    cli.write_report(assignments, sessions, [], private)
    consent["condition_ids"] = ["PRIVATE_CONDITION_LABEL"]
    consent["report_manifest_sha256"] = hashlib.sha256(
        (private / "manifest.json").read_bytes()
    ).hexdigest()
    permission = tmp_path / "permission.json"
    permission.write_text(json.dumps(consent))
    out = tmp_path / "aggregate"
    workflow.export_evidence(private, None, permission, out, summary_only=True)
    public = "\n".join(p.read_text() for p in out.iterdir())
    assert "PRIVATE_CONDITION_LABEL" not in public and "PRIVATE_ROLE_LABEL" not in public
    condition = json.loads((out / "summary.json").read_text())["conditions"][0]
    assert condition["format"] == "Custom format 1"
    assert condition["total_active_human_minutes"] is None
    assert condition["timing_complete"] is False
    assert "Unknown" in (out / "summary.md").read_text()
