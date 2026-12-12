"""Readable summaries retain exact evidence, quality boundaries and source links."""

import hashlib
from html.parser import HTMLParser
from urllib.parse import unquote

import pytest

from scopebench.handoffs import cli
from scopebench.handoffs.recorder import Recorder
from scopebench.handoffs.study import prepare_assignment, read_json
from scopebench.handoffs.summary import write_summary
from scopebench.handoffs.web import checkpoint_artifact
from scopebench.handoffs.workflow import initialize_run
from test_handoff_core import assignment, checks, create, finished


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href")


def test_summary_is_separate_repeatable_and_links_exact_bundle(tmp_path):
    evidence = tmp_path / "démonstration with spaces"
    cli.demo(evidence)
    original = {p.relative_to(evidence): p.read_bytes() for p in evidence.rglob("*") if p.is_file()}
    output = write_summary(evidence)
    assert output == evidence.with_name(evidence.name + "-summary.html")
    assert write_summary(evidence) == output
    html = output.read_text()
    assert "Authored fixture example" in html
    assert "4 min 40.0 s" in html
    assert "2 min 20.0 s" in html
    assert "Unknown" in html and "Start the assigned review." in html
    links = Links()
    links.feed(html)
    links.links = [href for href in links.links if not href.startswith("#")]
    assert len(links.links) == (7 if (evidence / "inputs/assessment_attempts.json").exists() else 6)
    assert all((output.parent / unquote(href)).is_file() for href in links.links)
    assert original == {
        p.relative_to(evidence): p.read_bytes() for p in evidence.rglob("*") if p.is_file()
    }
    cli.replay_report(evidence)


def test_summary_identifies_bound_snapshot_and_evidence_only_commands(tmp_path):
    evidence = tmp_path / "saved evidence"
    cli.demo(evidence)
    manifest = read_json(evidence / "manifest.json")
    digest = hashlib.sha256((evidence / "manifest.json").read_bytes()).hexdigest()
    html = write_summary(evidence).read_text()
    assert digest in html
    assert "Later recording work or judgments do not update it" in html
    assert "Evidence bundle only" in html
    assert "Replay this exact saved evidence" in html
    assert "Continue review or repair" not in html
    if "captured_at" in manifest:
        assert manifest["captured_at"] in html


def test_summary_commands_continue_only_the_matching_recording(tmp_path, monkeypatch):
    import shlex

    from scopebench.handoffs import record

    answers = iter(["yes", "reviewer"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    directory = record._new_recording(tmp_path / "récordings with spaces", None, None, None, None)
    assert directory is not None
    report = directory / "report"
    plan = read_json(directory / "work/assignment.json")
    cli.write_report([plan], [], [], report)
    output = write_summary(report, run_dir=directory / "run")
    html = output.read_text()
    assert "Continue review or repair" in html
    assert "Verify or assess and save a new result" in html
    assert "Continue the independent assessor audit" in html
    expected = shlex.join([str(directory)])
    from html import escape

    assert escape(expected) in html
    assert read_json(directory / "run/run.json")["run_id"] in html
    original = output.read_bytes()
    monkeypatch.chdir(tmp_path)
    assert write_summary(report, run_dir=directory / "run").read_bytes() == original


def test_summary_rejects_replaced_output_and_paths_inside_evidence(tmp_path):
    evidence = tmp_path / "report"
    cli.demo(evidence)
    output = write_summary(evidence)
    output.write_text("an earlier edited summary")
    with pytest.raises(FileExistsError):
        write_summary(evidence)
    assert output.read_text() == "an earlier edited summary"
    with pytest.raises(ValueError, match="inside a saved report"):
        write_summary(evidence, evidence / "extra.html")
    alias = tmp_path / "report-alias"
    alias.symlink_to(evidence, target_is_directory=True)
    with pytest.raises(ValueError, match="inside a saved report"):
        write_summary(evidence, alias / "extra.html")
    cli.replay_report(evidence)


def test_observed_summary_keeps_conditions_and_incomplete_quality_separate(tmp_path):
    first = assignment(case="one", participant="a", condition="ordinary")
    first_recorder = finished(tmp_path, first)
    first_session = first_recorder.snapshot()
    first_checks = checks(first, first_session)[:1]
    second = assignment(case="two", participant="b", condition="checklist")
    second_recorder = finished(tmp_path, second, start=200)
    second_session = second_recorder.snapshot()
    second_checks = checks(second, second_session, accepted=False)[1:]
    evidence = tmp_path / "report"
    cli.write_report(
        [first, second], [first_session, second_session], first_checks + second_checks, evidence
    )
    html = write_summary(evidence).read_text()
    assert "Recorded review work" in html and "Authored fixture example" not in html
    assert "<h2>ordinary</h2>" in html and "<h2>checklist</h2>" in html
    assert html.count("1 min 0.0 s") >= 2
    assert "2 min 0.0 s" not in html
    assert "Obtain an independent human acceptance assessment." in html
    assert "Rejected" in html and "Detected" in html and "Unknown" in html
    assert "<td>Passed</td><td>Pending</td>" in html
    assert "<td>Pending</td><td>Rejected</td><td>Detected</td>" in html


def test_summary_escapes_supplied_free_text_and_does_not_infer_acceptance(tmp_path):
    plan = assignment()
    recorder = finished(tmp_path, plan, status="unresolved")
    raw = read_json(recorder.path)
    for event in raw["events"]:
        if event["event_type"] == "submit":
            event["text"] = '<img src=x onerror="blocker">'
    evidence = tmp_path / "report"
    cli.write_report([plan], [raw], [], evidence)
    html = write_summary(evidence).read_text()
    assert "<img" not in html and "&lt;img src=x onerror=&quot;blocker&quot;&gt;" in html
    assert "Review the blocker and decide whether to resume the assignment." in html
    assert "Outcome assessment pending." in html


def test_summary_replays_before_publishing(tmp_path):
    evidence = tmp_path / "report"
    cli.demo(evidence)
    (evidence / "report.md").write_text("changed")
    with pytest.raises(ValueError, match="frozen file changed"):
        write_summary(evidence)
    assert not evidence.with_name(evidence.name + "-summary.html").exists()


def test_summary_links_only_captured_hash_checked_source_from_matching_run(tmp_path):
    work = tmp_path / "private work"
    plan = prepare_assignment(None, "clamp_correct", "ordinary", "reviewer", work)
    run = tmp_path / "run"
    initialize_run([work / "assignment.json"], run)
    recorder = Recorder.create(work / "session.json", plan, plan["participants"])
    recorder.start("reviewer", "review", at=100)
    recorder.pause("reviewer", at=160)
    fingerprint = checkpoint_artifact(work / "assignment.json", plan)
    recorder.submit("resolved", fingerprint, at=161)
    evidence = tmp_path / "report"
    cli.write_report([plan], [read_json(recorder.path)], [], evidence)
    output = write_summary(evidence, run_dir=run)
    links = Links()
    links.feed(output.read_text())
    code = [output.parent / unquote(href) for href in links.links if href.endswith(".py")]
    assert len(code) == 1
    assert code[0].name == fingerprint + ".py"
    assert hashlib.sha256(code[0].read_bytes()).hexdigest() == fingerprint
    (work / "workspace/solution.py").write_text("a later workspace edit")
    assert write_summary(evidence, run_dir=run) == output
    code[0].write_text("tampered captured source")
    with pytest.raises(ValueError, match="captured code differs"):
        write_summary(evidence, tmp_path / "different.html", run_dir=run)
    assert not (tmp_path / "different.html").exists()


def test_summary_refuses_run_with_another_assignment_roster(tmp_path):
    evidence = tmp_path / "report"
    cli.demo(evidence)
    work = tmp_path / "work"
    prepare_assignment(None, "clamp_correct", "ordinary", "different", work)
    initialize_run([work / "assignment.json"], tmp_path / "run")
    with pytest.raises(ValueError, match="does not match"):
        write_summary(evidence, run_dir=tmp_path / "run")


def test_summary_includes_supplied_assessment_time_once_with_timed_overhead(tmp_path):
    plan = assignment()
    recorder = create(tmp_path, plan, extras=[{"actor_id": "observer", "role": "observer"}])
    recorder.start("p1", "review", at=100)
    recorder.pause("p1", at=160)
    recorder.start("observer", "measurement", at=161)
    recorder.pause("observer", at=171)
    recorder.declare_coverage("p1", "review", "recorded", "Review captured", at=171.5)
    from test_handoff_core import ARTIFACT

    recorder.submit("resolved", ARTIFACT, at=172)
    session = recorder.snapshot()
    outcomes = checks(plan, session)
    outcomes[1]["assessment_seconds"] = 47
    evidence = tmp_path / "report"
    report = cli.write_report([plan], [session], outcomes, evidence)
    assert report["conditions"][0]["measurement_seconds_lower_bound"] == 57
    html = write_summary(evidence).read_text()
    assert "Study-only effort · lower bound</td><td>57.0 s" in html
    assert "separately supplied assessment time</td><td>47.0 s" in html
    assert "Assessment records with unknown effort</td><td>0" in html


def test_summary_distinguishes_current_and_retained_human_judgments(tmp_path):
    plan = assignment()
    recorder = finished(tmp_path, plan)
    session = recorder.snapshot()
    current = checks(plan, session)
    rejected = checks(plan, session, accepted=False)[1]
    current[1]["record_id"] = "corrected-human"
    current[1]["supersedes"] = rejected["record_id"]
    current[1]["supersession_reason"] = "synthetic clerical correction"
    evidence = tmp_path / "report"
    report = cli.write_report([plan], [session], [current[0], rejected, current[1]], evidence)
    assert report["conditions"][0]["verified_completions"] == 1
    html = write_summary(evidence).read_text()
    assert "<td>Rejected</td><td>1</td><td>Retained</td>" in html
    assert "<td>Accepted · independence declared</td><td>0</td><td>Current</td>" in html


def test_summary_decision_keeps_denominator_and_unknowns_visible(tmp_path):
    evidence = tmp_path / "example"
    cli.demo(evidence)
    html = write_summary(evidence).read_text()
    assert "A worked accounting example" in html
    assert "<span>Fixture completions</span><strong>1 / 3</strong>" in html
    assert "<span>Missing sessions</span><strong>1</strong>" in html
    assert "Unresolved / abandoned</td><td>1 / 0" in html
    assert "Prepare a timing-reference worksheet for this snapshot" not in html
    assert "workflow recommendation needs observed work" in html


def test_summary_puts_person_time_quality_and_exact_snapshot_in_one_receipt(tmp_path):
    evidence = tmp_path / "example"
    cli.demo(evidence)
    html = write_summary(evidence).read_text()
    overview = html.split('<section class="decision"', 1)[1].split("</section>", 1)[0]
    assert "All assigned human work" in overview
    assert "Complete effort coverage" in overview and "Verified usable" in overview
    assert "Unknown total" in overview and "Recorded at least" in overview
    assert "Frozen snapshot" in overview
    assert hashlib.sha256((evidence / "manifest.json").read_bytes()).hexdigest() in overview
    assert "Assignment disposition" in overview
    assert "Each assignment appears in one disposition" in overview
    assert "do not establish which workflow to adopt" in overview


def test_observed_summary_names_specific_missing_work_before_the_details(tmp_path):
    missing = assignment(case="missing_review")
    evidence = tmp_path / "report"
    cli.write_report([missing], [], [], evidence)
    html = write_summary(evidence).read_text()
    assert 'id="decision-title">1 assigned review lacks a recording' in html
    assert "Missing review</h3>" in html


def test_unchanged_signoff_groups_artifact_without_erasing_submission_work(tmp_path):
    from test_handoff_core import ARTIFACT

    plan = assignment()
    plan["work_requirements"].append({"actor_id": "p1", "activity": "verification"})
    recorder = finished(tmp_path, plan)
    recorder.reopen("p1", "Ordinary sign-off after checking unchanged captured code", at=164)
    recorder.start("p1", "verification", at=170)
    recorder.pause("p1", at=200)
    recorder.declare_coverage("p1", "verification", "recorded", "Sign-off captured", at=201)
    recorder.submit("resolved", ARTIFACT, at=202)
    report = tmp_path / "report"
    cli.write_report([plan], [recorder.snapshot()], [], report)
    html = write_summary(report).read_text()
    assert "2 submission events across 1 captured version" in html
    assert "Captured version 1 · 2 submission events" in html
    assert "Ordinary sign-off may add a submission event for unchanged code" in html
    assert "1 min 30.0 s" in html
