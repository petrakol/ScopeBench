# Contributing

Keep changes tied to measuring human work, verifying outcomes or reproducing the
evidence. The [research protocol](docs/RESEARCH.md) defines the intended scope.

## Setup

Use the [isolated, locked setup in README](README.md#see-the-decision-in-two-minutes).
Read [AGENTS.md](AGENTS.md) for the engineering rules that apply to changes.

For development, make `uv` available in the current terminal and install the
locked development tools. After `./start`, its local tool directory can be added
to this terminal's PATH; an existing matching `uv` on PATH also works. This
does not edit your shell profile. The developer `.venv` is separate from the
launcher's runtime environment.

```bash
export PATH="$PWD/.scopebench-tools/uv-0.13.13:$PATH"
uv sync --frozen --extra dev --python 3.11.18
```

## Select checks by the changed contract

Before running checks, identify the production owner, its callers and the test
owners affected by the change. State the selected commands, the risk they cover
and expected elapsed time. The current suite is small, but a touched filename or
an ordinary PR merge does not by itself require full release acceptance.

| Changed behavior | Test owner and adjacent coverage |
|---|---|
| First-run tool setup, isolated environment and failure recovery | `tests/test_start.py`; exercise the actual shell launcher with isolated tools, plus a real runtime launch. Native macOS acceptance remains separate. |
| Record validation, active intervals, recovery, effort and quality accounting | `tests/test_handoff_core.py`; add affected interface cases for persisted sessions or recording controls. |
| Study inputs, participant packets, frozen resource bindings and fixed code checks | `tests/test_handoff_study.py`; add affected interface cases for preparation, verification or assessment. |
| Local HTTP boundary, recording controls, submission, CLI collection and replay | `tests/test_handoff_interface.py`; include core or study cases when their contracts change. |
| Shared personal practice, terminal controls and private receipts | `tests/test_practice.py`; preserve v2 resumes, failed attempts, interrupted intervals and unknown acceptance. |
| Browser practice transport, controls, retries and shutdown | `tests/test_practice_browser.py`; use real loopback HTTP for attachment, revision conflicts, continuity and saved results. Check `practice.html` interactions and appearance separately in a native browser. |
| Recording plans and participant recorder shutdown | `tests/test_record.py`; exercise a terminal and the loopback server for signal handling. |
| Guided verification, assessment and report summaries | `tests/test_assessment_flow.py` and `tests/test_summary.py`; preserve prior submissions, judgments and replay bindings. |
| Pilot pack and timing-reference diagnostics | `tests/test_pilot.py`; validate authored resources, independent reference bindings and unknown tolerances. |
| Root command dispatch, quickstart preview and packaged resources | `tests/test_cli.py`; run the installed-wheel check for packaging, dependencies or entry-point changes. |
| Reviewed-release source/version/tag rules | `tests/test_release.py`; exercise the manual publication guard with temporary metadata/repositories, never a real publication. |

Select named tests within these owners when the behavior is bounded. Extend the
existing owner instead of creating another broad audit suite. For example:

```bash
make static
make test TEST_ARGS="tests/test_handoff_core.py"
make test TEST_ARGS="tests/test_handoff_interface.py::test_saved_submission_survives_later_workspace_edits"
```

Documentation/comment-only changes need diff, link, command and policy review;
do not run application suites unless behavior, fixtures, dependencies or
configuration also change. After a correction, rerun the failing case and the
coverage affected by that correction. Reuse passing results while the relevant
source, tests, configuration and dependencies remain unchanged. Documentation-only
follow-ups do not invalidate application results.

Use deterministic fixtures, bounded readiness waits and controlled time. Real
local HTTP exercises transport and authorization; in-process HTTP/ASGI tests
exercise application behavior. UI interaction changes need the affected control,
stale-state, recovery and focus cases. Visual changes also need a focused native
browser check at affected widths. API tests and synthetic geometry do not prove
appearance; report unavailable browser checks accurately.

Persistence and schema changes must cover populated prior records, reopening,
replay and unsupported-version refusal where affected. Keep distinct denial,
uncertain, missing and historical cases when combining tests. Fix a flaky fixture
or report the failure; never narrow the run merely to hide a failed check.

For routine work, aim for a verification plan within 5–10 minutes; these local
checks normally finish much faster. Explain the specific risk before starting a
longer plan. The time target never permits skipping required cases or claiming an
interrupted check passed.

## Complete acceptance and additional checks

```bash
make check
make wheel-check
make package-check
make audit
```

`make check` is the complete manual application and frozen-study acceptance
path. It runs static checks and the full test suite by default. Choose it
for release acceptance or shared changes whose affected contracts cannot be
bounded, and record that reason before running it. `make check TEST_ARGS="..."`
runs the same static/study checks with only the stated pytest selection; report
it as focused acceptance, not a full-suite pass. For full acceptance, also run
the complete tests on Python 3.10.22 and record both interpreter results.

Run `make validate-study` for study inputs or their loader. `make wheel-check`
checks an installed wheel with only the declared locked runtime dependencies;
`make package-check` also rebuilds from the source distribution. Both preserve
the frozen-resource boundary. Run `make audit` when dependencies or their lock
change and for release acceptance, covering each supported dependency branch.
The owner requires manual-only verification. Do not create, restore or trigger
GitHub Actions or automatic Dependabot updates, which also create Actions jobs.
Workflow files and automatic update configuration have been removed. Record
manual checks against the exact reviewed source; a PR
does not acquire acceptance evidence merely by having no automated checks.

For the distinct locked dependency branches, run the audit manually in each
supported interpreter:

```bash
uv run --isolated --frozen --extra dev --python 3.10.22 python scripts/audit_dependencies.py
uv run --isolated --frozen --extra dev --python 3.11.18 python scripts/audit_dependencies.py
```

Before a manual release, record the exact source SHA, complete test/static,
demo/replay, both dependency-audit and package-check results, runtime versions
and artifact checksums. Verify source/version/tag consistency with the manual
release guard and publish only those reviewed artifacts. Do not replace an
existing tag or release, and do not describe an unsigned receipt as authenticated
proof. A failed manual check remains a failed check.

On Python 3.11+, the manual helpers accept explicit arguments. Replace
`FULL_REVIEWED_SHA` with the actual reviewed commit and keep the referenced
verification notes with the results:

```bash
python scripts/release_guard.py request --version 0.10.0 --tag v0.10.0 --target-sha FULL_REVIEWED_SHA
python scripts/release_receipt.py --target-sha FULL_REVIEWED_SHA --version 0.10.0 --out-dir release-receipt --verification-reference local-checks.md dist/scopebench-0.10.0-py3-none-any.whl dist/scopebench-0.10.0.tar.gz uv.lock
```

The guard validates source/version/tag/notes consistency without publishing. The
receipt records supplied verification references and checksums; it does not prove
that the checks ran. Actual publication is a separate manual operation.

Finish implementation before final verification. Report actual commands,
selected coverage, results, elapsed time, omitted checks with reasons and any
failures or blocks. Review the full diff before committing.

Use `make format` for application code. **Do not format or repair frozen study
inputs incidentally.** Candidate patches include deliberate defects and their
exact bytes are checked by the study manifest. A study change requires its own
version and review.

## Records

Keep fixtures separate from observed sessions. Retain all assigned attempts,
including failed, abandoned and missing work, and count preparation and respondent
effort. Add timing corrections with reasons; do not overwrite original events.
Only publish participant records with permission. Never commit credentials. Keep
collection under the ignored `.scopebench-runs/` root or outside the checkout;
publish only a deliberately reviewed export. See the [safe reporting and
recording boundary](docs/REPRODUCING.md#privacy-and-safe-failure-reports).

## Optional native-browser acceptance

Use an acceptance environment containing the locked project dependencies,
Playwright and an actual native Chromium executable. Playwright/Chromium are not
runtime dependencies. Record their versions and run the focused synthetic journey:

```bash
python scripts/check_browser.py --chromium /absolute/path/to/chromium --out .scopebench-runs/browser-check
```

The command exercises the recorder, personal practice, landing page, demo and
summary using actual controls over loopback HTTP. It writes a receipt plus
desktop/mobile screenshots. The recorder journey includes preparation without
reviewer exposure, explicit reviewer reveal and focus, the exact editable path,
question-response reconciliation, a readable captured receipt, bound continuation
commands, same-run report publication and read-only second-page ownership before
explicit takeover/recovery. The practice journey includes the full authorized
task, original source, unresolved and failed attempts followed by repair, every
check and captured submission, unsaved edits, dialog focus, a lost committed
response, disconnected-read recovery and confirmed time during uncertainty.
Inspect those screenshots and the affected focus/keyboard behavior; geometry
assertions alone do not prove appearance. `--headed` is available when
the acceptance machine has a graphical display. The fixture is synthetic and
never human-study evidence.

For the earlier 0.8.0 delivery the native Chromium browser could not launch: the installed
Chromium path was a wrapper without its binary, an official download returned
403, and the cloud browser could not reach the workspace's loopback server.
The complete Chromium command has since passed on clean Linux source with a real
native Chromium headless executable. See [the follow-up verification record](docs/verification_followup_2026-12-12.md)
for all 34 journeys, source hashes and remaining platform limits. The earlier
[verification receipt](docs/verification_0.10.0.md) remains historical.

Reports use fresh output directories. For a repeat demonstration, choose another
directory with `make demo DEMO_OUT=another-demo`. Follow
[reproduction instructions](docs/REPRODUCING.md) to inspect existing evidence.

## Native Mac acceptance of this delivery

Use an Apple silicon Mac, the locked developer environment and an installed
native Chrome plus Playwright. Follow the normal demo, practice and recording
routes in the README. Exercise an interrupted practice draft, a failed check
followed by repair, a planned recording and its resume/finish/assessment flow.
Record the source revision, macOS version, architecture and actual results.

For browser practice, inspect both desktop and narrow widths. Start a new
exercise, look up the policy, explicitly keep a one-second maximum and run the
checks. Repair it to 30 seconds and check again; both attempts must remain in
the result. Try an unapplied edit before saving, cancel the unresolved dialog,
pause/resume, refresh during active work and reopen the saved exercise. Check
keyboard focus, errors and the second-page recovery controls. Finishing must
leave the saved result visible. These personal fixtures are software acceptance,
not participant observations.

The browser checker records desktop and narrow screenshots of the recorder,
personal practice, same-run result, demo and derived summary on that machine:

```bash
uv run --frozen --extra dev python scripts/check_browser.py --native-macos --out .scopebench-runs/mac-acceptance
```

Playwright and native Chrome belong to the acceptance environment. Inspect the
screenshots and keyboard/focus behavior. The native-only flag refuses a Linux
run. A generated receipt accompanies the screenshots. Keep failures and absent
checks visible in the implementation ledger.
