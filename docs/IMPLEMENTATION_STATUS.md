# Implementation status

## Latest follow-up

[PR 148](https://github.com/petrakol/ScopeBench/pull/148) completes the maintained
native Chromium acceptance and fixes restart continuity. Reviewed source is
`320ee45f1671c56edabfdc9d070d61fde0925807`. The complete run passed 34 journey
checks with 36 desktop/mobile screenshots in 31.86 seconds. Python 3.11 passed
601 tests and Python 3.10 passed 600 plus one expected release-helper skip.
Installed wheel/source rebuild and both locked dependency audits passed.

Reviewed planner versions now survive refresh, retain their original worksheet
and reuse the original sealed assignment after restart. A single follow-up
window serves verification and assessment. Recovered operational timing stays
visibly incomplete. Child tools can return to the parent workspace. Release
receipts v2 cover all three frozen inventories and annotated tags are checked
against their actual commit.

The 170-item register now has 131 implemented findings, 31 requirements for human
evidence, seven retained study boundaries and one pending publication. Native Mac
and assistive-technology acceptance remain human/platform work. Actual independent
reviewers, measurement validation and paid model collection remain pending.
See [the exact verification record](verification_followup_2026-12-12.md).

## Previous delivery · 0.10.0

The [12 December audit register](AUDIT_2026-12-12.md) accounts for all 170
findings. It records 130 implemented changes, 31 requirements for human evidence,
seven retained study boundaries, one pending native-platform acceptance and one
pending public release. These categories describe different kinds of evidence.
They do not imply that a human study has been completed.

The [current journey](UX_DELIVERY.md) connects the guided example, unrelated
practice, bound plan, recorder editor, verification, assessment and independent
observer worksheet. Known per-person discrepancies remain visible under unknown
team coverage. Verification v3 adds policy checks without changing historical
study bytes or assigning new evidence to old records.

[Manual verification](verification_0.10.0.md) records 579 passing Python 3.11 tests,
578 passing Python 3.10 tests plus an expected skip, installed package acceptance,
dependency audits and actual native Linux WebKit journeys. The complete maintained
Chromium runner, native Mac and assistive-technology checks remain outstanding.
Paid model collection and actual independent reviewers remain pending.

## Historical 10 December audit

Disposition of the 94 actions from the 10 December 2026 repository audit.
Software acceptance is separate from measurement validity, a completed human
study, authenticated identity and actual outside reproduction. Paid model
collection remains pending; the 19 public v1 files remain unchanged.

The 11 December CPO/CTO/UX work is tracked separately in
[TASKS_2026-12-11.md](TASKS_2026-12-11.md). It distinguishes implemented software
from native checks and the human evidence still pending. [READINESS.md](READINESS.md)
is the concrete handoff for those actual people and decisions.
The exact merged source, commands, results, local artifact checksums and blocked
checks for 0.8.0 are recorded in [VERIFICATION_0.8.0.md](VERIFICATION_0.8.0.md).

The complete 12 December product routes and their evidence boundaries are mapped
in [UX_DELIVERY.md](UX_DELIVERY.md).

## Connected workflow delivery, 12 December 2026

The 0.9.0 interfaces connect the actual private planner, recorder, guided browser
verification/assessment and observer worksheet to the existing mutation and
analysis owners. The offline demo now opens with two defects and saved real
Python check outputs. Personal practice preserves the existing drafts and
history. Reports lead with all assigned work, quality and missing effort.
[UX_DELIVERY.md](UX_DELIVERY.md) maps each route and its evidence boundary.
[VERIFICATION_0.9.0.md](VERIFICATION_0.9.0.md) records the exact verification scope,
commands, observed results and unresolved platform/human checks.

Browser verification now records preflight reading, execution consent, result
inspection and sign-off under the actual operator, including refusal/cancel
without code execution. Earlier captures and incomplete effort are retained.

The full suite passed on both supported Python branches, clean package and
source rebuild checks passed, and both dependency audits found no known
vulnerabilities. Native Linux WebKit checks covered the specific wide/narrow
journeys listed in the receipt. Mac and assistive-technology acceptance, actual
pilot observations, practitioner/method decisions and outside reproduction
remain pending. Version 0.9.0 is prepared in source; no new release tag is claimed.

## Delivery of the eleven targeted tasks

| Task | Software and preparation delivered | Remaining acceptance or human input |
|---|---|---|
| 1. Actual work plan | `record --plan` and guided participant/stage planning, selected study/case/condition, plan retained in the sealed run | Actual people and operational boundary supplied by the facilitator |
| 2. Resume and finish | Bound recording resume, explicit interval recovery, retained submissions and fresh report snapshots | Actual recording use and planned coverage declarations |
| 3. Guided verification and assessment | `finish` and `guided-assess`, named verification operator and timed work, criterion findings, immutable judgments and stale-submission refusal | A qualified person performs the assessment and declares independence |
| 4. Readable actual-session results | Replayed summaries by condition/person/stage, lower bounds and missingness, current/retained outcomes, captured-code links | Native visual inspection of this revision |
| 5. Mac acceptance | Private native `shasum` checksum adapter with corruption refusal; expanded browser acceptance and actual-platform receipt | New full journey must run on an Apple silicon Mac with native browser screenshots inspected |
| 6. Practice repair loop | Guided local browser workspace, explicit policy/change/check steps, retained attempts and cumulative work; terminal fallback | Native browser inspection and first-time usability observation |
| 7. Practice recovery | Default continuation of latest saved v2 exercise, explicit interrupted-interval recovery and immutable receipts; clear corrupt/older-format refusal | Actual user feedback on the new browser recovery flow |
| 8. Pilot task and measurement plan | Three authored request-retry probes, criterion/check map, information inventory, work plan/reference templates and pilot procedure | Practitioner realism/criteria review and actual method/permission choices |
| 9. Measurement pilot | Diagnostic command bound to report and recorded plan tolerances; omission, timing and burden accounting with unknowns retained | Actual participant and reference observations, tolerances chosen before collection and assessment |
| 10. Fair comparison | Three authored handoff recipes and common material inventory, freeze/allocation/analysis procedure | Pilot findings, independent unseen tasks, actual method decisions and final pre-evaluation freeze |
| 11. Inspectable finding | Permission-aware export/replay procedure and public-result/outside-reconstruction instructions | Permitted observed finding, actual publication decision and outside reproducer account |

Software and preparation are delivered separately from the empirical milestones.
The next human milestone remains one measurement-validity pilot. Paid model
collection remains pending.

## Verified implementation and remaining acceptance

- The owner reported a successful 0.8.0 upgrade/launch on an Apple silicon Mac and supplied a native screenshot of the resumed paused, unchecked, unresolved personal exercise. That verifies this launch/render state only, not the complete native/keyboard/assistive-technology journey. The feedback exposed ambiguous resumption wording. Practice now identifies the saved exercise and historical reason, offers “Continue and check draft” followed by explicit local-code-execution consent, retains a separate review/edit route, hides empty current-check details and avoids duplicate paused-time/warning presentation. Original submissions, artifacts, reasons and receipts are unchanged.
- Focused verification for this UI follow-up: `make static` passed (0.62 s); `make test TEST_ARGS='tests/test_practice.py tests/test_practice_browser.py'` passed **60 tests** (5.35 s pytest; 5.84 s command); installed wheel/source rebuild acceptance passed via `make package-check` (24.05 s). The actual served page script also passed four synthetic v2 scenarios over real loopback HTTP: explicit consent/cancel/double-click, lost repair response, stale repair and restored dirty input; opening/attaching adds no durable work and the original attempt/artifact/receipt bytes remain unchanged. The maintained optional native checker includes this resumption journey, but the revised appearance still needs native inspection. No dependencies, formats, study files, Actions or paid model calls changed.
- The CPO/CTO/UX software work prepares 0.8.0: current-page ownership and a single-server lease, confirmed-checkpoint continuity recovery, strict request bounds, all-assessment-attempt timing, exact correction/adjudication rules, tri-state retained quality and conservative pilot threshold decisions. New report/manifest v4 binds UTC capture time and assessment-attempt inputs. Session and personal-practice v2 remain supported; older reports require their recorded analysis source. The guided console, assessor drafts, work-plan entry, practice evidence and saved-snapshot commands now follow the complete operational journey. [The task tracker](TASKS_2026-12-11.md) distinguishes software delivery from pending human milestones.
- Final `make check` passed static checks (39 formatted files, 21 typed modules), **459 tests** on Python 3.11.18 (27.17 s pytest; 28.47 s command) and frozen-study validation. `uv run --isolated --frozen --extra dev --python 3.10.22 python -m pytest -q` passed **458 tests with one expected release-helper skip** (30.52 s pytest; 31.58 s command). Upstream deprecation warnings remain. `make package-check` passed clean installed wheel and source-distribution rebuild acceptance in **18.98 s**, including v4 input/resource inventory, actual loopback HTTP, practice resume and report/summary/replay. Both locked dependency audits reported no known vulnerabilities (3.11: 8.11 s; 3.10: 6.99 s). The lockfile changes only the root project version; resolved dependencies and both frozen task packs are unchanged.
- An independent actual launcher/PTY/TCP journey passed in **4.41 s**: practice 2/6 failure → 6/6 repair and reopen; planned recording, external-file capture and original-operation retry; post-capture edit isolation; guided fixed checks; interrupted assessor draft/criterion/time retention and exact resume; v4 summary/replay. All inputs were explicitly synthetic software checks with independence false; temporary data and listeners were removed. The actual recorder page script also passed a real-loopback DOM harness (17.85 s) for state, drafts, ownership, stalled reads/posts, receipt reconciliation and focus wiring. These checks are not native appearance or participant evidence.
- Native visual/keyboard/assistive-technology acceptance remains **blocked**, not passed: current `chromium --version` exits 127 because the installed wrapper has no browser binary. The earlier official browser download returned 403; no proxy or alternative acceptance claim was substituted. The expanded manual browser checker is prepared, not executed natively here. Actual claimed-platform acceptance and the practitioner/method/participant/outside-review steps remain in [READINESS.md](READINESS.md). Version 0.8.0 release notes and manual guard/receipt commands are prepared; no new release/tag is published while that acceptance is pending. Paid model collection stays pending.
- An initial offline lock refresh could not resolve uncached registry metadata. The existing resolved graph was retained and only the root project version changed; `uv lock --check --offline` passed. No dependency upgrade was introduced to make a check pass. Focused integration failures during implementation were corrected, including protocol status classification, v4 expectations, exact audit recovery and legacy direct-assessment time coverage; the final complete runs above passed.
- The latest Mac transcript showed an invalid finish choice silently ending practice. `./start practice` now opens a guided local browser workspace, continuing the latest saved exercise. Policy, current code, suggested next action and checks stay together; mismatch, execution and unresolved decisions are explicit. Finishing leaves a saved result and all-attempt history visible. `--terminal` remains available, and invalid terminal finish choices reprompt. Both interfaces share the existing private v2 mutation owner; prior drafts, submissions, checks and receipts are retained.
- Browser practice uses actual loopback HTTP with Host/Origin/token enforcement, single-page ownership, revision checks and retry reconciliation. An uncertain save closes further writes until reopening. Refresh or lost continuity requires explicit recovery through the latest checkpoint, with the timer paused. Five-second checkpoints and a 15-second contact threshold protect against charging disconnected time; this does not establish human attention or complete timing. Terminal finish also validates under the shared lock; cancelling recovery or interrupting an edit preserves durable state.
- `make check` passed static checks, 374 tests and frozen-study validation in 18.95 s. After the test-discovery-only correction below, final `make test` passed **374 tests** on Python 3.11.18 (17.05 s; 17.56 s command time); `uv run --isolated --frozen --extra dev --python 3.10.22 python -m pytest -q` passed **373 tests with one expected release-helper skip** (18.57 s; 20.68 s command time). Upstream deprecation warnings remain. `make package-check` passed in 12.80 s. Its installed browser smoke uses only runtime dependencies and actual TCP for start, policy lookup, change, consented checks, finish and v2 resume. Independent software acceptance exercised the actual shell launcher twice, the exact terminal failure sequence, page-script controls against real HTTP, stale tabs, lost responses and write failures. These are isolated software fixtures, not participant observations. Native visual/keyboard acceptance is still blocked here by a missing Chromium binary and an official-download 403; actual Safari/Chrome inspection on a Mac remains pending.
- During parallel verification, pytest discovered setuptools' transient source-distribution copy, causing duplicate-import collection errors on Python 3.10. Test discovery is now explicitly rooted at `tests/`; the complete selection and parallel package-build journey pass. Runtime dependencies, the lockfile, both frozen study packs and the manual-only verification policy are unchanged.
- A subsequent Mac practice report exposed a legitimate temporary-directory alias being rejected at submission. The artifact boundary now resolves the prepared assignment root and checks links within that root. Real aliased-directory regressions cover submit/resume/repair and retain workspace/file escape refusals. Practice now shows its goal and current settings, confirms a choice that differs from a known policy, explains a failing retry, and saves a recovery command after a capture error.
- This fix passed 129 affected practice/interface/recording/assessment/CLI tests on Python 3.11 (7.40 s), 70 practice/interface tests on Python 3.10 (4.74 s), static checks and installed wheel/source rebuild acceptance (21.69 s). An actual terminal run with an aliased TMPDIR recovered a stopped one-second draft, retained earlier checkpoints and both submissions, and repaired a 2/6 result to 6/6 in 0.93 s. These are software checks. Native Mac acceptance of this fix still needs the actual run.
- The eleven-task delivery passed the complete suite on Python 3.11.18 (**311 tests**, 15.34 s; 16.34 s command time) and Python 3.10.22 (**310 tests**, one expected release-helper skip, 16.58 s; 18.22 s command time). Upstream deprecation warnings remain. Static checks passed for 36 formatted files and 19 typed modules. Frozen v1 validation passed. Installed wheel and source-distribution rebuild acceptance passed in 22.04 s with both task packs, readable report/replay and clean runtime imports. After a terminal wording correction identifying all operational work, the 23 affected recording/assessment tests passed in 2.23 s and final package acceptance passed in 11.30 s.
- An actual cold Linux launcher/terminal/loopback acceptance run passed six journeys in 23.32 s, including failed-check repair, interrupted draft resume, planned two-person recording/resume, verification, assessor cancellation and summary/replay. These were isolated software-test inputs, and their temporary recordings were removed. The 50 launcher tests cover macOS checksum-tool fallback and corrupt-archive refusal. `--native-macos` correctly refuses this Linux environment. Native Mac/browser acceptance and actual human study evidence remain pending.
- The launcher now offers a synthetic worked example, an interactive personal practice review and a local participant recorder. Linux terminal and loopback checks exercised each route, including consent, repairs, fixed-check failures, interrupts, completed saves and offline replay. These checks used software-test inputs. The revised preview’s links and accounting were checked. Native visual inspection of this revision is pending.
- Manual verification of these changes passed 238 tests on Python 3.11.18 (9.86 s) and 237 on 3.10.22 (9.20 s), with one expected release-helper skip on 3.10. Static checks and installed wheel/source rebuild checks passed. The frozen study pack and runtime dependencies are unchanged.
- First-run inspection: `./start` now prepares pinned tools and a separate runtime without requiring caller Python, pip, uv or activation, then saves/replays a fresh fixture report and opens a static preview. CLI/interface coverage passed **75 tests** in 3.86 s; the final shell-launcher owner passed **21 tests** in 1.68 s. These are focused results, not a new full-suite result. Lint/format passed for 26 files and mypy for 14 modules. Installed-wheel and source-distribution rebuild acceptance passed with the new quickstart, repeated output preservation and offline replay; runtime dependencies and frozen study bytes are unchanged.
- Actual Linux first launch in a fresh checkout path with spaces and an accented character downloaded the official pinned uv, Python and dependencies in **27.79 s**. An offline repeat took **0.31 s**; exact printed replay, nested working directory, CLI passthrough, absence of development dependencies and preserved existing `.venv`/evidence passed (28.67 s total). These are local installation timings, not human-effort study observations or a promised startup time. The owner subsequently confirmed on an Apple silicon Mac that the first run installed both tools, replayed the example, and displayed the original static report. The installation log reported that the uv installer skipped its SHA-256 check because `sha256sum` was unavailable. The new practice and recording modes, the revised preview, and full native macOS acceptance remain to be checked on that platform.
- Full application acceptance: **184 tests passed** on Python 3.11.18 (3.86 s) and Python 3.10.22 (4.85 s; 5.98 s including setup). After the manual-only release helper conversion, unchanged application results were reused; its affected owner passed 20 tests on 3.11 and 19 tests with one intentional skip on 3.10 (the manual source guard requires 3.11 TOML support). Lint/format passed for 24 files; mypy passed 13 modules after initial narrowing errors were fixed.
- Final installed package acceptance: wheel plus source-distribution rebuild, clean runtime dependencies, actual loopback HTTP and offline replay passed in 17.01 s. Both locked Python dependency branches were audited with no known vulnerabilities reported; their dependency graph is unchanged by the project-version update.
- Delivery controls first merged in [PR #133](https://github.com/petrakol/ScopeBench/pull/133), commit `8eac78ee90c1`. The owner subsequently required manual-only verification: [PR #134](https://github.com/petrakol/ScopeBench/pull/134) removed all three workflow files, and [PR #135](https://github.com/petrakol/ScopeBench/pull/135) removed automatic Dependabot update configuration because those updates also create Actions jobs. Local audit/package/guard helpers remain. The 0.7.0 instrument is not yet a published release.
- JavaScript syntax passed Node checking. Native-browser interaction/visual acceptance is **blocked**, not passed: missing native Chromium binary, official download 403 and cloud-browser loopback refusal. `scripts/check_browser.py` provides a repeatable synthetic journey but has not executed.
- The owner explicitly requested no GitHub Actions or automatic Dependabot updates. Workflow restoration, required hosted status checks and automated release gates are superseded, not outstanding work. Manual Make verification records the exact source, commands and results. Historical hosted failures are not passing evidence and need not be restored.

The first measurement-validity pilot can use a safe facilitator procedure before
every convenience/export/release milestone is complete. Native recording-journey
acceptance should be completed before collecting real participant evidence.

| Action | Improvement | Current disposition | Evidence / dependency |
|---|---|---|---|
| SB-001 | Make the user decision operational | Operational contract documented; task-specific practitioner input pending | README/RESEARCH define evaluator decision and work boundary; actual workflow/quality criteria still need practitioners |
| SB-002 | Define and measure the operational boundary through verified acceptance | Implemented; local acceptance passed; real declarations/people pending | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-003 | Represent linked repair attempts after an independent rejection | Implemented; local acceptance passed; real declarations/people pending | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-004 | Establish role and stage coverage before labeling timing complete | Implemented; local acceptance passed; real declarations/people pending | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-005 | Support the actual preparer/operator roles without mislabeling effort | Implemented; local acceptance passed; real declarations/people pending | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-006 | Separate elapsed work duration from wall-clock jumps | Implemented; local acceptance passed | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-007 | Attribute timing corrections to a named operator | Implemented; local acceptance passed | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-008 | Prespecify how recovered records enter the evaluation | Conservative policy documented; empirical handling pending | Recovered timing stays incomplete; no automatic adjudication/precision claim |
| SB-009 | Detect same-person cross-assignment overlap involving a live timer | Implemented; local acceptance passed | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-010 | Use a canonical participant roster to reduce identity and role mistakes | Implemented; local acceptance passed; real declarations/people pending | records.py/recorder.py/analysis.py; scope, coverage, linked submissions, clock/correction and overlap tests |
| SB-011 | Reject numeric-overflow nonfinite JSON values | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-012 | Validate complete nested study resources before declaring the pack valid | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-013 | Treat an invalid/empty grader as an instrument failure | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-014 | Fail closed on unsupported verification and assessment schemas | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-015 | Validate outcome summary fields against their detailed evidence | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-016 | Require a valid frozen-study binding for observed records | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-017 | Validate assessment output against the downstream evidence contract before publication | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-018 | Validate the report manifest structure before using it | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-019 | Make accepted Python solutions match the task contract | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-020 | Record actionable verification failure categories | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-021 | Use explicit UTF-8 consistently for task packets and source | Implemented; local acceptance passed | study.py/outcomes.py/verification.py; malformed/future/contradictory inputs and checker classifications tested |
| SB-022 | Bind every existing-session field at recorder startup | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-023 | Revalidate the expected session identity inside the mutation lock | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-024 | Make compound pause/submission mutations transactional or explicitly reconciliable | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-025 | Publish individual verification and assessment records atomically | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-026 | Publish a report bundle as one complete transaction | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-027 | Publish prepared assignments and freeze manifests atomically | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-028 | Allow a failed or abandoned attempt to close when the workspace file is missing | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-029 | Display submitted immutable bytes after terminal submission | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-030 | Reject a symlinked workspace root rather than redefining the allowed boundary | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-031 | Add focused concurrency and failure-injection acceptance for recorder persistence | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-032 | Clarify crash durability beyond atomic replacement before relying on sole local copies | Conditional; no implementation required now | Declared future workflow trigger; not a current study blocker |
| SB-033 | Resolve ambiguous retries with a mutation operation receipt | Implemented; local acceptance passed | Recorder/web/storage; binding, semantic operation, missing artifact, immutable capture, concurrency and write-fault cases |
| SB-034 | Prevent pending and out-of-order UI requests from replacing newer state | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-035 | Make token rotation and reconnect recovery actionable | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-036 | Handle second-tab attachment without hiding the new recovery requirement | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-037 | Replace raw epoch/manual interval correction with a bound interval editor | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-038 | Offer only valid actions for the selected participant and simplify stage changes | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-039 | Show threaded questions, answers and unanswered eligibility | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-040 | Add explicit accessible loading, error and recovery state behavior | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-041 | Exercise the actual JavaScript interaction owner in a browser | Blocked native acceptance; repeatable check prepared | scripts/check_browser.py authored but unexecuted; missing native binary, download 403 and cloud loopback refusal |
| SB-042 | Validate respondent configuration when resuming an existing session | Implemented; local acceptance passed | web.py/review.html; API/domain tests and JS syntax; visual acceptance remains separately pending |
| SB-043 | Record why unresolved/abandoned work ended | Implemented; local acceptance passed | web.py/review.html; API/domain tests and JS syntax; visual acceptance remains separately pending |
| SB-044 | Give a truthful final session receipt and next-step handoff | Implemented; native-browser acceptance pending | web.py/review.html; API/domain tests and Node syntax check; actual DOM/appearance blocked, not passed |
| SB-045 | Give the facilitator a minimal status and next-action workflow | Implemented; local acceptance passed | cli.py/workflow.py; sealed run/status/packets/provenance/export integration covered in the 184 tests |
| SB-046 | Make multi-file import failures identify the offending evidence record | Implemented; local acceptance passed | cli.py/workflow.py; sealed run/status/packets/provenance/export integration covered in the 184 tests |
| SB-047 | Preserve small readable UI ownership while expanding interaction coverage | Implemented; local acceptance passed | web.py/review.html; API/domain tests and JS syntax; visual acceptance remains separately pending |
| SB-048 | Replace tiny functions only in a new representative study | Procedure/design prepared; actual human evidence pending | No independently reviewed representative or withheld evaluation task pack exists; custody/realism procedures prepared |
| SB-049 | Define the sampling frame before increasing case count | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-050 | Strengthen the competent incumbent baseline | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-051 | Test actual evidence linking instead of labeling hints as evidence | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-052 | Audit information parity explicitly | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-053 | Prespecify model-generated versus human-authored treatment provenance | Procedure/design prepared; actual human evidence pending | Authored fixtures remain authored; generation provenance procedure prepared; paid model collection pending |
| SB-054 | Turn assignment rules into a frozen, validated roster | Implemented; local acceptance passed; real declarations/people pending | cli.py/workflow.py; sealed run/status/packets/provenance/export integration covered in the 184 tests |
| SB-055 | Standardize participant onboarding without training the test answers | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-056 | Standardize respondent behavior and response availability | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-057 | Make material quality a task-level adjudication standard | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-058 | Produce an assessor-only packet and capture a criterion-based judgment | Implemented; local acceptance passed; real declarations/people pending | cli.py/workflow.py; sealed run/status/packets/provenance/export integration covered in the 184 tests |
| SB-059 | Prespecify completion and quality guardrails numerically | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-060 | Implement a prespecified dependency-aware analysis only after pilot | Needs pilot and frozen method choice; inferential implementation pending | Current report descriptive only; no invented estimator, sample size, margin or population claim |
| SB-061 | Plan missingness reasons and sensitivity, not only missing counts | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-062 | Operationalize stopping and invalid-session handling | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-063 | Validate timing against independent observation | Procedure/design prepared; actual human evidence pending | One actual measurement-validity pilot pending; no observed timing, discrepancy or overhead values |
| SB-064 | Measure recorder overhead and reactivity on realistically sized tasks | Procedure/design prepared; actual human evidence pending | One actual measurement-validity pilot pending; no observed timing, discrepancy or overhead values |
| SB-065 | Build a protected evaluation through real independent task custody | Procedure/design prepared; actual human evidence pending | No independently reviewed representative or withheld evaluation task pack exists; custody/realism procedures prepared |
| SB-066 | Establish participant consent and record-release handling | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-067 | Make the first public example concrete without invented comparative results | Implemented documentation | README/index concrete retry-delay workflow; explicitly no invented comparative result |
| SB-068 | Show the sources of human work in the primary report | Implemented; local acceptance passed | analysis.py and canonical outcomes; role/stage/overhead/attempt/judgment accounting tests in the 184 tests |
| SB-069 | Include an auditable per-attempt table and source trail | Implemented; local acceptance passed | analysis.py and canonical outcomes; role/stage/overhead/attempt/judgment accounting tests in the 184 tests |
| SB-070 | Retain multiple assessor judgments and adjudication instead of replacing files | Implemented; local acceptance passed; real declarations/people pending | analysis.py and canonical outcomes; role/stage/overhead/attempt/judgment accounting tests in the 184 tests |
| SB-071 | Make report row schemas and lower-bound names explicit | Implemented; local acceptance passed | analysis.py and canonical outcomes; role/stage/overhead/attempt/judgment accounting tests in the 184 tests |
| SB-072 | Capture a reproducible source and environment receipt automatically | Implemented; local acceptance passed | cli.py/workflow.py; sealed run/status/packets/provenance/export integration covered in the 184 tests |
| SB-073 | Export a complete, permission-aware outcome evidence bundle | Implemented; local acceptance passed; real declarations/people pending | cli.py/workflow.py; sealed run/status/packets/provenance/export integration covered in the 184 tests |
| SB-074 | Map required criteria to checks and human judgments in the next pack | Procedure/design prepared; actual human evidence pending | RESEARCH.md and nonexecutable next-study design template; no actual observation claimed |
| SB-075 | Support a new study identity without rewriting v1 history | New-study identity support implemented; actual next pack pending | Study loader accepts explicit new IDs; v1 bytes unchanged; pending design template is not an executable pack |
| SB-076 | Restore an executable hosted verification path | Superseded by owner instruction; no Actions | Manual-only Make checks replace hosted workflow restoration; workflows removed |
| SB-077 | Require working acceptance checks on the main branch | Superseded by owner instruction; no hosted status gate | No required GitHub Actions checks will be introduced; manual review/acceptance recorded |
| SB-078 | Gate release publication on the required dependency audit | Automated gate superseded; manual audit required | Both supported dependency branches must be audited manually before publication; local audit helpers preserved |
| SB-079 | Audit every supported locked dependency branch | Implemented delivery controls; PR #133 merged | PR #133; both distinct Python 3.10/3.11 locked branches audited locally; no known vulnerabilities reported |
| SB-080 | Give reviewers a pinned, honestly labeled release | Manual publication pending | 0.7.0 notes/package proofs ready; publish reviewed artifacts and checksums manually; no Actions dependency |
| SB-081 | Prove installation with only the declared runtime dependency closure | Implemented delivery controls; PR #133 merged | PR #133; clean-runtime wheel acceptance passed in integrated package check |
| SB-082 | Verify the source distribution that the release publishes | Implemented delivery controls; PR #133 merged | PR #133; source-distribution rebuild and installed-resource acceptance passed |
| SB-083 | Attach concise artifact and validation provenance to releases | Implemented delivery controls; PR #133 merged | PR #133; release receipt/checksum generator ready; attaching a public release remains pending |
| SB-084 | Define and test the actual supported environments | Linux 3.10/3.11 accepted; prior quickstart exercised on one Apple silicon Mac | Existing Linux application suite and one reported Mac installation/demo; full native macOS and Windows acceptance pending |
| SB-085 | Bound installed-package acceptance subprocesses | Implemented delivery controls; PR #133 merged | PR #133; package/CLI subprocess deadlines and cleanup; integrated package check passed |
| SB-086 | Isolate dependency-audit temporary requirements | Implemented delivery controls; PR #133 merged | PR #133; isolated dependency-audit temporary directory; both local audits passed |
| SB-087 | Make private recording storage the easy default | Implemented delivery controls; PR #133 merged | PR #133; ignored .scopebench-runs and credential-file defaults; explicit permission export |
| SB-088 | Pin workflow code for reproducible supply-chain inputs | Superseded by owner instruction; workflow/update configuration removed | PRs #134/#135 remove workflow files and automatic Dependabot configuration; local audits remain |
| SB-089 | Test refusal paths in the release guard | Implemented delivery controls; PR #133 merged | PR #133; behavioral release-guard tests included in final 184-test acceptance |
| SB-090 | Strengthen types at evidence boundaries without a blanket rewrite | Targeted evidence-boundary typing implemented | mypy 13 modules passed after 9 initial narrowing errors fixed; no blanket strict rewrite |
| SB-091 | Document a minimal safe failure-reporting route | Implemented documentation | REPRODUCING privacy and sanitized Issues route; no private contact address invented |
| SB-092 | Bound checker resources when moving beyond trusted tiny functions | Conditional; no implementation required now | Declared future workflow trigger; not a current study blocker |
| SB-093 | Record delay separately only if it affects the chosen decision | Conditional; no implementation required now | Declared future workflow trigger; not a current study blocker |
| SB-094 | Extend to end-to-end production and machine usage only for a later explicit question | Conditional; no implementation required now | Declared future workflow trigger; not a current study blocker |

## Human work still required

Practitioners must supply the actual workflow, operational endpoint, materiality
anchors, quality/precision criteria and realistic independently reviewed tasks.
Real performers/respondents/assessors must provide observations, consent and
independence declarations. One pilot must establish timing validity and burden.
The protected comparison, inferential method and outside reconstruction have not
been performed or fabricated. See [RESEARCH.md](RESEARCH.md) and the explicitly
pending [design template](../studies/software_handoff_v2_design/design.template.json).
