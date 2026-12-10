# Implementation status

Disposition of the 94 actions from the 10 December 2026 repository audit.
Software acceptance is separate from measurement validity, a completed human
study, authenticated identity and actual outside reproduction. Paid model
collection remains pending; the 19 public v1 files remain unchanged.

## Verified implementation and remaining acceptance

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
| SB-084 | Define and test the actual supported environments | Linux 3.10/3.11 accepted; other native platforms unverified | 184 tests pass on each Python 3.10.22/3.11.18; Windows/macOS native acceptance not claimed |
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
