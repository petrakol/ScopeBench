# Contributing

Keep changes tied to measuring human work, verifying outcomes or reproducing the
evidence. The [research protocol](docs/RESEARCH.md) defines the intended scope.

## Setup

Use the [isolated, locked setup in README](README.md#try-the-accounting-example).
Read [AGENTS.md](AGENTS.md) for the engineering rules that apply to changes.

## Select checks by the changed contract

Before running checks, identify the production owner, its callers and the test
owners affected by the change. State the selected commands, the risk they cover
and expected elapsed time. The current suite is small, but a touched filename or
an ordinary PR merge does not by itself require full release acceptance.

| Changed behavior | Test owner and adjacent coverage |
|---|---|
| Record validation, active intervals, recovery, effort and quality accounting | `tests/test_handoff_core.py`; add affected interface cases for persisted sessions or recording controls. |
| Study inputs, participant packets, frozen resource bindings and fixed code checks | `tests/test_handoff_study.py`; add affected interface cases for preparation, verification or assessment. |
| Local HTTP boundary, recording controls, submission, CLI collection and replay | `tests/test_handoff_interface.py`; include core or study cases when their contracts change. |
| Root command dispatch and packaged resources | `tests/test_cli.py`; run the installed-wheel check for packaging, dependencies or entry-point changes. |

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
make audit
```

`make check` remains the complete application and frozen-study acceptance path
used by CI. It runs static checks and the full test suite by default. Choose it
for release acceptance or shared changes whose affected contracts cannot be
bounded, and record that reason before running it. `make check TEST_ARGS="..."`
runs the same static/study checks with only the stated pytest selection; report
it as focused acceptance, not a full-suite pass. CI also checks Python 3.10.22.

Run `make validate-study` for study inputs or their loader. `make wheel-check`
installs outside the checkout and proves packaged resources match the source
freeze manifest. Run `make audit` when dependencies or their lock change and for
release acceptance. Hosted workflow availability is separate from local results;
record blocked checks rather than disabling them to make a PR appear green.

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
Only publish participant records with permission. Never commit credentials.

Reports use fresh output directories. For a repeat demonstration, choose another
directory with `make demo DEMO_OUT=another-demo`. Follow
[reproduction instructions](docs/REPRODUCING.md) to inspect existing evidence.
