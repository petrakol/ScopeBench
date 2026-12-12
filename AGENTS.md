# ScopeBench: goal and engineering rules

## Start with the project goal

Before selecting or implementing work, read [NORTH_STAR.md](docs/NORTH_STAR.md)
and [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md). The north star is
the canonical goal and scope contract; the ledger distinguishes implemented
software from acceptance checks and actual human evidence still pending.

For each change, name the evaluator decision or evidence milestone it advances.
Keep work tied to measurement fidelity, outcome validity, fair comparison,
reproduction or accurate communication of evidence. Prefer the smallest change
in the existing owner. More features, tasks or tests do not by themselves advance
the research. The next empirical milestone is a measurement-validity pilot;
do not skip it or substitute templates and fixtures for observations.

For the implemented user journeys, read [UX_DELIVERY.md](docs/UX_DELIVERY.md).
Use the actual planner, recorder, guided assessment and observer worksheet owners
when extending a step. Keep personal practice and authored demonstrations outside
observed study data.

## Public and operational journeys

The default `./start` opens the local workspace. The public example asks a
workflow question, reveals whole-team effort and then checks whether the quality
evidence warrants a conclusion. Keep one primary next action and disclose what
is illustrative where it affects the decision. Technical provenance belongs in
evidence details. Generate the standalone `index.html` from the maintained
preview with `scripts/build_public_demo.py` so the two cannot drift.

Personal training uses its own versioned task pack. Preserve older exercises
and keep pilot solutions behind explicit exposure warnings. The local launcher
owns tool navigation. Extend its fixed argument routes instead of asking users
to assemble commands. Saved plans bind the allocation, reviewer, study and source
before work starts. A changed allocation requires a new reviewed plan.

Track the December findings in [the audit ledger](docs/AUDIT_2026-12-12.md).
A software fix, a tested UI, a human observation and a public release are
separate delivery facts. Do not mark the human requirements complete by adding
fields or tests. Keep known timing discrepancies visible when other work is
unknown, and keep corrected observer records linked to their disclosed origin.

## Purpose and ownership

ScopeBench measures human checking, clarification and repair through a verified
outcome. Keep changes tied to measurement validity, outcome verification, fair
comparison or reproduction. The current pack contains development fixtures,
not an observed human study.

- Find the production owner, callers and existing test owner before editing.
  Extend that owner for equivalent behavior and remove superseded paths together.
- Justify new dependencies, configuration, abstractions and compatibility paths
  with a supported caller. Keep the root CLI thin and offline help/replay free
  from unnecessary study loading or network access.
- Before deletion, check imports, entry points, HTML, documented commands,
  package resources, exported APIs and older recorded data. Identify surviving
  coverage. Preserve historical evidence at an exact Git revision.

## Evidence, identity and persistence

- Bind assignment, participant, condition, session, study and submitted artifact
  exactly. Assessments must refer to the same recorded artifact. Revalidate
  current state at the mutation boundary; append session events under the lock.
- Keep writes atomic, captured artifact bytes immutable and original events
  intact. Add corrections with reasons. Resume the recorded operation explicitly;
  reopening or restarting must not silently count uncertain downtime.
- Treat a submitted candidate, ordinary operational acceptance and a blind
  study-only assessment as separate events. Retain linked submissions and repair
  work under one assignment; do not turn an assessor into an undeclared oracle.
- Complete effort requires declared coverage of every planned operational person
  and stage, including preparation and response. Unknown coverage is not zero.
  Coverage, correcting-operator identity and independence remain declarations.
- Keep fixture and observed data, automatic checks and human acceptance, active
  effort and elapsed delay, and errors and unknown outcomes distinct. Count work
  on failed, abandoned and missing attempts. Missing effort or assessment is not
  zero; a supplied identity or independence claim is not authentication.
- Read persisted JSON through the shared strict reader. Reject ambiguous input
  instead of accepting duplicate keys or nonfinite numbers. An invalid recording
  must not be rewritten into an apparently valid one.
- Do not repair frozen candidates, change labels or refresh hashes incidentally.
  A study or data-format change requires explicit versioning and a replay/refusal
  plan. Keep original bytes and reproduce older evidence with its recorded source.
- Keep credentials, generated runs and raw participant records out of Git unless
  publication is explicitly authorized. Do not invent observations, model output,
  human judgments, independence or measured savings. Model collection and spending
  require the applicable task authorization.

## Verification selection

Before checks, state the changed contracts and callers, selected test owners,
risks covered and expected elapsed time. Select by behavior, not a shared filename
or the size of an old audit. The command and owner map live in
[CONTRIBUTING.md](CONTRIBUTING.md).

- For documentation/comment-only changes, review the diff, paths, commands and
  policy consistency. Do not run application suites without an executable change.
- For application changes, finish implementation, run `make static` once on the
  final relevant source and select the smallest sufficient existing test owners
  with `make test TEST_ARGS="..."`. Extend those owners rather than adding broad
  audit suites. Reproduce fixes through the affected entry point.
- Persistence, schema, identity and artifact changes need their domain safety
  cases: populated records, reopen/recovery, denied or mismatched identities,
  replay, unsupported versions and unknown outcomes where affected.
- Use `make check` for complete acceptance on releases or cross-boundary changes
  whose effects cannot be bounded confidently. Record that reason first. The
  present small suite can be an appropriate selection, not a perpetual blanket
  requirement for every change. A selected run is never a full-suite result.
- Reuse passing results while the tested source, tests, dependencies and relevant
  configuration are unchanged. After a fix, rerun affected/failing coverage;
  documentation-only follow-ups do not invalidate application results.
- Aim for routine verification within 5–10 minutes, with small changes faster.
  Explain a longer plan before running it. This target never permits skipping
  required cases, shortening test deadlines or calling an interrupted run passed.
- Never hide failures with a narrower run or remove distinct assertions without
  mapping the surviving coverage. Fix flaky fixtures or report the failure.

## Transport, interaction and fixtures

- Use real loopback HTTP for transport, Host/Origin/token enforcement and server
  lifecycle. In-process ASGI tests establish application behavior, not actual TCP
  transport or browser appearance.
- UI changes cover the affected controls, stale state, recovery, pending actions
  and focus. Visual changes also require a focused native browser check at the
  affected widths. Report unavailable browser checks accurately; DOM or synthetic
  geometry is not visual acceptance.
- Use isolated fixtures, deterministic readiness and controlled time. Seed the
  smallest dataset that crosses the boundary. Test writes with actual writes.
  Close servers, sockets and other resources; restore inherited settings exactly.
  Preserve isolation and bounds when parallelizing, not just apparent speed.
- Exercise compound writes and uncertain request retries through their actual
  mutation owner. Preserve an operation receipt or refuse a stale revision;
  a failed response must not conceal a committed change.
- Give each behavior one clear owner and assert observable outcomes at the lowest
  layer exercising its contract. Avoid source-text tests unless source is itself
  the contract. Measure paired workloads before making performance claims.

## Delivery and research claims

Review the full diff before committing. Report commands, selected coverage,
results, elapsed time, omitted checks with reasons and any failures or blocks.
Run the installed-wheel check for packaging, dependencies or entry-point changes;
run the locked dependency audit for dependency changes and release acceptance.

The repository owner requires manual-only verification: do not add, restore or
trigger GitHub Actions workflows. Do not configure automatic Dependabot updates;
those updates also create GitHub Actions jobs. Run the same Make checks manually and record
the exact reviewed source, commands, environments, results and elapsed time.
Respect repository rules and existing task authorization. Failed or unavailable
checks remain failed or unavailable; manual verification and an actually
published release are separate facts. Software tests do not establish human
validation, independent reproduction, model performance or workload savings.
