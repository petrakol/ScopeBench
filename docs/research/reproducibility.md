# Independent reproduction procedure

Status: procedure prepared; no independent reproducer is claimed. Another person
must actually run it and supply observations before that evidence changes.
Replaying records reproduces analysis, not a second person's performance.

## Identify the evidence

1. Record the full public source SHA/release and the study/condition versions.
2. Record Python, operating system, dependency versions and exact commands.
3. Check task, artifact, assignment, condition and saved-input hashes. Do not
   substitute newer acceptance criteria or silently edit a session.
4. Identify every record as fixture or observed and development or evaluation.
   A signed declaration is not authentication of a person's identity.

## Clean installation and offline demonstration

From a clean checkout of the chosen revision, choose a fresh output directory:

```bash
python -m pip install uv==0.13.13
uv sync --frozen --extra dev --python 3.11.18
uv run --frozen --extra dev python -m pytest -q
uv run --frozen scopebench handoff demo --out handoff-demo
uv run --frozen scopebench handoff replay handoff-demo
```

The demo requires no model API key or network request. Inspect `report.json`,
`report.md`, `manifest.json` and the saved input records. Its fixture timings
exercise effort accounting; they do not establish human workload or savings.
The replay command checks the saved hashes and reconstructs the report offline.
Compare record-level effort, outcome binding, missingness and the aggregate table,
not only one summary number. Keep fixture and observed reports separate.

The checked-in `uv.lock` pins compatible dependencies. Record the actual runtime;
do not silently resolve a different dependency set and call it the same run.

## Reconstruct an observed comparison

Use the source revision's `scopebench handoff report --help` and supplied saved
records. Run:

```bash
scopebench handoff report --assignments roster.json --sessions sessions-dir --verifications checks-dir --out reconstructed-report
```

Check that the frozen roster retains absent sessions and that timing and outcome
coverage are visible. Count all attempt effort, including failures, respondents
and condition preparation. Check unknown timing and assessment are not zeros.
Compare semantic report fields and saved-input hashes; a new run manifest may
contain a different creation timestamp or location.

If outcome checks must be rerun, inspect and trust the submitted artifact first:

```bash
scopebench handoff verify --assignment work-dir/assignment.json --session work-dir/session.json --assessor ASSESSOR --allow-code-execution --out verification.json
```

The explicit flag permits submitted Python execution. This verifier is not a
security sandbox; use appropriate isolation for untrusted code. Automated checks
cover the declared specification. An observed verified completion also requires
an actual human assessment supplied through `scopebench handoff assess`; that
command records a judgment and does not create one. Preserve the original actual
assessment rather than generating a new judgment during replay. Preserve the
assessor and independence declarations without
presenting them as authenticated facts.

No new participant session, model request or paid collection is needed to
reproduce a valid saved report. Missing records must not be filled by a heuristic
or plausible-looking example. Actual observed sessions and independent evaluation
remain pending until the human evidence exists.

## Historical studies

The original approval studies still have a separate deterministic verifier:

```bash
python scripts/verify_research_artifacts.py
```

Its pass establishes artifact consistency for those studies, not new workload
evidence. See [historical studies](../legacy_approval_studies.md) for commands and
the preserved report. Approval-specific plan-freeze and annotation procedures
remain historical procedures, not the human-handoff protocol.

## Independent reproduction record

Supply actual values, not placeholders reported as completed evidence:

| Field | Value to supply |
|---|---|
| Reproducer identity or agreed public pseudonym | Pending |
| Date and whether independent of implementation | Pending |
| Source SHA/release and study versions | Pending |
| Environment/dependency record | Pending |
| Commands and saved-input hashes | Pending |
| Reconstructed report and verification evidence | Pending |
| Differences, exclusions or execution failures | Pending |
| Inspection of successful, failed and missing cases | Pending |
| Permission to publish the record/identity | Pending |

Matching hashes establish consistency. They do not authenticate model provenance,
a human identity, independent sampling or a causal efficiency claim. Retain
mismatches and investigate them instead of editing the account to look successful.
