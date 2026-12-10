# Reproduce and record a handoff

## Install and inspect the fixture example

Use a new checkout and isolated environment. The lock pins the development
packages; record the source revision, Python version and commands with any
published observation.

```bash
git clone https://github.com/petrakol/ScopeBench.git
cd ScopeBench
python -m venv .venv
. .venv/bin/activate
python -m pip install uv==0.13.13
uv sync --frozen --extra dev --python 3.11.18
uv run --frozen scopebench handoff validate-study
uv run --frozen scopebench handoff demo --out handoff-demo
uv run --frozen scopebench handoff replay handoff-demo
```

On Windows, activate with `.venv\Scripts\activate`. Open
`handoff-demo/report.md` and `report.json`. The example has three assignments in
one condition: one fixture completion, one unresolved attempt and one missing
session. Complete total effort is unknown; the recorded effort remains a lower
bound. These invented values demonstrate accounting, not an observed study or a
comparison of policies.

Output directories and assessment files are created once. Use fresh paths for
another run. Replay checks saved inputs and reconstructs the report without an
API key. It reproduces analysis, not a second human performance. Version 0.6.0
uses report/manifest v2; use the [recorded older source](ARCHIVE.md) for v1 reports.

## Record work

Prepare one development assignment:

```bash
uv run --frozen scopebench handoff prepare --case clamp_correct --condition ordinary --participant REVIEWER --out work-dir
uv run --frozen scopebench handoff review --assignment work-dir/assignment.json
```

Keep the terminal running and open the printed local URL. Start a work stage,
edit `work-dir/workspace/solution.py` in your normal editor and terminal, and
pause for unrelated interruptions. The page displays the prepared source; it is
not an editor. Save the file before refreshing, pausing or submitting so the
captured artifact matches the work. Pause every active participant before Submit.
Choose unresolved or abandoned when appropriate; the effort still counts.

For a clarification task, add a separate respondent identity:

```bash
uv run --frozen scopebench handoff prepare --case retry_cap --condition ordinary --participant REVIEWER --out retry-work
uv run --frozen scopebench handoff review --assignment retry-work/assignment.json --respondent OWNER
```

The operator gives the designated respondent the matching entry from
[`respondent_packets.json`](../studies/software_handoff_v1/respondent_packets.json),
keeps grader-only material out of participant instructions, and records the
respondent's answering time under OWNER. The local page records the exchange; it
does not contact the owner or deliver a packet automatically. These public
fixtures are not blind/protected evaluation material. All conditions have the
same respondent access.

Record handoff preparation as preparation, normal checking as verification and
study-only recording/assessment overhead separately. Different people's concurrent
work adds; one person's overlapping work is rejected. Restarting or reopening an
active session requires explicit recovery. Uncertain timing remains incomplete;
corrections retain their reasons rather than deleting the original events.

## Check the submitted result

After the session is submitted, run the fixed task checks:

```bash
uv run --frozen scopebench handoff verify --assignment work-dir/assignment.json --session work-dir/session.json --allow-code-execution --out checks-dir/automated.json
```

This executes the captured submitted Python artifact. Use only code you trust in
an appropriately isolated environment: the fixed verifier is not an OS security
sandbox. An execution or checker error is unknown quality, not proof of a task
defect. Automated checks do not create an independent human judgment.

A separate assessor then examines the actual submitted artifact and task criteria.
If that person genuinely accepts it with no material errors, record their own
judgment and rationale:

```bash
uv run --frozen scopebench handoff assess --assignment work-dir/assignment.json --session work-dir/session.json --assessor ASSESSOR --independent --accepted --material-errors 0 --rationale "Reviewed the submitted function against each task requirement; no material error found." --out checks-dir/human.json
```

Use that command only after the actual assessment. Replace the sample rationale
with the assessor's findings. For rejection use `--rejected`, the actual
`--material-errors` count and a rationale. Use `--independent` only when the
assessor is independent of the operational participants. The software validates
bindings and supplied declarations; it cannot authenticate identity,
independence or truthful judgment.

Captured artifact versions are stored under `work-dir/artifacts/`; verification
and assessment bind to the submitted bytes even if the working file is later
edited. Do not edit the saved session or substitute a new artifact to make a
result pass.

## Generate and reproduce the report

For the single assignment above:

```bash
uv run --frozen scopebench handoff report --assignments work-dir/assignment.json --sessions work-dir/session.json --verifications checks-dir --out handoff-report
uv run --frozen scopebench handoff replay handoff-report
```

For a multi-attempt study, supply the roster fixed before collection, not a list
inferred from successful session files:

```bash
uv run --frozen scopebench handoff report --assignments roster.json --sessions sessions-dir --verifications checks-dir --out study-report
uv run --frozen scopebench handoff replay study-report
```

The [roster template](../studies/software_handoff_v1/assignments.template.json)
is an empty starting structure, not data. Append each prepared assignment before
collection, including those whose sessions may later be missing. Session and
check directories should contain only the intended JSON records; keep participant
packets and other files elsewhere. The report retains missing assignments and
keeps fixture and observed evidence separate.

Inspect assigned attempts, completed/partial assessment, material errors,
incorrect acceptances, unresolved cases and timing coverage together. An absent
assessment is not an error-free result. Complete effort is unknown if time is
missing; do not rank using only successful-task minutes.

Report/manifest v2 records collection provenance and checks the analysis-source
fingerprint when replaying. Use the recorded analysis version if it differs.
Preserve the original actual assessments and participant records during
reproduction; no new model request or human session is needed to reconstruct a
saved report. Publish records only with the participants' permission. Software
checks and clean replay do not establish population effects or independent
human reproduction.

For engineering checks, see [CONTRIBUTING.md](../CONTRIBUTING.md).
