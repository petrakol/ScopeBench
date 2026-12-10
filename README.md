# ScopeBench

**How much human work does an AI agent leave behind before a task is actually done?**

ScopeBench measures the checking, clarification and repair needed to turn an
agent's work into a **verified, usable outcome**. It helps evaluation teams
compare workflows by human effort and final quality together.

The first study is a software-change review handoff: a maintainer receives a
patch, checks it, asks questions and repairs it. ScopeBench records the work and
binds the submitted artifact to separate outcome verification.

Start with the [north star](docs/research/north_star.md),
[research guide](docs/research/README.md),
[current evidence](docs/research/report.md), or
[implementation and evidence gates](docs/implementation_backlog.md).

## The comparison

| Handoff | Reviewer experience |
|---|---|
| Ordinary summary | The usual completion summary and source facts |
| Competent checklist | A standard review checklist and existing verification tools |
| Evidence-linked | Claims connected to evidence, with focused clarification |

The underlying patch, facts and tools stay the same. We count preparation,
recipient work, respondent effort and repair. A shorter review is useful only
if the result meets the predeclared quality and completion requirements.

The first experiment isolates handoff effects. It does not measure total
AI-versus-manual productivity because initial patch production is fixed.

## Try the instrument

Python **3.10+**. From a fresh checkout:

```bash
git clone https://github.com/petrakol/ScopeBench.git
cd ScopeBench
python -m pip install -e .
scopebench handoff demo --out handoff-demo
scopebench handoff replay handoff-demo
```

The demo needs no API key or model request. It creates a fixture-only comparison
report, saved inputs and a manifest in a new output directory. Its illustrative
timings are not observations of people or measurements of agent performance.
Choose a fresh output directory to preserve previous runs.

For locked development dependencies:

```bash
python -m pip install uv==0.13.13
uv sync --frozen --extra dev --python 3.11.18
uv run --frozen scopebench handoff --help
```

## Record actual work

Prepare one development task, then open its assignment:

```bash
scopebench handoff prepare --case clamp_correct --condition ordinary --participant REVIEWER --out work-dir
scopebench handoff review --assignment work-dir/assignment.json --respondent OWNER
```

The local review page provides Start, Pause, clarification and submission.
Work in your normal editor. Record each person's active work, including any
respondent. Elapsed time is separate; unrecorded waiting remains unknown and is
not inferred by subtracting summed work from elapsed time. Restarting with an active timer requires explicit recovery
instead of silently counting downtime. The task files are development material,
not an untouched test set.

Outcome verification is separate from the participant's Submit action:

```bash
scopebench handoff verify --assignment work-dir/assignment.json --session work-dir/session.json --assessor ASSESSOR --allow-code-execution --out checks-dir/automated.json
scopebench handoff assess --help
scopebench handoff report --assignments work-dir/assignment.json --sessions work-dir/session.json --verifications checks-dir --out handoff-report
```

Verification executes the submitted Python artifact and requires explicit
`--allow-code-execution`. Only run code you trust in an appropriately isolated
environment. The local verifier is not a security sandbox. An assessor's identity
or `--independent` declaration is a supplied claim, not authenticated independence.
Use `assess` to record an actual assessor's acceptance/rejection, material errors
and rationale; do not generate that judgment from the automatic check result.
Put verification and assessment records in `checks-dir` for the report. An
automatic pass alone is not independent professional acceptance. For multiple
attempts, supply the frozen roster rather than dropping absent sessions. The
report keeps missing sessions visible.
See command help and the [study protocol](studies/software_handoff_v1/protocol.md).

## Evidence status

The software and development fixtures are an instrument. **No real human
workload saving, independent held-out comparison or measured model result is
claimed.** Real reviewers must perform review and repair tasks; a human assigning
labels or an AI replaying a script cannot supply those observations.

Reports count effort on failed and abandoned attempts. Missing timing is not
zero. Fixture and observed records are kept separate. Verified completion,
material errors and unresolved work accompany the effort totals; time among
successful cases alone is not the ranking metric.

The owner will arrange independent reviewers later and has kept paid model
collection pending. The [human-input register](docs/research/human_input.md)
tracks those dependencies without treating prepared tooling as evidence.

## Development and earlier versions

Version 0.5.0 removes the superseded approval, policy and plan-risk toolkit.
The current package contains the handoff instrument and its study resources.
Old commands and imports are intentionally retired; their last compatible source
and original results remain in the [archive](docs/legacy_approval_studies.md).
The `scopebench handoff …` interface and handoff study paths are retained.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
scopebench handoff validate-study
```

Local validation and hosted CI are separate evidence. Hosted jobs have previously
been blocked before test steps; check the current workflow status before claiming
a successful hosted run. Release automation is not proof of a published release.

MIT [license](LICENSE).
