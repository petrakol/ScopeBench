# ScopeBench

**Measure the human work behind usable AI output.**

An agent hands over a code change. Someone still checks the requirements, asks
questions, repairs mistakes and decides whether the result can be used.
ScopeBench records that work across the people involved and reports it alongside
verified completion, material errors and missing evidence.

The goal is to help evaluation teams choose a handoff workflow that requires
less total human effort at the required quality.

[Project goal](docs/NORTH_STAR.md) · [Research design](docs/RESEARCH.md) · [Recording guide](docs/REPRODUCING.md)

> **Current stage:** development instrument with authored task packs.
> Human measurement validation and comparative findings remain pending.

## See the work behind a handoff

The offline example starts with a partner API retry function. It passes **19 of
23 checks**. Two defects remain — a request can repeat without a stable ID, and
both kinds of retry delay can exceed the policy limit. Apply either fix, inspect
the changed code and follow the work through review, repair and assessment.

Then compare three hypothetical handoffs. A format that saves the reviewer a
minute can still cost the team more time to prepare. ScopeBench keeps both costs
in view, alongside quality and missing evidence.

For an existing checkout, run this inside the repository.

```bash
git pull --ff-only && ./start
```

For a new checkout, run this once.

```bash
git clone https://github.com/petrakol/ScopeBench.git && cd ScopeBench && ./start
```

| Your next step | Command | Result |
|---|---|---|
| Explore the example | `./start` | Inspect actual saved Python checks, a team rehearsal and an illustrative comparison. The original three-assignment accounting example and offline replay remain available. |
| Try a review | `./start practice` | Continue your saved exercise, look up the policy, change the code and run local checks. |
| Prepare a pilot | `./start plan` | Save a private draft, review the people, stages, permission references and limits, then export a validated plan and its recording command. |
| Record planned work | Use the command from the planner | Time the actual people, save editor changes, capture versions and account for missing work. |
| Verify and assess | `./start finish RECORDING` | Open browser prompts for trusted fixed checks or a separate assessor’s findings. |
| Check recording fidelity | `./start reference REPORT` | Enter the observer’s independent timings, lock the reference to the saved report and inspect discrepancies. |

All experiences run locally without a model API key. First setup on macOS or
Linux needs Git, `curl` and internet access to install the pinned runtime.
`--no-open` prints the address or file path. Keep the terminal open while a local
workspace is running. Use `./start --help` for options and
[the recording guide](docs/REPRODUCING.md) for recovery.

The demonstration uses authored tasks. Its Python checks are real software
results. Its example human timings and workflow comparisons are illustrative.
Actual participant observations and independent judgments belong in a planned
pilot. Paid model collection remains pending.

## Guided practice

`./start practice` opens a local browser workspace and continues your latest
saved personal exercise. Its labeled controls guide policy lookup, review,
checking and repair. An unfinished result remains available to continue. Saving
or finishing shows the result in the workspace.

```bash
./start practice --new
./start practice --resume PATH_TO_EXERCISE
```

Use `--no-open` to open the printed local address yourself. Keep the launcher
terminal open while using the workspace. The terminal interface is available
with `./start practice --terminal`.

## Continue to an assessed result

A recording can include the actual author, reviewer and policy owner, with their
required work stages. Supply a private plan or choose guided planning at startup.
The saved plan stays with the recording when you resume it.

```bash
./start record
./start record --resume PATH_TO_RECORDING
./start finish PATH_TO_RECORDING
```

This default recording is exploratory. `./start plan` prepares the v2 pilot route without manually editing JSON. For planned pilot collection, follow the
[v2 retry-task procedure](docs/PILOT.md) with its filled private plan and actual
observation permissions. The [readiness checklist](docs/READINESS.md) separates
software acceptance from the people and decisions still needed.

The finish command opens ordinary verification and a guided assessor audit in the browser. Use `--terminal` for terminal prompts.
Verification records the operator’s work. An assessor supplies their own findings
against the exact captured code. Each new snapshot keeps the earlier evidence
and opens a readable summary of work, assessment and missing information.
Unfinished audits retain their findings and study-only work. Starting the same
audit again offers its bound draft. A report names its captured time and manifest
digest, so an earlier snapshot stays distinguishable from later work.

The [pilot guide](docs/PILOT.md) provides the new request-retry task pack and
measurement worksheet. Its tasks are authored pilot material awaiting a
practitioner’s review. The [comparison procedure](docs/COMPARISON.md) and
[publication guide](docs/PUBLICATION.md) identify the actual observations and
independent judgments needed for the next milestones.

## The first planned comparison

Compare an **ordinary summary**, a **competent checklist** and an
**evidence-linked handoff**, with the same patch, facts, tools and respondent
access. Evaluate total human effort together with completion and material errors.
A checklist win, a tie or no meaningful difference is a useful result.

Initial patch production is held fixed in this study. Its findings would concern
handoff and review work, not total AI-versus-manual productivity.

## What comes next

The next empirical milestone is a **measurement-validity pilot**: test whether
the recorder captures the work faithfully and whether recording changes or
burdens the task. A protected comparison then needs independently reviewed
realistic tasks, fair handoffs, prespecified quality criteria and actual assessors.

Recording readiness and human dependencies are tracked in the
[implementation status](docs/IMPLEMENTATION_STATUS.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for engineering ownership and manual
verification, and [AGENTS.md](AGENTS.md) for agent instructions.

Manual application acceptance covers Linux with Python 3.10.22 and 3.11.18.
An Apple silicon Mac first run installed the pinned tools, replayed the example
and displayed its report. Full macOS acceptance remains pending. Historical interfaces and data formats remain at
[pinned archive revisions](docs/ARCHIVE.md).

Implementation and development fixtures were created with AI coding assistance.
MIT [license](LICENSE).
