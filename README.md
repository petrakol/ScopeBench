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

## Run the offline demo

**Counting only the completion hides half the recorded work in this example.**
In the demo, one review of a small Python change passes its
fixture check after 2 min 20 s of preparation and review. A second review ends
unresolved after another 2 min 20 s. A third has no session. The records account
for **at least 4 min 40 s**. The total is unknown. All three are authored examples
with invented timings. You can inspect the code, handoff and accounting locally.

If you already have the repository, run this from inside your checkout:

```bash
cd "$(git rev-parse --show-toplevel)" && git pull --ff-only && ./start demo
```

For a new checkout:

```bash
git clone https://github.com/petrakol/ScopeBench.git && cd ScopeBench && ./start demo
```

| What would you like to do? | Command | What you get |
|---|---|---|
| See how the accounting works | `./start demo` | A worked example, a readable local report and the evidence to replay it. `./start` opens the same demo. |
| Try a review yourself | `./start practice` | A guided local browser workspace. Continue your saved review, inspect the policy and change, run checks, and compare attempts and recorded effort. |
| Explore the recorder | `./start record` | An exploratory pagination review from the v1 development pack. Choose the actual people and stages; inspect the saved report and follow-up instructions. |
| Prepare a measurement pilot | [Pilot guide](docs/PILOT.md) | The v2 request-retry pack, a private work plan and an actual timing reference. Complete the human decisions before collection. |

On macOS or Linux, first setup needs Git, `curl` and internet access to install
the pinned tools and dependencies. All experiences run locally without a
model API key. Use `./start demo --no-open` for terminal output only and
`./start --help` for options. New runs get fresh folders under `.scopebench-runs/`;
practice continues saved work unless you choose `--new`.
[Setup recovery and recording guide](docs/REPRODUCING.md)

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

This default recording is exploratory. For planned pilot collection, follow the
[v2 retry-task procedure](docs/PILOT.md) with its filled private plan and actual
observation permissions. The [readiness checklist](docs/READINESS.md) separates
software acceptance from the people and decisions still needed.

The finish command offers ordinary verification and a guided assessor audit.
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
