# ScopeBench

**Did AI save your team work, or just move it?**

An AI agent hands over a code change. Someone prepares the handoff, checks it,
asks questions, repairs mistakes and signs off the result. A faster review can
still mean more work for the team.

ScopeBench measures that human work across people, links it to the exact result
and keeps quality failures and missing evidence visible. It helps engineering
and evaluation teams decide which handoff workflow is worth adopting.

[Project goal](docs/NORTH_STAR.md) · [Research design](docs/RESEARCH.md) · [Current evidence](docs/IMPLEMENTATION_STATUS.md)

## See the decision in two minutes

Choose between a checklist and evidence links. Reveal everyone's work, inspect
why passing checks can miss a policy failure, and keep a receipt of your decision.
The example uses illustrative human times and real saved software checks.

**Open [index.html](index.html) from a downloaded checkout for the standalone
example.** It needs a browser and works offline. Its evidence downloads contain
only authored examples.

For the complete local workspace, run this inside an existing checkout.

```sh
git pull --ff-only && ./start
```

For a new checkout, run this once.

```sh
git clone https://github.com/petrakol/ScopeBench.git && cd ScopeBench && ./start
```

The launcher prepares the pinned runtime and opens your browser. The example's
practice and planning controls open the corresponding tools directly. Your saved
plans, exercises and recorded reviews are available from **Your saved workspace**.
Keep the terminal open while using the workspace.

First setup on macOS or Linux requires Git, `curl` and internet access. You do not
need to install Python or configure a model API key.

## From an example to evidence

| Step | What you do | What you get |
|---|---|---|
| Explore | Make a prediction, count everyone's work, check the evidence | An explanation of what the comparison can and cannot tell you |
| Practice | Review an unrelated personal exercise, submit, inspect and repair | Saved attempts and a personal receipt, separate from a study |
| Plan | Define the people, stages, permission references and measurement limits | An immutable plan bound to the task, format, reviewer and source |
| Record | Open the plan's recording workspace and capture the work and code | Work intervals, coverage declarations and immutable submitted versions |
| Check | Run the disclosed verifier and obtain an actual assessor's findings | Quality evidence attached to the same submission, including failures |
| Validate | Import or enter an independent observer's timings | A diagnostic of timing discrepancies, omissions and recording effort |

Planner and recorder controls continue to the next tool in the browser. The
terminal commands remain available for direct use and recovery.

| Direct route | Command |
|---|---|
| Your local workspace | `./start` |
| Portable offline example | `./start demo` |
| Personal practice | `./start practice` |
| New personal exercise | `./start practice --new` |
| Private pilot plan | `./start plan` |
| Continue a recorded review | `./start record --resume RECORDING` |
| Verification or assessment | `./start finish RECORDING` |
| Independent timing reference | `./start reference REPORT` |
| Readable report | `./start summary REPORT` |

Use `--no-open` to print the local address or saved path. `./start --help` lists
options. Terminal practice and follow-up are available with `--terminal`.
The [recording guide](docs/REPRODUCING.md) explains recovery and evidence export.

## What the evidence means

**Current stage — a development instrument with authored tasks.** The next
empirical milestone is a measurement-validity pilot with actual participants and
an independent timing reference. No workload savings or workflow winner have
been established. Paid model collection remains pending.

The first comparison holds the AI patch constant and varies the handoff format.
It counts preparation, review, questions, answers, repair, rechecking and ordinary
sign-off across the people involved. Study-only assessment and measurement work
are reported separately. Every assigned attempt stays in the account.

A usable outcome requires task checks and an actual human acceptance assessment
bound to the captured submission. The current retry verifier also checks policy
boundaries beyond the original 23 examples. Finite tests cannot establish
exhaustive correctness or real payment safety. Unknown time and missing
assessment remain unknown.

The [pilot guide](docs/PILOT.md), [readiness steps](docs/READINESS.md) and
[comparison design](docs/COMPARISON.md) describe the human work needed before a
comparative result is justified. The [December audit](docs/AUDIT_2026-12-12.md)
tracks all 170 findings and their resolution or remaining evidence requirement.

## Inspect and reproduce

Saved reports contain input snapshots, verification and assessment records,
a manifest of file hashes and a readable summary. Replay checks the evidence and
requires its recorded analysis source.

```sh
.scopebench-tools/runtime/bin/python -m scopebench.cli handoff replay REPORT
```

Private records and credentials belong outside Git. Reports must be deliberately
reviewed before publication. See [reproduction and privacy](docs/REPRODUCING.md).
Both historical study packs retain their original bytes. The current personal
training exercise has its own version.

## Development

Read [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md). Verification is
manual. The repository has no GitHub Actions or automatic dependency updates.

```sh
uv sync --frozen --extra dev --python 3.11.18
make check
make package-check
```

[License](LICENSE) · [Engineering rules](AGENTS.md) · [Implementation status](docs/IMPLEMENTATION_STATUS.md)
