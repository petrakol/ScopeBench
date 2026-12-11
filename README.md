# ScopeBench

**Measure the human work behind usable AI output.**

An agent hands over a code change. Someone still checks the requirements, asks
questions, repairs mistakes and decides whether the result can be used.
ScopeBench records that work across the people involved and reports it alongside
verified completion, material errors and missing evidence.

The goal is to help evaluation teams choose a handoff workflow that requires
less total human effort at the required quality.

[Project goal](docs/NORTH_STAR.md) · [Research design](docs/RESEARCH.md) · [Recording guide](docs/REPRODUCING.md)

> **Current stage:** development instrument with five authored Python-function fixtures.
> No observed human study or measured model results yet.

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
| Try a review yourself | `./start practice` | A guided terminal exercise. Inspect a retry-delay change, consult the supplied policy, choose a repair or leave it unresolved, and see a receipt for your work. |
| Record a session with a participant | `./start record` | A local browser recorder for a pagination review. The participant chooses a pseudonym before recording. On exit, inspect the saved report and follow-up instructions. |

On macOS or Linux, first setup needs Git, `curl` and internet access to install
the pinned tools and dependencies. All three experiences run locally without a
model API key. Use `./start demo --no-open` for terminal output only and
`./start --help` for options. Runs get fresh folders under `.scopebench-runs/`.
[Setup recovery and recording guide](docs/REPRODUCING.md)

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
