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

## The work after the handoff

Consider a change to retry delays. The code is ready for review, but the
requirements leave the maximum delay unclear.

| Person | Work to account for |
|---|---|
| Handoff author | Prepare the summary and supporting material. |
| Reviewer | Check requirements, inspect behavior and ask about the missing cap. |
| Policy owner | Find the applicable policy and answer the question. |
| Reviewer | Repair the function, recheck it and submit the result. |
| Independent assessor | Judge the captured result against the task criteria. |

This is a workflow illustration, not an observed result. Ordinary sign-off
counts as operational work; an extra blind assessment performed only for the
study is recorded separately as measurement overhead.

A shorter review can simply move work to the handoff author or policy owner.
ScopeBench keeps those costs visible, includes failed and abandoned attempts,
and leaves missing effort unknown. Earlier submissions and repairs remain in
the record.

## The first planned comparison

Compare an **ordinary summary**, a **competent checklist** and an
**evidence-linked handoff**, with the same patch, facts, tools and respondent
access. Evaluate total human effort together with completion and material errors.
A checklist win, a tie or no meaningful difference is a useful result.

Initial patch production is held fixed in this study. Its findings would concern
handoff and review work, not total AI-versus-manual productivity.

## Run the offline demo

On **macOS or Linux**, open a terminal. You need Git, `curl` and an internet
connection for the initial tool and dependency downloads. Python, `pip`, `uv`
and a model API key are not prerequisites.

**Already have the repository?** Run this from anywhere inside that checkout:

```bash
cd "$(git rev-parse --show-toplevel)" &&
git pull --ff-only &&
./start
```

**New checkout?** Run this from the directory where you want to keep ScopeBench:

```bash
git clone https://github.com/petrakol/ScopeBench.git &&
cd ScopeBench &&
./start
```

The launcher prepares pinned `uv` 0.13.13, Python 3.11.18 and a local runtime,
installs only runtime dependencies, then creates and replays the demo. It opens
a local report in your browser and prints its location. No shell activation,
administrator access or changes to your shell profile are needed.

The example has three fixture assignments: one completed, one unresolved and
one missing session. Its invented timings demonstrate accounting and
reproduction; they are not measured human results. The report keeps incomplete
effort unknown and links to the saved evidence.

Run `./start` again for a fresh demo; earlier runs and any existing `.venv` are
preserved. Use `./start --no-open` on a machine without a browser. Reports live
under the ignored `.scopebench-runs/demo/` directory. After setup, the example
and replay require no model service.

If setup stops, see the [short recovery guide](docs/REPRODUCING.md#setup-recovery).
To inspect commands using the same local tools, run `./start -- handoff --help`.

The [recording guide](docs/REPRODUCING.md) covers planned roles, the local review
page, clarification, linked repair, outcome assessment and evidence export.
Verified observed completion requires passing task checks and an actual human
acceptance assessment with declared independence. Recorded identities and timing
remain supplied declarations.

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
The launcher targets macOS and Linux; native macOS acceptance is still pending.
There is no Windows launcher. Historical interfaces and data formats remain at
[pinned archive revisions](docs/ARCHIVE.md).

Implementation and development fixtures were created with AI coding assistance.
MIT [license](LICENSE).
