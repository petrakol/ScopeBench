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

The demo and replay run without a model API key. Use Python 3.10+; the locked
setup below selects Python 3.11.18.

```bash
git clone https://github.com/petrakol/ScopeBench.git
cd ScopeBench
python -m venv .venv
. .venv/bin/activate
python -m pip install uv==0.13.13
uv sync --frozen --extra dev --python 3.11.18
uv run --frozen scopebench handoff demo --out .scopebench-runs/demo
uv run --frozen scopebench handoff replay .scopebench-runs/demo
```

Open `.scopebench-runs/demo/report.md` for the readable report and `report.json`
for the underlying accounting. The example contains three fixture assignments:
one completed, one unresolved and one missing session. Its invented timings
demonstrate accounting and reproduction; they are not comparative evidence.
Choose a fresh output directory for another run.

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

Manual acceptance covers Linux with Python 3.10.22 and 3.11.18. Windows/macOS
compatibility is unverified. Historical interfaces and data formats remain at
[pinned archive revisions](docs/ARCHIVE.md).

Implementation and development fixtures were created with AI coding assistance.
MIT [license](LICENSE).
