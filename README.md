# ScopeBench

**Measure the human work needed to turn an AI agent's output into a verified, usable result.**

ScopeBench helps an evaluation team compare agent handoff workflows at a defined
quality standard. It records preparation, checking, clarification and repair
across people, then reports that effort alongside verified outcomes and missing
evidence. It is currently a development instrument: **five tiny Python-function
fixtures, with no observed human study or measured model results yet**.

For example, an agent submits a change to retry delays. A reviewer checks the
requirements, asks the policy owner about the cap, repairs the function and
rechecks it. A better handoff might reduce that work, or merely move it to the
handoff author. ScopeBench is designed to expose that difference. This example
describes the workflow; it is not a measured result.

## Try the accounting example

Python 3.10+; the locked example below uses Python 3.11.18. No model API key is
needed. From a new checkout:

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

Open `.scopebench-runs/demo/report.md` to inspect the result. Choose a fresh
output directory for another run. Manual acceptance covers Linux with Python
3.10.22 and 3.11.18; Windows/macOS compatibility is not yet verified. This
repository runs no GitHub Actions; checks are executed manually.

The demo contains one handoff condition and three fixture assignments: one
completed, one unresolved and one missing session. It exercises accounting and
replay; its invented timings and outcomes are **not a policy comparison**.
Missing effort stays unknown, and work on the unresolved attempt still counts.

## Record a real session

Prepare a development task and start the local recorder:

```bash
uv run --frozen scopebench handoff prepare --case clamp_correct --condition ordinary --participant REVIEWER --out .scopebench-runs/work
uv run --frozen scopebench handoff review --assignment .scopebench-runs/work/assignment.json
```

Work in your normal editor on `.scopebench-runs/work/workspace/solution.py`.
The local page records activity and captures submitted bytes. Declare coverage
for the actual people and stages; a closed reviewer timer alone does not establish
complete human effort. Submission alone does not establish correctness.

[Reproduction and recording guide](docs/REPRODUCING.md) covers the complete
verify, assess, report and replay sequence, including respondent work and missing
sessions. [Research design](docs/RESEARCH.md) explains the question, prior work
and evidence needed next. The [frozen study protocol](studies/software_handoff_v1/protocol.md)
defines the original development task boundary. The
[implementation status](docs/IMPLEMENTATION_STATUS.md) distinguishes software
changes, prepared study procedures and evidence still requiring people.

## What the instrument protects

- Count every assigned attempt, including failures, abandonment and missing sessions.
- Include preparation, recipient and respondent effort; separate study-only overhead.
- Retain earlier submissions when ordinary verification requires further repair.
- Keep fixture records separate from observed records and unknown timing separate from zero.
- Bind the submitted artifact, automated checks and assessor judgment to the same task.
- Report material errors and assessment completeness alongside effort.

The first experiment holds patch production fixed. It cannot establish total
AI-versus-manual productivity. Actual reviewer sessions, independent assessment
and a protected evaluation remain to be collected; no workload saving or
world-first claim is made. A checklist win, a tie or no meaningful difference is
a useful finding. Paid model collection remains pending. Implementation and
development fixtures were created with AI coding assistance.

For engineering checks, see [CONTRIBUTING.md](CONTRIBUTING.md). Earlier interfaces
and report formats are available at [pinned archive revisions](docs/ARCHIVE.md).
MIT [license](LICENSE).
