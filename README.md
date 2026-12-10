# ScopeBench

**Measure the human work needed to turn an AI agent's output into a verified, usable result.**

ScopeBench records checking, clarification and repair, then reports that effort
alongside completion, material errors and missing evidence. The current release
is a small research instrument: **five tiny Python-function fixtures, with no
observed human study or measured model results yet**.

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
uv run --frozen scopebench handoff demo --out handoff-demo
uv run --frozen scopebench handoff replay handoff-demo
```

On Windows, use `.venv\Scripts\activate` for activation. Open
`handoff-demo/report.md` to inspect the result. Choose a fresh output directory
for another run.

The demo contains one handoff condition and three fixture assignments: one
completed, one unresolved and one missing session. It exercises accounting and
replay; its invented timings and outcomes are **not a policy comparison**.
Missing effort stays unknown, and work on the unresolved attempt still counts.

## Record a real session

Prepare a development task and start the local recorder:

```bash
uv run --frozen scopebench handoff prepare --case clamp_correct --condition ordinary --participant REVIEWER --out work-dir
uv run --frozen scopebench handoff review --assignment work-dir/assignment.json
```

Work in your normal editor on `work-dir/workspace/solution.py`. The review page
records active work, pauses, clarification and the submitted artifact. Submission
alone does not establish correctness: fixed checks and a separate human
assessment determine the verified outcome.

[Reproduction and recording guide](docs/REPRODUCING.md) covers the complete
verify, assess, report and replay sequence, including respondent work and missing
sessions. [Research design](docs/RESEARCH.md) explains the question, prior work
and evidence needed next. The [frozen study protocol](studies/software_handoff_v1/protocol.md)
defines the development task boundary.

## What the instrument protects

- Count every assigned attempt, including failures, abandonment and missing sessions.
- Include preparation, recipient and respondent effort; separate study-only overhead.
- Keep fixture records separate from observed records and unknown timing separate from zero.
- Bind the submitted artifact, automated checks and assessor judgment to the same task.
- Report material errors and assessment completeness alongside effort.

The first experiment holds patch production fixed. It cannot establish total
AI-versus-manual productivity. Actual reviewer sessions, independent assessment
and a protected evaluation remain to be collected; no workload saving or
world-first claim is made. Implementation and development fixtures were created
with AI coding assistance.

For engineering checks, see [CONTRIBUTING.md](CONTRIBUTING.md). Earlier interfaces
and report formats are available at [pinned archive revisions](docs/ARCHIVE.md).
MIT [license](LICENSE).
