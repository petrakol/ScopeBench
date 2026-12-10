# Contributing to ScopeBench

ScopeBench measures human checking, clarification and repair through a verified
software handoff. Keep changes tied to recording that work, establishing the
outcome, making comparisons fair or reproducing evidence.

## Development setup

Use the committed lock instead of resolving a different environment:

```bash
python -m pip install uv==0.13.13
uv sync --frozen --extra dev --python 3.11.18
```

CI also checks Python 3.10.22. Record the runtime used for collected evidence.

## Quality checks

```bash
make lint
uv run --frozen --extra dev python -m ruff format --check scopebench scripts tests
make typecheck
make test
make validate-study
make wheel-check
make audit
```

The wheel check installs the package outside this checkout, validates the frozen
study, prepares a task, and reproduces an offline fixture report. It also checks
that the retired toolkit and its data have not returned to the package.

`make format` formats application code, scripts and tests. **Do not format,
repair or regenerate frozen study inputs as an incidental cleanup.** Candidate
patches intentionally include defects; their exact bytes are bound by
`freeze_manifest.json`. Changes to study material need an explicit versioned
study change and review, not merely an updated hash.

## Pre-commit

```bash
make precommit-install
make precommit-run
```

Hooks exclude `studies/` so they cannot silently modify frozen candidates or
data. The study validator in CI checks those resources separately.

## Working with records

- Keep fixture and observed sessions separate. A fixture replay is not a human
  measurement.
- Count failed, abandoned and missing attempts; retain preparation and respondent
  work.
- Use a new result directory for each report. Preserve original events and add
  corrections with reasons.
- Keep independent human assessment separate from automatic task checks.
- Never commit credentials or publish participant records without permission.

Run `scopebench handoff --help` for current commands. The
[research guide](docs/research/README.md) describes the protocol, limitations and
human dependencies. The [archive](docs/legacy_approval_studies.md) links to the
retired toolkit at its preserved source revision.
