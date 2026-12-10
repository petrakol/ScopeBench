# Contributing

Keep changes tied to measuring human work, verifying outcomes or reproducing the
evidence. The [research protocol](docs/RESEARCH.md) defines the intended scope.

## Setup and checks

Start with the [isolated, locked setup in README](README.md#try-the-accounting-example), then run:

```bash
make check
make wheel-check
make audit
```

`make check` is the same lint, format, typing, test and study-validation path used
by CI. CI also runs Python 3.10.22. The wheel check exercises the installed package
outside the checkout. The dependency audit uses the locked runtime requirements.
The wheel's study resources must match the source freeze manifest byte for byte.

Use `make format` for application code. **Do not format or repair frozen study
inputs incidentally.** Candidate patches include deliberate defects and their
exact bytes are checked by the study manifest. A study change requires its own
version and review.

## Records

Keep fixtures separate from observed sessions. Retain all assigned attempts,
including failed, abandoned and missing work, and count preparation and respondent
effort. Add timing corrections with reasons; do not overwrite original events.
Only publish participant records with permission. Never commit credentials.

Reports use fresh output directories. For a repeat demonstration, choose another
directory with `make demo DEMO_OUT=another-demo`. Follow
[reproduction instructions](docs/REPRODUCING.md) to inspect existing evidence.
