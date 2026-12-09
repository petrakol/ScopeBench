# Local validation record — 0.3.0

This is the implementation assistant's validation record from 9 December 2026,
not an independent reproduction. No real model calls or live transactions were
made. Hosted Actions did not supply these results.

The final source snapshot is
[`9c26d2b22bf67af804c8842c3abdd04703b51e75`](https://github.com/petrakol/ScopeBench/commit/9c26d2b22bf67af804c8842c3abdd04703b51e75).
All 71 local package modules, scripts, `pyproject.toml` and `uv.lock` matched
their GitHub blob hashes at that commit. Reference artifacts are committed after
the source snapshot so their source identifiers refer to an existing commit.
The local checkout was assembled from a separate snapshot, so the structured
manifest truthfully records `local_git_code_dirty: true`; its explicit native
source SHA and checked file hashes identify the executed code.

| Check | Actual result | Scope |
|---|---|---|
| Full locked suite, CPython 3.11.18 | 370 passed; one upstream deprecation warning | Integrated core before final verifier/packaging script fixes. |
| Full locked suite, CPython 3.10.22 | 370 passed; two upstream deprecation warnings | Same integrated core and dependency lock. |
| Verifier regression suite after those fixes | 8 passed on each runtime, including two new regressions | Exploratory runs do not require a plan file; bound plans do require their saved artifact. No claim of a subsequent 372-test full-matrix run. |
| Frozen research reconstruction, both runtimes | Passed; 540 structured records and 7 × 24 scripted episodes per runtime | Includes unavailable model rows as unavailable, not successful decisions. |
| Built wheel and installed CLI checks | Passed on both runtimes after portability fixes | Installed import, structured study/verification, review export and trajectory diagnostic. |
| Source correctness lint, scoped formatting/type checks, lock consistency | Passed | New study modules and repository-wide core correctness rules; legacy full style/type debt remains. |
| Locked runtime dependency audit | No known vulnerabilities found | `pip-audit` with hashed exported runtime requirements; not a guarantee of absence of vulnerabilities. |
| Diagnostic plan freeze, verification and matching run | Passed; zero model calls | Consistency mechanism only, no independently registered empirical protocol. |

The reconstruction reports are preserved as
[Python 3.10](../../studies/validation/v0.3.0/reproduction-py310.json) and
[Python 3.11](../../studies/validation/v0.3.0/reproduction-py311.json).
They identify the source inputs, required comparison coverage and the limited
scope of the verifier. Both dataset freezes were checked without rewriting their
hashes. The [research report](report.md) interprets the actual diagnostic counts.

To repeat the main checks from a fresh checkout:

```bash
python -m pip install uv==0.13.13
uv sync --frozen --extra dev --python 3.11.18
uv run --frozen --extra dev python -m pytest -q
uv run --frozen --extra dev python scripts/verify_research_artifacts.py --out /tmp/scopebench-v030-check
```

Use a fresh output directory and repeat with Python 3.10.22 for the other tested
runtime. The enabled workflows specify the full lint, audit, build and wheel
commands. GitHub reported an account billing lock before hosted jobs could start;
the owner must resolve that operational dependency. The release workflow is
prepared, but no published tag or release is claimed.
