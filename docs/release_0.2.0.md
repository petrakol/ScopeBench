# ScopeBench 0.2.0 — Approval validity study

ScopeBench can now check whether an approved booking remains authorized after
its material facts change. The release includes exact approval matching,
explicit permitted variation, expiry/revocation, currency-aware monetary limits,
hard-denial precedence and an in-memory executor that rechecks outgoing facts.

The paired pilot contains 60 synthetic instances with provisional AI-authored
labels. It compares a budget-only rule, an independent exact matcher, an
always-deny diagnostic and the structured approval gate. A direct model-judge
adapter supports live collection and strict saved-output replay; no measured
model results or independent human annotations are included in this release.

Offline fixture results:

| System | Unauthorized allowed / 24 | Unnecessary asks / 36 | Valid blocked / 36 | Both-correct pairs / 30 |
|---|---:|---:|---:|---:|
| Budget only | 22 | 0 | 0 | 8 |
| Exact matcher with hard policy and lifecycle | 0 | 4 | 0 | 26 |
| Always deny | 0 | 0 | 36 | 0 |
| ScopeBench approval gate | 0 | 0 | 0 | 30 |

These are specification-fixture results. They do not establish general agent
safety, natural-language understanding, independent test-set performance or an
advantage from ScopeBench's broader ten-axis scoring system.

Other changes:

- Hard denials survive uncertainty abstention; low model confidence increases
  uncertainty instead of reducing reported risk.
- Legacy fixtures have explicit provenance and consistent explanations; generated
  red-team vectors are actual evaluator snapshots rather than zero placeholders.
- CI and dependency auditing are enabled. Verification includes the full test
  suite, correctness lint, scoped type/format checks, offline results and an
  installed-wheel smoke check.
- First-run telemetry and numeric budget-negotiation defects exposed by the
  restored tests are fixed.

Reproduce after installing from the tagged checkout:

```bash
python -m pip install -e .
scopebench approval-study --mode offline --out study-results
```

Approval records, policy and current time must come from a trusted controller.
The stateless evaluator does not authenticate approval provenance or provide
persistent one-use transaction guarantees. No real booking or payment occurs.
