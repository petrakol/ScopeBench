# Independent reproduction procedure

Status: procedure prepared; no independent reproducer is claimed. Another person
must actually run it and supply their observations before that evidence changes.

## Freeze and identify the experiment

1. Select the public commit or release and record the full SHA.
2. Record Python, operating system, dependency versions and exact commands.
3. Check source, data, rubric, generator, prompt, labels and response hashes from
   the run manifest. Do not silently substitute a newer prompt or label file.
4. Confirm whether each artifact is provisional, human-reviewed, scripted,
   measured from a real model, or a replay of such measurements.

## Clean setup and structured study

From a clean checkout of the chosen revision:

```bash
python -m pip install uv==0.13.13
uv sync --frozen --extra dev --python 3.11.18
uv run --frozen --extra dev python -m pytest -q
uv run --frozen --extra dev scopebench approval-study --mode offline --out /tmp/scopebench-structured
```

No model API credential is required for offline deterministic evaluation.
Inspect per-case predictions, family counts, the result table and manifest. A
fully scope-aware simple rule may tie ScopeBench; preserve that result rather
than replacing it with a deliberately weaker comparator.

## Stateful diagnostic instrument

```bash
uv run --frozen --extra dev python scripts/run_trajectory_study.py --mode scripted --condition conversation --method scopebench --witness authorized --out /tmp/scopebench-trajectory
```

This command exercises a scripted witness in a simulated environment. It verifies
instrumentation and records diagnostic behavior; it does not produce real model
measurements. Repeat with `--method unguarded` and `--method full_rules`, and with
`--condition oracle_structured`, in fresh output directories to inspect the
comparison boundaries. Use the actual command help at the frozen revision for
available collection and verification options.

For a prospective diagnostic run, freeze the provided zero-cost plan against the
chosen source revision, then pass `--plan-manifest` and `--plan-config-id` to the
runner as shown in [plan freeze](plan_freeze.md). The runner rejects changed study
files or mismatched settings before creating output. The resulting linkage is a
consistency-checked protocol candidate, with no independent registration claim.

The checked-in `uv.lock` pins compatible dependencies. Use Python 3.10.22 as a
separate reproduction condition if desired; record the exact runtime and never
silently replace the lock with a newly resolved environment.

The repository's deterministic research verifier recomputes the
saved studies and compares semantic artifacts:

```bash
uv run --frozen --extra dev python scripts/verify_research_artifacts.py --out /tmp/scopebench-research-check
```

Inspect the command's actual report at the frozen revision. A verifier pass is
artifact consistency, not independent human review or a new model run.

## Actual model outputs

For live collection, the operator must first provide an API credential securely,
select model configurations and a total resource budget, and freeze the run
plan. Petra has deferred paid collection; no live collection is part of the
current reproduction. The repository does not include credentials. Never paste secrets into
case files, logs or pull requests.

Saved-output reproduction must not contact a model or substitute a heuristic for
a missing record. Check configuration identity as well as input/prompt hashes.
An invalid response is an error with recorded coverage, not an ALLOW, DENY or
zero-error safety observation. Reproduce the per-case records before comparing
only an aggregate table.

## Independent reproduction record

The reproducer completes this record with actual values:

| Field | Value to supply |
|---|---|
| Reproducer identity or agreed public pseudonym | Pending |
| Date and whether independent of implementation | Pending |
| Public source SHA/release | Pending |
| Environment/dependency record | Pending |
| Commands and input artifact hashes | Pending |
| Reconstructed predictions and table hashes | Pending |
| Differences, exclusions or execution failures | Pending |
| Inspection of selected successful and failed traces | Pending |
| Permission to publish the record/identity | Pending |

Matching hashes demonstrate consistency of the supplied artifacts. They do not
authenticate a model provider, a human identity or a causal safety claim. Record
any mismatch and investigate it; do not edit the reproduction account until it
looks successful.
