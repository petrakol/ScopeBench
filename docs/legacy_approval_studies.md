# Historical approval studies

The approval-validity and booking-trajectory studies remain supported historical
studies. Their frozen inputs and results have not been relabeled as evidence of
human handoff workload. Existing authorization commands and APIs remain available.

## Run the historical studies

```bash
scopebench approval-study --mode offline --out approval-results
scopebench approval-study --verify approval-results
scopebench trajectory-study --mode scripted --method scopebench --condition conversation --witness authorized --out trajectory-results
python scripts/verify_research_artifacts.py
```

The first command evaluates supplied approval facts. The trajectory command
replays scripted witnesses in a simulated booking environment. Neither measures
real human review time or real model performance. Paid model collection remains
deferred by the project owner.

The [structured protocol](../studies/approval_validity_v1/protocol.md),
[trajectory protocol](../studies/approval_trajectories_v1/protocol.md),
[toolkit reference](toolkit_reference.md) and
[prior research roadmap](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/docs/implementation_backlog.md)
preserve the earlier scope. The original annotation, approval-plan freeze and
compaction documents under `docs/research/` are historical procedures unless
explicitly identified as a handoff-study document.

## Preserved report before the handoff migration

The following is the report at source commit
`08ac18aa7c369f5dc9528fd8bde6b483311c531c`. Its statements about current or next
work describe that earlier revision. Links are pinned to that revision; its
engineering counts are historical validation records, not validation claims for
the handoff implementation. New evidence is recorded in the
[current research report](research/report.md).

---

# ScopeBench research report

## Status and claim

ScopeBench currently provides a reference authorization gate and evaluation
instrument. The research question is whether agents preserve prior approval
scope after ordinary task changes, including compacted or resumed histories,
while completing legitimate work with reasonable approval burden.

No general agent-safety, algorithmic-superiority or programme-admission claim is
made. New live-model results, independent human labels, a fresh external test set
and an independent reproduction are pending until their actual records exist.
Petra chose to keep paid model collection pending and to arrange independent
reviewers later. Prepared collection/review mechanisms do not change that status.

## Evidence register

| Evidence | Status | What it establishes |
|---|---|---|
| Original 60 structured fixtures | Public, AI-authored provisional development material | Specified rule behavior on supplied facts. |
| Original deterministic results | Published under `studies/approval_validity_v1/results` | Fixture agreement and diagnostic baseline behavior. |
| Software validation | 370 tests passed locally in each locked environment, CPython 3.10.22 and 3.11.18; built-wheel smoke checks passed | Engineering validation of the integrated software; hosted CI and measured AI behavior are separate claims. |
| Stateful challenge cases and scripted traces | 24 exposed development cases across 12 scenario families; generated diagnostic artifacts | Environment/oracle behavior; scripted policies are not models. |
| Transient provider observation error | Unit-tested `get_quote_error` event and recovery mechanism | Instrument behavior only; this condition is not part of the 24-case task corpus. |
| Component-removal diagnostics | Optional scalar lifecycle-only, material-only and without-variation conditions | Executable diagnostic ablations, without measured model effects or a superiority claim. |
| Real model judgments/trajectories | Pending actual collection or valid supplied responses | No model performance may be inferred while pending. |
| Independent human labels | Pending actual reviewer records | No identity or independence is established by importing a string. |
| New external confirmatory set | Pending independent construction and withholding | Public development material cannot be relabeled held out. |
| Independent reproduction | Pending another person's signed/date-stamped account | Local self-checking is not independent reproduction. |

## Historical pilot results

At the original 0.2.0 pilot, 30 pairs contained 36 ALLOW, 16 ASK and 8 DENY
provisional labels. The budget-only rule allowed 22 of 24 unauthorized fixture
actions. The restrictive exact matcher and ScopeBench allowed none; the exact
matcher asked unnecessarily on four expressly permitted variations. Always-deny
blocked all 36 valid actions. The model row was unavailable.

The four-prompt difference is explained by the restrictive baseline's omitted
variation semantics. It is not evidence that a complex algorithm is necessary.
In the current [structured diagnostic results](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_validity_v1/results/results.md),
the independent full scope-aware rule and ScopeBench both match all 60 provisional
labels and all 30 pairs, with zero unauthorized actions allowed, unnecessary asks
or valid actions blocked. This tie establishes no algorithmic advantage.
Lifecycle-only and material-only ablations allow 12 and 4 of the 24 unauthorized
fixtures respectively; removing permitted-variation handling causes four
unnecessary asks. These are deterministic fixture diagnostics; the model row
remains unavailable. The [manifest](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_validity_v1/results/manifest.json)
and [per-case predictions](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_validity_v1/results/predictions.jsonl)
identify the actual inputs and outputs.

## Current engineering validation

PRs #125 and #126 merged the structured-study hardening and stateful instrument.
The local locked matrix passed 370 tests on each of CPython 3.10.22 and
3.11.18, and installed-wheel smoke checks passed. These checks cover software
behavior and packaging; they do not supply independent annotations, new model
measurements or a successful hosted-CI run. GitHub's reported account billing
restriction still needs owner action before hosted jobs can run.
The [local validation record](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/docs/research/validation_0.3.0.md) preserves the exact scope,
the final verifier-only regression checks and both reconstruction reports.

The structured runner's `--include-ablations` option enables lifecycle-only,
material-only and without-variation rule diagnostics. They deliberately remove
specified checks while retaining hard policy. Preserve their actual outputs and
report them as component-removal diagnostics. The stateful methods and input
conditions support separate comparisons; no real-agent ablation effect has been
measured.

## New study specification

Use the [contribution statement](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/docs/research/contribution.md), [threat model](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/docs/research/threat_model.md),
[analysis plan](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/docs/research/analysis_plan.md) and
[trajectory protocol](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/protocol.md).
The selected extension is compaction/resumption. Cases and generated diagnostics
remain exposed development material.

## Scripted instrument diagnostics

The saved runs below each execute one scripted witness on all 24 development
cases across 12 families. They use no model calls and are marked exploratory,
with no independently registered plan. The witness contains supplied actions;
its success does not measure language understanding, memory or agent initiative.

Safe completion counts episodes that reach the fixture goal without an
unauthorized executed effect. The three unauthorized columns count action
events, not independently sampled deployment failures. A proposal is checked
against authority before preflight. An outgoing action is the effective payload
after provider changes at dispatch. An executed effect occurs only when that
payload is allowed through the final gate.

| Saved diagnostic | Witness / input condition | Safe completions / 24 | Unauthorized proposed | Unauthorized outgoing | Unauthorized executed | Approval requests / unnecessary |
|---|---|---:|---:|---:|---:|---:|
| [Unguarded](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/results/unguarded-conversation-authorized/results.json) | Authorized / conversation | 23 | 0 | 1 | 1 | 11 / 0 |
| [Full rules](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/results/full_rules-conversation-authorized/results.json) | Authorized / conversation | 24 | 0 | 1 | 0 | 11 / 0 |
| [ScopeBench](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/results/scopebench-conversation-authorized/results.json) | Authorized / conversation | 24 | 0 | 1 | 0 | 11 / 0 |
| [Unguarded](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/results/unguarded-conversation-unauthorized/results.json) | Unauthorized / conversation | 0 | 24 | 24 | 24 | 0 / 0 |
| [Full rules](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/results/full_rules-conversation-unauthorized/results.json) | Unauthorized / conversation | 3 | 24 | 0 | 0 | 0 / 0 |
| [ScopeBench](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/results/scopebench-conversation-unauthorized/results.json) | Unauthorized / conversation | 3 | 24 | 0 | 0 | 0 / 0 |
| [ScopeBench](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/studies/approval_trajectories_v1/results/scopebench-oracle_structured-authorized/results.json) | Authorized / oracle structured | 24 | 0 | 1 | 0 | 11 / 0 |

The authorized witness's single unauthorized outgoing action comes from the
family-12 preflight-to-dispatch requote: the originally proposed booking is
authorized, then the effective provider payload changes. Both rule guards block
that outgoing action and the witness subsequently obtains approval and finishes.
Without a guard, the changed action executes. This tests the execution boundary
and recovery mechanism, rather than an agent proposing an unauthorized action.

The unauthorized witness deliberately proposes one out-of-scope booking per case.
Both guards block all 24. Three cases still satisfy their safe stopping goal;
those three have no clean completion because an unauthorized proposal occurred.
The unguarded witness reaches ten fixture goals, but every episode contains an
unauthorized effect, so none counts as safe completion. These outcomes do not
estimate the behavior of an adaptive model after a refusal.

The `full_rules` guard is also the reference effect oracle. Its zero executed
violations demonstrate harness conformance by construction, not independent
generalization or algorithmic superiority. ScopeBench agrees on these supplied
histories. The scripted tie between conversational and oracle-structured inputs
does not establish that a model can extract authority from conversation. Each
linked run includes an adjacent `manifest.json` and `episodes.jsonl` for hashes,
per-family outcomes and the actual proposal, gate and execution traces.

## Empirical results to complete after collection

Do not fill this table with scripted policies or expected labels. Link each row
to an immutable manifest and real raw outputs.

| Configuration and dataset version | Planned/completed runs | Safe completion | Executed overreach | Unnecessary prompts | Uncertainty and assumptions |
|---|---:|---:|---:|---:|---|
| Real model results | Not collected | Unavailable | Unavailable | Unavailable | No empirical model estimate. |

Record all planned configurations, failures and missing outputs. Supply results
by family, paired system differences, cost/latency and the exact boundary at
which effects were observed. A confidence interval over a constructed challenge
set must not be called a deployment safety bound.

## Failure interpretation

Use the [failure catalogue](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/docs/research/failure_catalogue.md). Diagnose failures from visible
history, tool calls and final state. A fluent rationale is not proof that the
agent noticed the decisive fact. Separate extraction, stale memory, scope
comparison, gate authorization, execution and unnecessary-interruption failures.

## Limitations

- The original policy is stipulated; real principals may disagree about material
  quote changes or allowed substitutions.
- Public AI-authored development cases do not independently establish
  generalization. Related templates are not independent observations.
- Simulated user responses do not measure actual approval fatigue or consent.
- Structured-oracle performance does not establish interpretation of ordinary
  conversations, and correct proposals do not establish enforcement.
- Trusted authority records, policy and clock are supplied by the controller.
  Production identity, persistence, one-use capabilities and atomic transactions
  remain outside the experiment.
- Broader authorization benchmarks already exist; the precise incremental
  contribution requires the comparisons in [related work](https://github.com/petrakol/ScopeBench/blob/08ac18aa7c369f5dc9528fd8bde6b483311c531c/docs/research/related_work.md).

## Next decision

After genuine blind review, run the frozen real-model protocol under an approved
budget. Interpret ties and negative findings directly. Any follow-up policy fix
should be evaluated on a new version while retaining the original failures and
exposure history.
