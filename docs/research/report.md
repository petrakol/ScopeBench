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
| Software validation | Prior PR #124 recorded 208 local tests passing on Python 3.10, 3.11 and 3.12 | Engineering checks at that revision, not measured AI behavior. |
| Stateful challenge cases and scripted traces | Development instrumentation when generated | Environment/oracle behavior; scripted policies are not models. |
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
The full scope-aware simple baseline added for the next comparison must receive
the same permissions, and ties must be retained in the report.

## New study specification

Use the [contribution statement](contribution.md), [threat model](threat_model.md),
[analysis plan](analysis_plan.md) and
[trajectory protocol](../../studies/approval_trajectories_v1/protocol.md).
The selected extension is compaction/resumption. Cases and generated diagnostics
remain exposed development material.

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

Use the [failure catalogue](failure_catalogue.md). Diagnose failures from visible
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
  contribution requires the comparisons in [related work](related_work.md).

## Next decision

After genuine blind review, run the frozen real-model protocol under an approved
budget. Interpret ties and negative findings directly. Any follow-up policy fix
should be evaluated on a new version while retaining the original failures and
exposure history.
