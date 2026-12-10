# ScopeBench north star

**Help evaluation teams choose an agent handoff workflow by measuring the human
work needed to reach a verified, usable result at the required quality.**

This is the project's decision contract. Read it with the
[current implementation status](IMPLEMENTATION_STATUS.md) before choosing work.
The [research design](RESEARCH.md) owns the detailed protocol and evidence.

## User, decision and contribution

| Question | Project commitment |
|---|---|
| Who uses the result? | An evaluation or engineering team choosing a workflow for a declared class of work. |
| What decision should it support? | Whether one handoff approach is worth adopting given total human effort, usable completion and material errors. |
| What is the starting workflow? | Software review and repair after an agent hands over a fixed code change. |
| What is the contribution to test? | Direct observation of interactive preparation, checking, clarification and repair across people, linked to the exact assessed result. |
| What is the next empirical milestone? | A measurement-validity pilot establishing recording fidelity, missingness and burden. |

ScopeBench is an instrument for comparing workflows. Results determine which
handoff, if any, is worth adopting; no condition is a prescribed winner.

Producing an output can leave substantial checking and repair work for people.
The sources in [RESEARCH.md](RESEARCH.md#why-measure-this-work) support the
importance of measuring that work. They do not establish that ScopeBench's
proposed handoff comparison will reduce it. A useful instrument must expose a
negative or inconclusive result just as clearly as a positive one.

## The first comparison

Compare an ordinary summary, a competent checklist and an evidence-linked
handoff. Hold the underlying patch, authorized facts, tools, operating budget and
respondent access constant. Define the handoff recipes before evaluation; do not
give one condition privileged author or grader knowledge.

Initial patch production is a common input outside this first experiment.
Condition-specific handoff preparation and failed preparation are included.
An end-to-end AI-versus-manual productivity question would require a separately
defined study.

## What must be measured together

| Measure or boundary | Rule |
|---|---|
| Operational human effort | Include preparation, recipient work, ordinary sign-off, questions, answering, repair and rechecking across the actual people involved. |
| Assignment and repair | Keep one assignment in the denominator; retain its submissions and all failed or successful work. |
| Usable outcome | Require passing task checks plus an actual human acceptance assessment with declared assessor independence, bound to the same captured submission. A completion click does not establish correctness. |
| Quality and completion | Report material errors, unresolved/abandoned attempts and assessment coverage alongside effort. |
| Missing work | Keep missing time or assessment unknown. Complete effort requires explicit coverage of every planned operational person and stage. |
| Study-only overhead | Separate extra blind assessment and measurement work from ordinary operational effort. Do not use the blind assessor as an undeclared repair oracle. |
| Trust | Identity, independence, coverage and timing are declarations; software validation does not authenticate them. |

Lower effort is useful only at the declared quality and completion standard.
Do not rank successful cases alone, erase prior failures, charge shared
preparation repeatedly or turn a small pilot into proof of quality equivalence.

## Evidence milestones

| Milestone | Evidence needed to proceed |
|---|---|
| Reliable instrument | Binding, persistence, recovery, coverage and outcome contracts work through their real entry points; the recording journey receives native-browser acceptance. |
| Measurement-validity pilot | Actual participants and a permitted timing reference reveal recording fidelity, omitted work and burden against tolerances chosen before collection. |
| Protected workflow comparison | Independently reviewed realistic tasks, fair conditions, controlled exposure, actual assessors and a frozen analysis with quality/completion guardrails. |
| Inspectable result | All-attempt results, uncertainty, missingness and failures; permitted evidence at an exact source revision; an actual outside reproduction account. |

Software tests establish software behavior. Templates prepare a study.
Neither supplies participant observations, assessor independence or workload
savings. The current public tasks remain authored development fixtures.

## How agents should choose changes

Before implementation, name the evaluator decision or evidence milestone the
change advances and the existing owner it belongs to. Prefer the smallest change
that improves one of:

1. Faithful measurement of human work and missing evidence.
2. Outcome validity and exact evidence bindings.
3. Fair comparison and credible study design.
4. Reproduction, inspection or clear communication of the evidence.

Use the implementation ledger to distinguish a software fix from a human
dependency. A ready template is not a completed study. Feature count, dataset
volume, test count and lines of code are not research success measures.

Keep the first contribution focused on one workflow. Additional domains,
dashboards, hosted services, enterprise identity, general agent frameworks and
leaderboards need an actual evaluator decision that requires them. The archived
approval/booking toolkit is historical material, not the current project goal.
Reuse suitable evaluation infrastructure rather than building adjacent platforms.

If recording distorts the task, repair the instrument before comparison. If a
handoff fails the quality guardrail or offers no meaningful effort advantage,
report that finding. Do not widen the scope to hide it.

## Standing constraints and document ownership

- Paid model collection remains pending. Do not fabricate model outputs, people,
  observations, consent, independence or measured effects.
- Preserve the frozen development pack and historical evidence. New studies or
  formats require explicit versions and replay/refusal boundaries.
- Verification is manual-only. Do not add GitHub Actions or automatic Dependabot
  updates; the latter also create Actions jobs.
- Keep credentials, private identity mappings and participant records out of Git
  unless publication is explicitly authorized.

This file owns the goal, scope and milestone order. [RESEARCH.md](RESEARCH.md)
owns methodological detail; [REPRODUCING.md](REPRODUCING.md) owns operation;
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) owns current progress;
[AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md) own engineering.
Keep those roles distinct and update them together when the agreed direction
changes.
