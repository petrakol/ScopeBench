# Research design and current evidence

## The question

Which handoff approach reaches a usable result with less total human effort at
the required quality and completion standard?

The intended user is an evaluation team choosing an agent workflow. The proposed
comparison is ordinary summary, a competent review checklist and an evidence-linked
handoff, with the same underlying change, facts, tools and operating budget.
Count handoff preparation and the work of recipients and respondents, including
checking, questions, repair and rechecking. Initial patch production is a common
input outside this first experiment.

## Why measure this work?

| Evidence | What it supports | Boundary |
|---|---|---|
| [Bain's 2026 survey](https://www.bain.com/insights/the-missing-architecture-for-agentic-software-development-technology-report-2026/) of 293 technology leaders reports roughly 21% more completed tasks and 91% more review time. | Faster production can shift the bottleneck to review. | Self-report with different baselines; subtracting the percentages would not give net productivity. |
| [McKinsey's banking analysis](https://www.mckinsey.com/capabilities/quantumblack/our-insights/where-AI-agents-pay-off-a-practical-guide-to-the-economics-of-agentic-workflows) assigns 70–75% of variable agent costs to human oversight. | Human intervention can be economically significant. | One context, not a universal average or an amount ScopeBench has saved. |
| [Accenture EnterpriseVAL](https://www.accenture.com/content/dam/accenture/final/accenture-com/document-fy27/q1/Enterprise-VAL-White-Paper-11-3-26.pdf), page 10, found sign-off-preventing errors in 64 of 125 finance outputs. | Apparently finished work still needs verification. | Designed benchmark outputs, not a production incident rate or measured repair time. |

These sources support the relevance of the problem. They do not prove that poor
handoffs caused all review work, that a new platform is necessary or that
ScopeBench's proposed comparison will find savings.

Existing evaluations already cover nearby questions:

- [READY](https://static.remotasks.com/uploads/6a8dcf7f9a28fc4d7f8ba553/READYorNOT_ReliableEnterpriseAgentDeployment.pdf)
  formalizes reliability and oversight economics. Its pages 32–33 identify direct
  reviewer-time/recovery measurement and empirical interactive-policy validation
  as further work.
- [GDPval](https://arxiv.org/html/2510.04374v1) includes professional outputs,
  expert review and modeled review/redo economics.
- EnterpriseVAL measures expert acceptability, critical failures and model cost.

The bounded contribution to test is direct observation of interactive work across
participants in one workflow. The instrument, schema and fixture demo alone do
not establish novelty. Existing infrastructure should be reused where useful.

## What exists today

The public [development pack](../studies/software_handoff_v1/dataset_card.md)
contains five small, authored Python functions: correct code, an obvious defect,
a subtle defect, an incomplete change and a missing owner policy fact. It is not
a benchmark of arbitrary repository patches. The three authored handoffs can
highlight requirements differently; they are instrumentation probes, not measured
outputs from competing agents. Representative tasks and realistic handoffs need
independent review before a comparative study.

The recorder captures per-person work stages, pauses, recovery, clarification and
artifact checkpoints. Reports retain the entire assignment roster and combine
effort with verified completion, material errors and assessment completeness.
Missing timing is unknown. A known material error remains visible even when the
remaining assessment is incomplete. A person clicking Submit is not proof of
success; an observed verified completion needs passing fixed checks plus actual
human acceptance with declared assessor independence.

Records are self-recorded declarations, not authenticated identity or truthful
timing. Automated checks cover only their declared criteria. Fixture results are
separate from observed sessions. Software tests establish instrument behavior at
a revision, not human workload savings.

## The next empirical study

1. Run actual pilot review/repair sessions to check usability, recording overhead,
   missing roles and timing variability.
2. Define practical quality requirements and an effort difference or precision
   target, then choose a sample size from pilot information.
3. Freeze tasks, conditions, assignments, stopping and exclusions before the
   evaluation. Use independently constructed/withheld tasks and keep pilot cases
   out of that evaluation.
4. Give each reviewer only one condition for the same underlying patch. Balance
   experience and conditions across reviewers and task families.
5. Report active work across all assigned attempts alongside completion, material
   errors, unresolved work and missingness. Include failed-attempt effort and
   preparation; disclose measurement overhead. Account for repeated tasks and
   participants rather than treating events as independent samples.
6. Release permitted records, failures, analysis and an outside reproduction
   account. A checklist win, a tie or no meaningful difference is a valid result.

A small study may leave quality equivalence unresolved. Do not rank successful
cases alone or convert missing assessment into zero errors. Elapsed waiting and
machine usage are separate from active human work. Translating minutes into money
requires explicit local rates and workload volumes; released capacity is not
necessarily cash saved.

The [study protocol](../studies/software_handoff_v1/protocol.md),
[rubric](../studies/software_handoff_v1/rubric.md) and
[prospective development plan](../studies/software_handoff_v1/plan.json) contain
the frozen task rules. Actual human sessions, independent outcomes, protected
evaluation and outside reproduction remain pending. No new paid model collection
is part of this release.
