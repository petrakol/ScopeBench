# Research design and current evidence

The [north star](NORTH_STAR.md) defines the user, decision and scope that guide
the repository. This document owns the evidence and methodological detail.

## The question

Which handoff approach reaches a usable result with less total human effort at
the required quality and completion standard?

The intended user is an evaluation team choosing an agent workflow. The proposed
comparison is ordinary summary, a competent review checklist and an evidence-linked
handoff, with the same underlying change, facts, tools and operating budget.
Count handoff preparation and the work of recipients and respondents, including
checking, questions, repair and rechecking. Initial patch production is a common
input outside this first experiment.

The evaluator's decision is whether to adopt a handoff workflow for a declared
class of software-maintenance work. Define that class and its usable endpoint
before recruiting evaluation participants. The instrument is neutral about the
winner: a competent checklist can outperform an evidence-linked handoff.

## The measurement contract

| Work or event | Treatment |
|---|---|
| Condition-specific handoff preparation, including failed preparation/rework | Operational human effort; record the actual author, not the recipient's identity. |
| Recipient review, normal checks/sign-off, clarification, repair and recheck | Operational human effort through the declared final disposition. |
| Policy owner's answering work | Operational human effort under the respondent's own identity, even when concurrent with reviewer work. |
| Common initial patch production | Held fixed and excluded from this first experiment; no total AI-versus-manual productivity claim. |
| Independent blind audit performed only to establish study outcomes | Study-only measurement overhead; record separately from normal operational acceptance. |
| Waiting for an answer or machine | Not inferred from summed human time; unknown unless separately measured for a declared decision. |

A submission captures a candidate and its declared disposition. It is not proof
of correctness or the end of every possible operational workflow. When normal
verification requires more work, explicitly reopen the same assignment, retain
the earlier submission and record the repair/recheck. One assignment stays in
the denominator; all its failed and successful work counts once. Assessments
refer to the exact submission they judged.

Declare the planned people and operational stages before collection. Each
required or actually observed actor/stage needs coverage recorded, explicitly
not applicable with a reason, or unknown. Unknown coverage is not zero. Coverage
and participant identity are supplied declarations, not authenticated truth.
Shared handoff preparation needs a prespecified allocation rule; do not omit it
or repeatedly charge the same work to every recipient.
The simplest pilot records separate preparation for each assignment. If it
instead reuses one prepared packet, retain that single preparation record and
declare its allocation before analysis rather than copying the same interval
into several sessions.

The protocol must say which operational checks participants receive and whether
they may act on their results. A separate blind study assessor is not an unlimited
repair oracle. If the first pilot only measures work through first submission,
name that narrower boundary and do not claim the full resolution cycle.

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

The [next-study design template](../studies/software_handoff_v2_design/design.template.json)
turns these decisions into fillable fields. It is deliberately marked pending,
contains no task sample, numerical threshold or observation, and is not an
executable frozen study or external registration. Keep the public five-function
pack for instrumentation; construct the next pack independently.

## One measurement-validity pilot

The first pilot tests recording fidelity and burden together. It is not two
separate studies and is not an effort-superiority comparison.

1. The facilitator fills the pilot scope, roles, permitted task provenance,
   consent/access/retention terms, timing-reference permission and tolerances
   before sessions. Use pseudonyms; keep the private identity mapping outside
   the public repository. Recruit actual reviewers/respondents; no generated
   participant or independent judgment counts as a person.
2. Train controls on an unrelated practice task. Show Start/Pause, stage changes,
   coverage, questions/answers, artifact capture and explicit reopen/recovery.
   Do not teach the answers to evaluation tasks. Explain that heartbeats are
   checkpoints, not proof of attention or somebody else's work.
3. Use a short facilitator run sheet: confirm assignment and actor/stage roster;
   start before work; capture condition-specific preparation; save editor changes;
   record both sides of questions; pause interruptions; submit/capture; continue
   normal sign-off/repair explicitly; obtain the separate outcome assessment;
   reconcile coverage without inventing time.
4. Cover clean acceptance, defect repair, missing policy information, unresolved
   or abandoned work, external-editor work, concurrent people, a suspended tab,
   restart and a timing correction. Existing fixtures can reveal instrumentation
   faults. Include realistically sized permitted work before judging burden for
   the eventual workflow; five-line tasks can be dominated by recorder overhead.
5. On a consented subset, compare declared intervals with an independent timing
   reference. Collect absolute discrepancies, unrecorded roles/stages, checkpoint
   lag, correction rates, instrument-induced work and participant/facilitator
   feedback. Do not silently treat unrelated computer activity as work or use
   covert activity tracking.
6. Publish the actual pilot validity findings: complete/incomplete coverage,
   timing discrepancies and burden, failure cases and resulting revisions.
   Stop and repair the instrument when the prespecified tolerances fail or the
   workflow is materially distorted. Preserve technical-invalid sessions and
   explain their handling; do not delete operational failures as invalid data.

Recovered timing remains incomplete by default. Before evaluation, prespecify
whether reconstructed intervals are excluded or handled in sensitivity analysis.
Any evidence-backed adjudication must retain the recovery, evidence and decision;
an ordinary timing correction does not itself prove completeness.

## Constructing the protected comparison

- **Sampling:** name the intended maintenance workflow, repository context,
  permitted sources/licenses, task-family inclusion/exclusion rules, difficulty
  mix and clean/defective/clarification-required cases. Obtain an actual
  practitioner's realism review before calling tasks representative.
- **Conditions:** give all arms the same authorized patch, facts, tools, budget
  and respondent access. Use a competent ordinary/checklist baseline. Define an
  evidence link as a resolvable claim-to-artifact/check/requirement locator with
  source/version provenance; freeze the actual recipient packet. Test false,
  stale and incomplete evidence where realistic. Never use privileged grader
  knowledge to create the favored arm's hints.
- **Preparation:** record actual human and tool provenance, failed generation
  and rework. Paid model collection remains pending; authored probes remain
  labeled authored. Future genuine model outputs require saved generation inputs,
  configuration and outputs, not retroactively invented provenance.
- **Allocation:** freeze the full assignment roster, recruitment/experience
  variables, order and randomization recipe where used. A person sees one
  condition per underlying patch. Keep pilot and evaluation tasks separate;
  balance task families and experience without treating repeated events as
  independent people.
- **Assessment:** define materiality and criterion-level anchors with qualified
  assessors. Map every requirement to a fixed check or human judgment; validate
  graders with correct alternatives and meaningful defective variants. Prepare
  assessor-only packets omitting condition/participant details where feasible.
  Calibrate on independent anchors; preserve disagreements, conflicts and the
  prespecified adjudication rule instead of selecting the favorable rating.
- **Analysis:** select practical quality/completion standards and an effort
  difference or precision target using domain judgment and pilot variability.
  Then freeze sample size, stopping, exclusions, planned contrasts, missing-data
  sensitivity and an analysis accounting for reviewer/task-family dependence.
  Report uncertainty, all assigned attempts and quality jointly. Do not invent
  numerical margins merely to fill the template or treat a small pilot as proof
  of quality equivalence.
- **Custody:** independent constructors supply unseen evaluation cases; the
  facilitator distributes only participant material and retains grader/owner/
  assessor materials separately. Record prior exposure, amendments and access
  deviations. Hashing a local bundle establishes consistency, not independent
  custody or preregistration. Any external registration claim needs its actual
  time-stamped reference before evaluation.

## Proceed, stop or narrow the claim

| Milestone | Proceed when | Otherwise |
|---|---|---|
| Recording validity | Prespecified coverage, timing and burden tolerances are met. | Repair and repeat affected pilot observations; publish the limitation. |
| Protected evaluation | Tasks, conditions, roster, criteria and analysis are fixed before collection; independence/access procedures are real. | Keep the material labeled development/pilot and do not tune on evaluation outcomes. |
| Workflow recommendation | Both the practical-effort criterion and quality/completion guardrails are supported for the declared population. | Report tie, worse, inconclusive or unestablished quality; do not rank successful cases alone. |
| Expansion | An actual evaluator needs another domain/integration/end-to-end question. | Keep the instrument small and address unresolved measurement faults first. |

The [implementation ledger](IMPLEMENTATION_STATUS.md) separates software work
from these human milestones. Practitioner thresholds, real task constructors,
actual sessions/consent, independent assessors and outside reproduction remain
human dependencies. An export command or a clean local replay does not complete
those milestones. No new paid model collection is authorized by this protocol.
Repository verification is manual-only at the owner's request. Local acceptance
receipts support the instrument's software behavior; no GitHub Actions run is
required or used as a study milestone.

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
