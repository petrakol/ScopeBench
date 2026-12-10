# Contribution and decision use

## Research question

Which handoff approach reaches the required quality and completion standard with
less total human effort after an agent produces a software change?

The first study compares an ordinary completion summary, a competent checklist
with existing tools, and an evidence-linked handoff with focused clarification.
The patch, underlying facts, allowed tools and operating budget remain equal.
Preparation of richer handoffs and effort answering questions belong in the
comparison. Initial patch production is a fixed input outside this experiment.

## Proposed contribution

The contribution is a bounded empirical measurement of interactive checking,
clarification and partial repair across the people involved, supported by:

- Versioned cases, assignments, condition definitions and artifact hashes.
- Active-work recording distinct from elapsed waiting and machine time.
- Linked requester/respondent effort and retained correction history.
- Separate artifact-bound outcome verification and material-error assessment.
- All-attempt reporting, including failures, abandonment and missing observations.
- Saved-record reproduction with fixture and observed evidence kept separate.

READY already formalizes reliability and oversight economics; GDPval already
includes expert review and modeled review/redo economics. The increment to test
is directly observed interactive work in one controlled workflow. A new schema,
recorder or demo is not proof of novelty or savings. ScopeBench can compare
existing policies without inventing a superior policy.

## Hypotheses and falsification

| Hypothesis | Comparison | Evidence against it |
|---|---|---|
| Handoff organization changes human effort at the required quality. | Same patch/facts/tools across handoff conditions. | No meaningful effort difference, uncertainty too wide, or apparent speed comes from lower quality. |
| Counting recipient and respondent work changes which workflow appears economical. | Full operational effort versus producer-only or requester-only accounting. | Complete accounting leaves the decision unchanged at the prespecified precision. |
| A more elaborate handoff adds value beyond a competent checklist. | Evidence-linked condition versus checklist. | Checklist matches or improves the quality/effort outcome after preparation cost is counted. |
| The instrument captures the intended work with acceptable recording burden. | Pilot observation and timing-completeness review. | Missing roles, distorted behavior, unreliable timing or recording cost swamps the intended comparison. |

Ties, checklist wins and negative results are valid outcomes. A small pilot with
no detected difference does not establish equivalence.

## Practical decision and scope

An engineering/evaluation team should be able to choose or reject a handoff
configuration using human effort, verified completion and material errors
together. The first result applies only to the studied tasks, participants and
conditions. It does not certify production code, establish a universal acceptable
error rate or demonstrate end-to-end AI productivity.

The development cases support instrumentation. A later evaluation requires actual
people, frozen task/reviewer assignment, independently assessed outcomes and
adequate precision. The [analysis plan](analysis_plan.md) and
[human-input register](human_input.md) define those boundaries.
