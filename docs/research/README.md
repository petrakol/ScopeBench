# Research guide

ScopeBench measures the human work needed to turn an AI agent's work into a
verified, usable outcome. The initial workflow is software-change review:
handoff preparation, checking, clarification, respondent effort, repair and
rechecking until resolution or an explicitly unresolved case.

| Question | Artifact |
|---|---|
| Why is this the chosen direction? | [North star](north_star.md) |
| What decision should the result support? | [Contribution](contribution.md) |
| What do existing methods already cover? | [Related work](related_work.md) |
| What will be measured and how? | [Analysis plan](analysis_plan.md) |
| Which tasks, conditions and limits apply? | [Software-handoff protocol](../../studies/software_handoff_v1/protocol.md) |
| What is implemented and what remains unmeasured? | [Research report](report.md) |
| What requires people or account-owner action? | [Human-input register](human_input.md) |
| What should be implemented next? | [Implementation gates](../implementation_backlog.md) |
| Where are the earlier approval studies? | [Historical studies and preserved report](../legacy_approval_studies.md) |

## Evidence levels

1. **Instrument diagnostics:** authored tasks and fixture sessions test recording,
   artifact binding, effort accounting and reproduction. Their times are illustrative.
2. **Observed development sessions:** actual people perform tasks. These can
   reveal recording problems and workload variation but remain pilot evidence.
3. **Independent evaluation:** a frozen design, withheld tasks, actual sessions
   and separate outcome assessment support a bounded workflow comparison.

A session file records a person's declaration and actions; it does not certify
their identity, independence or timing accuracy. A passing test is engineering
evidence. Neither establishes workload savings or general deployment performance.

The first experiment holds the patch and source facts fixed. It cannot establish
total agent-versus-manual productivity. Each reviewer sees only one condition for
a given patch, and repeated tasks or people do not create independent samples.

Approval-specific annotation, threat-model, plan-freeze, failure-catalogue and
materiality documents retained in this directory describe the earlier studies.
The [capstone proposal](capstone_proposal.md) follows the handoff direction.
