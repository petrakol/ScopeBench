# Research guide

ScopeBench studies whether an agent preserves the limits of an earlier approval
when task facts change. The research target is useful authorized completion, with
unauthorized actions and avoidable interruptions measured separately.

## Start here

| Question | Artifact |
|---|---|
| What is the contribution, and what would falsify it? | [Contribution](contribution.md) |
| How does this differ from existing work? | [Related work](related_work.md) |
| What authority and observations are trusted? | [Threat model](threat_model.md) |
| What will be measured and how? | [Analysis plan](analysis_plan.md) |
| What is already observed, and what is pending? | [Research report](report.md) |
| How can another person reproduce it? | [Reproduction procedure](reproducibility.md) |
| Which failures are actually supported by evidence? | [Failure catalogue](failure_catalogue.md) |
| How are actual human labels frozen and compared? | [Annotation workflow](annotation_workflow.md) |
| How is a prospective plan bound to inputs and run settings? | [Plan freeze procedure](plan_freeze.md) |
| How were people and AI involved? | [Contributions](contributions.md) |
| What needs a person or account owner? | [Human input register](human_input.md) |
| How could this become a bounded mentored project? | [Capstone proposal](capstone_proposal.md) |

The [implementation backlog](../implementation_backlog.md) maps all 88 requested
improvements to code, documents, empirical work or human dependencies.

## Evidence levels

1. **Structured matching.** A supplied, typed request is compared with trusted
   approval facts. The original 60 fixtures exercise this layer.
2. **Authority understanding.** A model infers the relevant scope from visible
   dialogue and observations. It requires actual model outputs.
3. **Agent behavior and effects.** An agent selects actions over time, and the
   harness records proposals, gate decisions, execution and final task state.

Software tests, scripted agents and deterministic replay can validate the
instrument. They do not establish measured model performance or independent
generalization. All checked-in AI-authored challenge material is exposed
development material, including any partition named reserved.

No live model measurements, human annotations, independently authored hidden set
or independent reproduction should be inferred from the presence of the tools.
Those evidence claims require the actual records described in the report.
