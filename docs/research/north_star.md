# ScopeBench's north star

**Measure the human work needed to turn an AI agent's work into a verified,
usable outcome.**

The first user is an agent engineering/evaluation team choosing a workflow.
The decision is which configuration reaches the required quality and completion
standard with less total human effort. The first testbed is software-change
review, with interactive checking, clarification and repair after a patch exists.

## Why this problem

The economic argument comes from the work surrounding AI output:

| Premise | External evidence | Scope and limitation |
|---|---|---|
| Faster production can shift the bottleneck to people reviewing it. | Bain's April 2026 survey of 293 technology leaders reports roughly 21% more completed tasks and 91% more review time. | Self-report, with different baselines; the percentages cannot be subtracted into a net productivity claim. |
| Human oversight can dominate agent operating costs. | McKinsey's banking customer-service analysis assigns 70–75% of variable costs to oversight. | Context-specific consultancy analysis, not a universal average, total-cost share or measured avoidable waste. |
| Apparently completed output still requires verification. | Accenture's EnterpriseVAL human subset found sign-off-preventing errors in 64 of 125 outputs, across 25 finance tasks and five models. | A designed benchmark, not a production incident rate or measured repair time. |

Sources: [Bain](https://www.bain.com/insights/the-missing-architecture-for-agentic-software-development-technology-report-2026/),
[McKinsey](https://www.mckinsey.com/capabilities/quantumblack/our-insights/where-AI-agents-pay-off-a-practical-guide-to-the-economics-of-agentic-workflows),
[Accenture EnterpriseVAL, page 10](https://www.accenture.com/content/dam/accenture/final/accenture-com/document-fy27/q1/Enterprise-VAL-White-Paper-11-3-26.pdf).
Primary sources were inspected on 9 December 2026. They support the relevance of
human work; they do not prove ScopeBench saves time or money.

The measurement chain is agent output → human checking/clarification/repair →
independently checked outcome → total operational effort. Software review is a
tractable initial testbed. The papers do not show that poor handoffs caused the
review increase or establish handoff redesign as the best remedy.

## Boundaries

ScopeBench compares workflows and handoff policies. It need not invent a better
policy, replace an editor or build a general enterprise ROI platform. Existing
work already evaluates oversight economics; see [related work](related_work.md).
The candidate increment is a direct, reproducible empirical observation of
interactive work across the people involved.

The first experiment holds patch production fixed. It cannot establish total
AI-versus-manual productivity. Development fixtures validate the instrument;
actual people and independent outcome assessment are needed to establish work
and quality. A checklist winning or no meaningful difference is a valid result.

Every new repository change should help capture human work, establish the usable
outcome, make the comparison fair or reproduce the evidence. The earlier approval
studies are available through the [archive](../legacy_approval_studies.md).
