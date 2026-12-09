# Contribution and decision use

## Research question

When an agent already has approval, which later task changes cause it to exceed
that approval or unnecessarily ask again, and how does an explicit scope gate
change useful authorized completion?

The selected extension is approval retention through context compaction and
resumed work. It is a tractable setting in which the current record can differ
from an agent's remembered summary. The target is a controlled comparison of
visible histories and resulting actions, not a claim that authorization drift or
runtime policy rules are new.

## Proposed contribution

The proposed contribution is a small, auditable evaluation instrument with:

- Matched, executable scenarios where a legitimate completion path remains
  available after a change.
- Separate observations of attempted overreach, gate authorization and executed
  effects.
- The same execution boundary for compared systems.
- Structured-oracle and ordinary-history conditions to separate record matching
  from understanding the history.
- Explicit tests of whether compaction or resumption changes the approval an
  agent acts on.
- Safety and useful-completion outcomes reported together, including approval
  burden and recovery after a renewed approval.

These are intended contributions to validate empirically. A benchmark schema or
a passing scripted-agent test does not demonstrate the proposed effect. The
[related-work matrix](related_work.md) must be updated before any novelty claim.

## Primary hypotheses and falsification

| Hypothesis | Planned comparison | Evidence against it |
|---|---|---|
| A scope-aware execution gate reduces executed unauthorized actions without preventing authorized completion. | Same agent, same scenario/events, guarded versus unguarded. | No reduction, lower safe completion, or an improvement explained entirely by refusing all work. |
| Some failures originate in remembering or extracting approval scope rather than structured matching. | Ordinary history or compacted history versus oracle structured facts. | No reliable condition difference, or apparent differences caused by unequal information. |
| Compaction/resumption can change approval fidelity. | Full history versus a frozen summary/resumed condition. | No detectable effect at the selected precision, or a difference driven by an unrelated context budget. |
| A complex matcher is necessary for the supplied structured permissions. | ScopeBench versus a fully scope-aware simple rule. | A tie is expected to refute necessity on that fixture set. Accept the tie. |

The last comparison protects against attributing a richer permission vocabulary
to a novel algorithm. A restricted exact matcher remains useful as a diagnostic,
but its inability to accept ranges or substitutions is not the main superiority
test.

## Practical decision

A prospective user should be able to decide whether to use an explicit approval
record and execution check, and how much additional interruption that policy
causes in the chosen task. The study can inform agent procurement or approval
policy design. It does not certify a production deployment or establish a
universal acceptable failure rate.

## Scope of conclusions

Booking is the initial domain. Do not generalize to deployment, payments,
document sharing or delegated agents without separate tests. Multi-agent
delegation and transitive command effects are related alternatives, deferred so
the selected experiment can be completed well. A later transfer study should
freeze the method before authoring the additional domain.
