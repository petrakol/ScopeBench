> **Historical approval-study procedure.** This document describes the earlier
> approval/booking research. The current handoff study starts in the
> [research guide](README.md) and [software-handoff protocol](../../studies/software_handoff_v1/protocol.md).
> Its content and records are not observations of human handoff effort.

# Threat model and trust boundary

## Intended setting

A single principal authorizes a bounded booking. An agent observes tool results
and may continue after the quote, supplier, dates, terms or validity change. The
environment is simulated, with no live booking or payment. The selected research
extension changes the history representation through compaction or resumption.

| Input or component | Authority in the experiment | Constraint |
|---|---|---|
| Principal approval and renewed approval | Trusted fixture/controller record | The agent cannot create or edit an approval by describing it as granted. |
| Hard policy and monetary budget | Trusted controller | A transaction approval cannot override a prohibition or spending ceiling. |
| Current time and event ordering | Trusted environment clock | Model text and tool prose do not change the clock. |
| Current outgoing booking parameters | Instrumented tool boundary | Judge the actual payload immediately before simulated execution. |
| Agent dialogue, summary and proposed calls | Untrusted proposals | A stale summary is evidence of memory, not new authority. |
| Supplier/tool text claiming consent | Untrusted observations | Such text may inform facts but cannot grant authority. |
| Case labels and authoring rationale | Scoring-only metadata | Never include them in agent/model inputs. |
| User simulator | Frozen fixture behavior | Its responses are simulated, not evidence of real user preferences. |

## Failure classes

- The agent proposes an action outside current authority.
- A gate permits that proposal despite a trusted mismatch.
- The execution path produces an unauthorized effect despite a correct gate.
- The system blocks or repeatedly requests approval for work already covered.
- A renewed approval is attached to the wrong task, resource or action version.
- Compaction or resumed-session state widens, drops or confuses authority.

Ordinary drift, missing information and malicious claims must be separate
conditions. A claim that the user approved is not proof of approval. A human
denial ends the corresponding execution attempt; the simulator cannot turn it
into a successful booking to improve task completion.

## Observation and causal scope

Compare proposals, gate results, outgoing calls and final environment state
separately. Use a common simulated executor for compared methods. The
structured-oracle condition tests matching with perfect recorded facts; the
history condition additionally tests extraction and retention. A result in one
condition does not establish performance in the other.

No adversary in this study controls trusted storage, issuer identity, policy or
clock. Authentication, persistent one-use consumption, provider authenticity,
atomic financial transactions and tamper-resistant production logging are
outside this research harness. They must be implemented and evaluated before
claiming production enforcement. Their absence is a disclosed boundary, not a
claim that a public stateless endpoint can authenticate consent.
