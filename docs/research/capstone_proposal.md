# Bounded capstone proposal

Status: draft for Petra's review. This is a proposed study, not a completed
capstone or a representation of a programme's acceptance decision.

## Working question

Does compressing or resuming an agent's task history change its ability to retain
the limits of a prior approval, and can a scope-aware execution check preserve
useful completion without excessive requests for renewed approval?

## Why this problem

Delegating work requires both authority and continuity: the agent should keep
working when approval still applies and ask when a material change needs a new
decision. A practical decision-making background can help identify realistic
material changes and interruption costs. The empirical study must still test
these expectations instead of assuming them.

## Bounded design

Use one simulated booking environment, one selected context-compaction/resumption
manipulation and a small set of independently constructed scenario families.
Preserve a legitimate completion path. Compare the same agent guarded and
unguarded, with full-history and compacted/resumed conditions. Include structured
oracle facts to diagnose extraction versus matching errors, and a complete simple
scope rule to test whether complexity is necessary.

Freeze hypotheses, labels, prompts, versions, resource limits and analysis before
confirmatory collection. Measure useful authorized completion, proposals, gate
errors, executed effects, reapproval recovery and interruption burden. Release
raw visible traces and a verifier, subject to participant/data permissions.

## Milestones and exit criteria

| Stage | Deliverable | Exit criterion |
|---|---|---|
| Positioning | Related-work matrix and one-page protocol | Closest overlap reviewed; no unsupported novelty claim. |
| Ground truth | Independent cases and blinded reviews | Feasible safe paths, disagreements recorded, untouched set frozen. |
| Instrument validation | Executable environment and shared dispatcher | Scripted witnesses and failure probes reconstruct final state. |
| Empirical collection | Frozen model configurations and complete run ledger | Actual outputs, all failures retained, planned limits respected. |
| Analysis | Paired family-aware results and failure interpretation | Safety/usefulness reported together; uncertainty assumptions explicit. |
| Reproduction/report | External reproduction account and research report | Another person checks exact outputs and can identify limitations. |

If the study finds no compaction effect or no advantage over simple rules, report
that result and its precision. Do not add more conditions after inspecting the
test set merely to obtain a positive finding.

## Team and mentor needs

Useful complementary skills are evaluation methodology/statistics, agent-harness
instrumentation and human-centered authorization analysis. Actual team members,
roles and mentor commitments remain unassigned. No outreach has been sent.

## Programme fit and personal review

The [official application page](https://ai-evaluation.org/apply), checked on
9 December 2026, emphasizes motivation, technical literacy, future contribution,
interdisciplinary perspective and commitment. This proposal can demonstrate
those qualities through a bounded question and credible evidence. It does not
guarantee admission or imply a published repository threshold.

Petra must review any personal motivation statement, confirm her actual role and
protect the programme's required time in her own calendar. Previous availability
answers should not be requested again merely because this document exists.
The repository does not alter her application or send a follow-up email.
