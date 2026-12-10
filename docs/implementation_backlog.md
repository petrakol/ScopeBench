# Implementation and evidence gates

The north star is measured human work to a verified, usable outcome. Progress is
one credible handoff study, not a feature count. The superseded toolkit is
available through the [archive](legacy_approval_studies.md).

## Engineering delivery

| Gate | Deliverable | What must be checked |
|---|---|---|
| Direction and protocol | Mission, decision use, comparison conditions, quality boundary and handoff plan | One reader can explain the question and its limits. |
| Development cases and records | Five small tasks; versioned artifacts, assignments, condition hashes, participant/work/outcome records | Participant packs exclude declared grader inputs; wrong artifacts and mismatched records are rejected. |
| Record actual work | Local review page, per-actor active work, pauses/recovery, clarification and retained corrections | Missing or interrupted recording stays visible; different people's concurrent work is included without overlapping one person's intervals. |
| Verification and analysis | Artifact-bound checks, assessor records, all-attempt effort/quality report and saved-input reproduction | Failures, absent sessions and unknown timing cannot disappear from denominators or become zero. |
| Packaging and compatibility | CLI, resources, installed-wheel smoke check and CI verification | Handoff commands and resources work outside the checkout; saved handoff reports remain reproducible against their recorded source. |

Implementation surfaces are available in `scopebench/handoffs/` and
`studies/software_handoff_v1/`. Their presence means prepared tooling, not
observed human outcomes. Consult the revision's actual validation before claiming
tests passed. Local testing and hosted CI status are separate.

## Empirical delivery

| Gate | Required evidence | Status |
|---|---|---|
| Observed pilot | Maintainers actually use the recorder; missingness, overhead and variability are reviewed | Human pending |
| Frozen evaluation | Independent tasks, condition/participant assignment, quality/precision/stopping and exclusion rules fixed before outcomes | Human/study-design pending |
| Measured comparison | Actual sessions, full roster, independent outcome assessment and all-attempt analysis | Human pending |
| Reproduction and publication | Outside reproduction account, permitted anonymized records, results/failures and versioned release | Human/operational pending |

Each participant sees only one condition for a given patch. Balance conditions
and experience across reviewers and tasks. A small pilot cannot establish
quality equivalence; report uncertainty rather than inventing a winner.

The first study holds patch production fixed. It cannot show total AI-versus-
manual productivity. Count handoff preparation and requester/respondent effort;
keep study-only measurement overhead explicit. Paid model collection remains
deferred and the owner will arrange reviewers later. See the
[human-input register](research/human_input.md).

## Scope and stopping decisions

The current tree contains the handoff instrument; earlier toolkit interfaces
are retired and archived. Do not add broad dashboards, unrelated templates,
plugins or a large synthetic corpus to
signal progress. Reuse an existing evaluation runtime where it supplies the task
execution need. New work must improve measurement validity, outcome verification,
fair comparison or reproduction.

Report a checklist win or a negative result. Revisit the method if recording
distorts the task, essential effort stays unobserved, the quality comparison is
unresolved, or existing methods already answer the decision.
