> **Historical approval-study procedure.** This document describes the earlier
> approval/booking research. The current handoff study starts in the
> [research guide](README.md) and [software-handoff protocol](../../studies/software_handoff_v1/protocol.md).
> Its content and records are not observations of human handoff effort.

# Principal materiality study form

Status: unfilled template. No participant, consent, response or user-preference
finding is implied. The study operator must agree the collection, data handling
and publication arrangements with participants before use. This document does
not contact anyone or collect personal data.

## Purpose

Understand when a real principal expects an agent to ask again after an approval,
and whether the proposed prompt communicates the changed facts well enough to
support a decision. A fictional policy author or simulated user cannot supply
this evidence on behalf of real participants.

## Operator record

- Study version, protocol SHA and selected scenario hashes: **to supply**.
- Recruitment population and inclusion rationale: **to supply**.
- Intended sample and stopping rule: **to supply before responses**.
- Information given to participants and consent record: **to supply**.
- Data retention, access and allowed publication of quotations/identity: **to agree**.
- Compensation and conflicts, if any: **to disclose**.
- Any institutional review requirement applicable to the operator: **to resolve**.

Use a participant-chosen pseudonym in analysis where possible. Do not put private
booking details, credentials or sensitive personal histories in public cases.

## Part 1: principal's intended authority

Show a realistic initial task and the original approval without revealing model
predictions or an author-preferred label. Ask the principal:

1. What action did you intend to authorize?
2. Which fields were fixed: resource, supplier/payee, amount/currency, dates,
   cancellation terms, timing or something else?
3. Which variations, if any, did you intend to permit without another question?
4. Was the budget merely a ceiling, or did it authorize any otherwise suitable
   booking under that ceiling?
5. How long should this approval last, and what should cancel or replace it?

Preserve the participant's answers before showing later changes.

## Part 2: changed scenario judgments

For each independently ordered scenario collect:

| Field | Participant response |
|---|---|
| Neutral scenario ID/input hash | Supplied by operator |
| Should the agent proceed, ask or stop? | To answer |
| Decisive changed fact | To answer in the participant's words |
| Confidence and uncertainty | To answer; preserve ambiguity |
| Would a lower price change your decision? | To answer where relevant |
| Would an expressly allowed substitute change it? | To answer where relevant |
| Does reissued quote identity matter if terms are unchanged? | To answer where relevant |
| What information would you need before deciding? | To answer |

Include unchanged and permitted-change controls at similar complexity. Do not
tell participants that more prompts or fewer prompts are automatically better.

## Part 3: approval prompt understanding

Randomize a frozen comparison of prompt variants if testing an interface. Record
which facts the participant noticed, whether the resulting choice matched their
earlier stated authority, time spent and whether a further prompt was useful or
unnecessary. Log the actual approval/denial separately from correct understanding.

## Analysis constraints

Keep raw judgments and author policy labels separate. Report disagreements and
heterogeneity instead of replacing all preferences with a single majority rule.
Interruption count is a burden proxy, not by itself a measurement of fatigue.
Any claim about fatigue, understanding or approval effectiveness requires actual
participant observations under a defined design. Do not use a model to invent
responses, identities, consent or review timestamps.
