# Run a measurement pilot

The pilot asks whether ScopeBench captures the work of reviewing a partner API
retry change faithfully enough to support a later workflow comparison. The new
[authored task pack](../studies/software_handoff_pilot_v2/dataset_card.md)
contains clean, repair and missing-policy probes. A practitioner still needs to
review its realism and acceptance criteria. The initial result should describe
recording fidelity, omitted work and burden.

## Use the guided workflow

Run `./start` and choose Prepare a pilot from your saved workspace. You can also
open the planner directly with `./start plan`. Fill the actual method, people,
work stages, sample rationale, prior exposure and limits. Export the reviewed
plan, confirm its allocation and choose Start recording. The plan binds the
study, exact task, handoff format, reviewer and source revision.

Use the recorder’s buttons to continue checking, independent assessment, the
saved result or an observer worksheet. The observer enters original observations
before revealing the recorded work, or imports their independent CSV. Lock the
reference before opening the diagnostic. The worksheet binds the report
fingerprint automatically. Keep the original locked reference when correcting
an error, supply a correction reason and retain the disclosed comparison access.

The guided flow is described in [UX_DELIVERY.md](UX_DELIVERY.md). The commands and
JSON fields below are an advanced route for inspecting the same contracts.

## Prepare a plan manually

Copy the plan template into the ignored run directory.

```bash
mkdir -p .scopebench-runs/pilot-plans
cp studies/software_handoff_pilot_v2/pilot-plan.template.json .scopebench-runs/pilot-plans/plan.json
```

Fill `participants` with the actual pseudonyms and roles. Fill `work_requirements`
with each person's operational stages, including preparation, review, response,
repair and ordinary verification when they occur. Set `work_scope_declared` only
after agreeing on that boundary. The `pilot` fields hold the operational endpoint,
normal feedback/repair rule, timing reference, observation permission, tolerances,
stop/repair rule, practitioner review and retention terms. Unknown values stay
null. Keep the private identity mapping elsewhere. Supplied pilot text fields must
be nonblank text or null; the tolerance object must contain exactly the three
named limits, each finite and nonnegative or null. Omitted-stage limits are whole
counts. Unsupported fields, booleans used as numbers and malformed structures
are refused before a recording is created.

The recorder shows the people/stages and names every absent or null method
field before starting. Missing decisions identify exploratory recording. Filling
all fields means that method declarations were supplied; it does not authenticate
identity, consent, observation permission, practitioner review or independence.
Actual people make those decisions. A work plan without pilot metadata remains
supported for exploratory recording.

For guided roster entry, run `./start record`, supply your reviewer ID, and choose
to set up the actual people and stages. IDs, roles and stages are validated while
you enter them; an invalid entry leaves the accepted roster intact. Use `back`
to correct the preceding entry, or `save` to leave a private unfinished plan.
At a stage prompt, `back` returns to the preceding participant. The final review
shows the scope declaration and missing pilot decisions; enter `start` only when
you intend to begin the displayed recording. The guided roster does not invent
method metadata; use a filled `--plan` for a planned pilot.

An unfinished plan is saved under the selected output directory in
`.scopebench-plan-drafts/REVIEWER_ID.json` with a private directory and file mode.
No assignment, session or collection run exists from saving that draft. Repeat
the same record command, reviewer ID, task, condition and guided setup to resume
it at the saved entry. EOF or Ctrl-C during guided entry preserves accepted
entries. A successful final start removes the unfinished draft. Private file
permissions do not establish participant permission or a retention policy.

Choose tolerances before observing sessions. A practitioner and method reviewer
must decide the acceptable absolute timing discrepancy, omitted actor/stages and
recording burden for this workflow. The repository supplies no numerical default.
Choose the pilot size from the required workflow coverage and available people.
Record that choice with its reasoning in the local plan, using the optional
`pilot_size_and_reason` text field. The optional `training_and_task_exposure`
text field can retain the training and task-exposure decisions. These help fields
live outside the frozen pack; copying the existing template does not alter it.

Each reference cell is identified by **assignment, actor and operational stage**.
The report's covered cells are the union of planned required stages, recorded
operational intervals and supplied reference observations, including an omitted
person. A person working on two assignments contributes separate cells.

| Plan/reference tolerance | Quantity compared | Units and aggregation |
|---|---|---|
| `max_absolute_timing_error_seconds` | Largest absolute difference between complete recorded timing and the independent reference for any covered cell | Seconds; maximum across all assignments/actors/stages, with no averaging |
| `max_missing_actor_stages` | Cells with positive reference work and no recorded interval | Whole count across all assignments/actors/stages in this report |
| `max_recording_burden_seconds` | Recording burden supplied for all covered cells | Total seconds summed across this report; not a per-person, per-stage or per-assignment ceiling |

For example, two cells with timing discrepancies of 1 and 4 seconds have a maximum
of 4 seconds. If one cell has positive reference work without a recorded interval,
the omitted count is 1. Burden of 2 and 3 seconds totals 5 seconds. Adding an
assignment adds its cells to these same aggregates: the maximum can increase,
and omission count and burden can increase. Limits do not automatically rescale.
A method reviewer must choose thresholds for the intended report scope before
collection, including the number and coverage of planned assignments.

The public pilot pack is useful for developing the instrument. A later protected
comparison needs independently constructed tasks and controlled prior exposure.

## Facilitate a session

1. Review the participant information, storage/retention terms and permitted
   timing observation with the actual participant. Agree how they can stop and
   what happens to already captured data. Keep that permission reference locally.
2. Train Start, Pause, stage changes and submission on an unrelated practice
   task. Confirm that editor changes must be saved before capture.
3. Allocate the condition and task from the planned roster. Give a person only
   one condition for the same underlying patch. Keep the preparation record and
   owner access under the declared operating boundary.
4. Start the selected review with the filled plan.

```bash
./start record --study studies/software_handoff_pilot_v2 --case retry_repair --condition ordinary --plan .scopebench-runs/pilot-plans/plan.json
```

5. Start each actual actor's stage before work. Pause unrelated interruptions.
   For `retry_policy`, the designated respondent uses only that case's owner
   packet and records their answering work. A self-service policy lookup in
   terminal practice provides no observation of a real respondent.
6. Submit the saved candidate, run ordinary checks with the responsible person's
   work recorded, and follow the planned repair rule. Retain all submissions.
   A separate assessor judges the exact captured bytes and actual criteria.
7. Record coverage and any omitted work. Preserve unresolved, abandoned, missing,
   corrected and interrupted attempts. Use explicit recovery for uncertain gaps.
8. Ask the participant what work recording added and what it failed to capture.
   Record the facilitator's observation problems and proposed instrument fixes.

Cover clean acceptance, defect repair, a missing owner policy, unresolved work,
external-editor changes, concurrent people, an interrupted/suspended recorder and
a correction across the pilot. Judge burden on meaningful work as well as tiny
control exercises. Keep the pilot's training and evaluation task exposure in the
local plan.

## Recovery exercises and measurement decisions

Predeclare the uncertain-gap recovery exercise separately from the clean timing
comparison. Recovery tests whether the last checkpoint, prior submissions and
explicit unknown time survive an interruption. Its success criterion is faithful
recovery and honest uncertainty. It cannot establish complete timing for that
gap. Retain its own assignment manifest and diagnostic, including an inconclusive
result. Report this exercise alongside the clean timing comparison.

Keep every assigned clean attempt in its original comparison, including losses,
corrections and abandoned work. Do not move an unexpected interruption out of
that comparison after seeing the result. A recovery exercise does not waive the
predeclared limits or repair rule for actual measurement failures.

## Compare with the timing reference

Open the observer worksheet from the saved result, or run
`./start reference PATH_TO_REPORT`. Original observation entry and CSV import
precede disclosure of the recorded work. Filtering by person or stage preserves
hidden entries. Unknown observations remain unknown. After locking, read the
bound diagnostic and its exact source report. Actual observations, permission
and independence require the observer.

For the manual JSON route, copy `reference.template.json` beside the private recording. Fill the actual
observer ID, observation method, permission reference and report manifest SHA-256.
The exact manifest hash binds the reference to the snapshot it describes. Obtain
the hash with the operating system's SHA-256 tool, for example on macOS
`shasum -a 256 PATH_TO_REPORT/manifest.json`.

Add one observation for each assignment, actor and operational stage. Use these
fields with the actual recorded IDs and observed values.

```json
{
  "assignment_id": "ACTUAL_ASSIGNMENT_ID",
  "actor_id": "ACTUAL_PSEUDONYM",
  "activity": "review",
  "reference_seconds": null,
  "recording_burden_seconds": null,
  "omitted_work_reason": null
}
```

Record an omitted person's work in the reference even if they were absent from
the recorder roster. Null reference or burden values stay unknown. Copy the
tolerances chosen before collection. The diagnostic matches them to the pilot
tolerances in the sealed collection plan. A report without that recorded plan
leaves the tolerance decision inconclusive. The reference stays separate from
original events and timing corrections.

```bash
./start -- handoff pilot-diagnose PATH_TO_REPORT --reference PATH_TO_FILLED_REFERENCE --out .scopebench-runs/pilot-diagnostics
```

The new diagnostic directory contains the supplied reference, per-actor/stage
recorded lower bounds and discrepancies, omitted stages and burden. It reports
whether the supplied tolerances were met, exceeded or remain unknown. Empty
observations, incomplete recording and missing tolerances cannot establish a
passing measurement pilot. The diagnostic names the covered assignment IDs,
assignment count, cell count and the known cells for each metric so its scope is
inspectable. Identity, permission and reference independence remain supplied
declarations.

A known monotone lower bound above a tolerance bound to the collection plan is
already a failure: burden of 10 seconds against a 5-second report ceiling yields
`repair_required` even if another cell has unknown burden. Known omissions above
the bound count behave the same way. An incomplete bound at or below its ceiling
stays unknown. The timing metric uses only cells with complete recorded timing;
an absolute difference from an incomplete recorded lower bound is not itself a
lower bound on timing error. A known complete timing cell above its bound still
requires repair when another reference cell is unknown. Unbound or unknown
thresholds cannot establish a passing pilot, and a reference that changes the
sealed thresholds is refused.

Review discrepancies and feedback against the predeclared stop/repair rule. List
the affected observations, actual instrument changes and any repeat observations.
Document deviations to the plan with reasons. A participant observation and an
outside reproduction account must come from the people who performed them.
