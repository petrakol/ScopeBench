# Run a measurement pilot

The pilot asks whether ScopeBench captures the work of reviewing a partner API
retry change faithfully enough to support a later workflow comparison. The new
[authored task pack](../studies/software_handoff_pilot_v2/dataset_card.md)
contains clean, repair and missing-policy probes. A practitioner still needs to
review its realism and acceptance criteria. The initial result should describe
recording fidelity, omitted work and burden.

## Prepare the work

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
null. Keep the private identity mapping elsewhere.

Choose tolerances before observing sessions. A practitioner and method reviewer
must decide the acceptable absolute timing discrepancy, omitted actor/stages and
recording burden for this workflow. The repository supplies no numerical default.
Choose the pilot size from the required workflow coverage and available people.
Record that choice with its reasoning in the local plan.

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

## Compare with the timing reference

Copy `reference.template.json` beside the private recording. Fill the actual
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
passing measurement pilot. Identity, permission and reference independence remain
supplied declarations.

Review discrepancies and feedback against the predeclared stop/repair rule. List
the affected observations, actual instrument changes and any repeat observations.
Document deviations to the plan with reasons. A participant observation and an
outside reproduction account must come from the people who performed them.
