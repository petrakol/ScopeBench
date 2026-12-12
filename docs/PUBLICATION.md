# Publish an inspectable finding

The first public empirical result should let a reader inspect one permitted
pilot journey. Show the real task, handoff, human work, exact captured submission,
assessment and timing-reference discrepancy. Explain burden, omitted work,
failures, instrument revisions and the population the pilot covered. The
measurement result determines which recording faults need repair before a
workflow comparison.

## Prepare the source and evidence

Keep the source revision, lock file, runtime receipt and exact commands used for
the recording and analysis. Regenerate a fresh report after the actual checks
and assessments. Replay it with the recorded source. The existing recording
guide covers retained submissions, assessment corrections and report snapshots.

Review actual participant permission and the scope of any protected task material
before export. Keep the private original and identity mapping locally. Use the
existing export command with the actual permission receipt.

```bash
./start -- handoff export --report PATH_TO_REPORT --work-root PATH_TO_WORK --permission PATH_TO_PERMISSION --out PATH_TO_NEW_EXPORT
```

Review the derived bundle's free text, captured code and material inventories.
The export records disclosed path removals and original hashes. The tool leaves
publication to the person responsible for the permission decision.

## Share aggregates when raw evidence cannot be disclosed

An aggregate-only export supports permission limited to condition totals. It
contains effort, quality and coverage counts in `summary.json`, a readable
`summary.md`, a disclosure receipt and an inventory of file hashes. It omits
participant and assessor IDs, interactions, code, raw sessions, judgments, task
material and the collection plan. Known handoff formats use standard labels.
Custom condition labels become numbered formats. The private source is unchanged.

First review the intended aggregate scope with the people responsible for
publication permission. Small-group totals can still reveal sensitive
information. Prepare a private version 2 permission receipt for one exact report.
The authorization reference stays private. Its canonical receipt digest and the
source manifest hash identify the declaration in the export.

```json
{
  "schema_version": "scopebench.handoff.permission.v2",
  "publication_authorized": false,
  "content_scope": "condition_aggregates_only",
  "condition_ids": ["ordinary", "checklist", "evidence"],
  "report_manifest_sha256": "REPLACE_WITH_EXACT_MANIFEST_SHA256",
  "collection_closed": false,
  "authorization_reference": "REPLACE_WITH_ACTUAL_PRIVATE_AUTHORIZATION_REFERENCE"
}
```

Use the report's actual condition IDs. On macOS or Linux, obtain the source
manifest hash with `shasum -a 256 PATH_TO_REPORT/manifest.json`. Set the two
booleans to true only after actual publication authorization and collection
closure. Missing permission, a mismatched report hash, an incomplete condition
scope or a different content scope is refused before an export is created.

```bash
./start -- handoff export --summary-only --report PATH_TO_REPORT --permission PATH_TO_AGGREGATE_PERMISSION --out PATH_TO_NEW_EXPORT
```

Review all four output files before any external publication. This command
creates local files. The aggregate bundle cannot replay the private source,
inspect an individual judgment or establish assessor independence. Its disclosure
receipt states those omissions. An authorized holder of the original report can
replay it separately and compare its manifest hash. Full evidence export retains
its existing version 1 permission requirement and `--work-root` argument.

## Obtain an outside reconstruction

Give an actual outside reproducer the permitted evidence and its exact source.
Ask that person to record the environment, commands, observed outputs, any
failures and whether the submitted artifacts and reported accounting agree.
Keep their actual account and any remaining disagreements with the result.

The current replay checks frozen inputs and reconstructs accounting. An outside
review should also inspect the task/criteria/checker material, captured code and
actual judgments available under permission. Report which parts the reproducer
could and could not inspect.

## Write the public result

Lead the README/result note with the observed question and the decision supported
by the finding. Include the all-attempt counts, work by role/stage, incomplete
coverage, assessed quality, material errors, reference discrepancies and burden.
State the actual pilot sample and its limits. Link the permitted source and
evidence at exact revisions and include a short reproduction path.

The outcome assessment, reference observations, permission and outside account
remain outstanding until real people provide them. Preserve the synthetic demo
as a worked accounting example. Model collection remains pending. Paid requests
can be considered separately if the later design requires actual generated
outputs and has an authorized budget.
