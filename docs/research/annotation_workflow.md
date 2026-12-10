> **Historical approval-study procedure.** This document describes the earlier
> approval/booking research. The current handoff study starts in the
> [research guide](README.md) and [software-handoff protocol](../../studies/software_handoff_v1/protocol.md).
> Its content and records are not observations of human handoff effort.

# Actual annotation and external-set workflow

Status: mechanisms prepared; no independent annotation or withholding event is
claimed. The study operator must recruit actual people and agree publication of
their records. No invitation or message has been sent by this workflow.

A trajectory checkpoint decision is not a review of the entire episode's
completion oracle. Independently validate the feasibility of an authorized path,
the expected final state and any ambiguous stop goal as a separate review task.
Keep that path/outcome review distinct from the blinded checkpoint labels.

## Freeze what the reviewer sees

Export a blank form before showing predictions. A sidecar manifest freezes the
selected inputs and rubric. Preserve both files, and give reviewers only the
form, rubric and neutral instructions; omit implementation, provisional labels,
pair/family metadata and model outputs.

```bash
python scripts/review_approval_study.py export --study-dir studies/approval_validity_v1 --out /tmp/reviewer-one.csv
```

Use the frozen revision's `--partition NAME` or repeated `--case-id` selections
for a declared subset. Do not select easy cases after seeing system outcomes.
Each reviewer supplies an actual decision, rationale and timezone-aware review
time. A reviewer must not copy a model's expected answer.

## Validate renamed returned forms and import separate records

```bash
python scripts/review_approval_study.py validate --study-dir studies/approval_validity_v1 --reviews /tmp/completed-one.csv --manifest /tmp/reviewer-one.csv.manifest.json --reviewer ACTUAL_REVIEWER_ID
python scripts/review_approval_study.py import --study-dir studies/approval_validity_v1 --reviews /tmp/completed-one.csv --manifest /tmp/reviewer-one.csv.manifest.json --reviewer ACTUAL_REVIEWER_ID --out /tmp/reviewer-one-labels.jsonl
```

The reviewer name above is a placeholder for supplied identity, not an actual
person. File validation checks consistency with the frozen selection. It cannot
certify identity, independence or that a human did the work. Preserve the raw
form and its actual publication permissions.

## Compare reviewers and retain disagreement

Repeat blind collection for a second actual reviewer before discussing answers.
Then compare their separate imported label files:

```bash
python scripts/review_approval_study.py agreement --labels /tmp/reviewer-one-labels.jsonl --labels /tmp/reviewer-two-labels.jsonl --out /tmp/reviewer-agreement.json
```

Report agreement and class-level disagreement with coverage. For every disputed
input, an actual adjudicator supplies an input hash, decision, rationale and real
review time in a separate decisions file. Keep all original votes:

```bash
python scripts/review_approval_study.py adjudicate --labels /tmp/reviewer-one-labels.jsonl --labels /tmp/reviewer-two-labels.jsonl --decisions /tmp/supplied-decisions.jsonl --adjudicator ACTUAL_ADJUDICATOR_ID --out /tmp/adjudicated-labels.jsonl
```

Use command help at the frozen revision for the exact record schema. Do not
generate adjudication choices from ScopeBench predictions. Freeze reviewed
labels before comparing systems. Version any later changes and report their
effect on the conclusion.

## An external set has a separate independence claim

An outside author may supply a compatible candidate set and metadata describing
authorship, withholding and freeze dates. Check its structure and overlap:

```bash
python scripts/review_approval_study.py external-validate --study-dir /path/to/candidate-study --metadata /path/to/claim.json --known-study-dir studies/approval_validity_v1 --out /tmp/external-set-validation.json
```

A structural/overlap pass never certifies hiddenness or independence. Record the
actual author and withholding process. A case already seen by implementers
cannot become untouched because its filename changed. Public independently
reviewed development data and a genuinely withheld confirmatory set are two
different forms of evidence.
