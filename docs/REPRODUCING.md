# Reproduce and record a handoff

## Install and inspect the fixture example

Start with the [README launch commands](../README.md#run-the-offline-demo).
Use the existing-checkout option if the repository is already on your machine;
you do not need to clone it again. The launcher installs its own pinned tools and
runtime environment under the ignored `.scopebench-tools/` directory. It leaves
your `.venv`, shell profile and existing evidence alone.

Each `./start demo` (also `./start`) creates a fresh directory under
`.scopebench-runs/demo/` and verifies
its saved accounting with an offline replay, and opens the interactive retry example in `index.html`. The original accounting view remains available within it. The terminal
prints the exact paths. That HTML is a reading aid outside the evidence bundle;
`evidence/report.md`, `evidence/report.json` and `evidence/manifest.json` hold the
actual report and its reproduction bindings. The example contains one fixture
condition with a completed, an unresolved and a missing assignment. Invented
timings and outcomes demonstrate accounting, not an observed study or a
handoff-policy comparison. Missing effort stays unknown and failed work counts.

Use the same launcher for the commands in this guide. It resolves paths from the
checkout root and does not require `uv` on your shell's PATH:

```bash
./start -- handoff validate-study
./start -- handoff --help
```

To replay an existing demo, copy the printed replay command. Replace
`PATH_TO_EVIDENCE` below with that run's actual `evidence` directory:

```bash
./start -- handoff replay "PATH_TO_EVIDENCE"
```

The first setup downloads tools and dependencies. The example and replay use no
model service. The quickstart follows development main; a named release is only
a pinned reproduction target once actually published. Keep the exact source,
commands, environment and results with any manual acceptance evidence.

Manual application acceptance covers Linux on Python 3.10.22 and 3.11.18.
A user ran the original quickstart on an Apple silicon Mac and opened its report.
The full recording journey and these new modes still need native macOS acceptance. Choose an accepted environment for pilot
collection, or validate the needed platform first. Verification is manual-only;
no GitHub Actions run.

## Plan, verify and reconcile in the browser

Use `./start plan` to open a private worksheet. It starts with blank actual people,
permission references and limits. Save your draft before leaving. Resume with
`./start plan --resume PATH_TO_PLANNER`. Review and confirm the operational scope,
then export the validated plan. Use its generated command for the chosen v2 task
and condition. The export path is private, versioned and preserved on later edits.
Saving a draft or export starts no recording.

After recording, `./start finish PATH_TO_RECORDING` opens guided browser prompts
for trusted code execution and actual operational verification. Choose the
separate assessor flow when the captured version is ready for independent
judgment. `./start assess PATH_TO_RECORDING` opens that flow directly. Keep the
terminal open while using either page. The terminal interface remains available
with `--terminal`; direct `handoff finish` retains terminal compatibility unless
`--browser` is supplied.

For an observed saved report, `./start reference PATH_TO_REPORT` opens the
observer worksheet. Record the actual observer, permitted method and permission
reference. Unknown seconds remain blank. Include anyone missed by the recorder.
Save a draft or lock the reviewed observations. Locking binds the exact report
manifest and the original sealed plan thresholds, then opens the diagnostic.
Recorder totals remain undisclosed in the worksheet before lock. Preserve the
observer's independent original notes. A known threshold violation requires repair
even when another cell is unknown.

The full route, implemented boundaries and human dependencies are mapped in
[UX_DELIVERY.md](UX_DELIVERY.md).

## Try a personal review

Run `./start practice` to open the guided local browser workspace. It continues
your latest saved personal exercise, or prepares the first exercise. Use
`./start practice --new` to start another. You receive a retry-delay function
and its original handoff. You can consult the supplied policy, choose a
change and decide whether to run the fixed checks on your submission. The
receipt covers your personal exercise. Answering time for an actual policy
owner and independent acceptance require people in a recorded study.

The workspace shows the handoff, missing policy and current maximum together.
Look up the policy, apply your decision, then submit it for the fixed local
Python checks. If your choice differs from the policy, the interface explains
an example before you confirm it. After checking, review and repair the change
or finish and save the result. Earlier submissions stay in the review history.

Pause before stepping away. Saving or finishing stops the timer and keeps the
result visible; it does not close the page. Keep the launcher terminal open
while using the workspace, then press Ctrl-C there when you are done. Use
`./start practice --no-open` to open the printed local address yourself.

Private v2 checkpoints preserve drafts, submitted code and check results. Resume with
`./start practice --resume PATH_TO_EXERCISE`. Downtime requires explicit recovery
and is excluded from work time. Reloading an active workspace also asks you to
recover its saved checkpoint. A second page must explicitly take over before it
can change the exercise. The visible page checkpoints active work every five
seconds. After a connection gap of more than 15 seconds, it requires recovery
through the last checkpoint. Closing the server during active work also keeps
that checkpoint rather than charging the gap. This conservative recovery may
omit work since the last checkpoint; it does not measure attention. Save or
pause in the workspace before closing it. Earlier v1 receipts remain inspectable
with their recorded source; they did not save a resumable draft. The result page
shows the latest immutable receipt under `receipts/`. If the newest exercise cannot be
safely read, the launcher keeps it and explains how to resume another or start
separately with `--new`.

For terminal prompts instead, run `./start practice --terminal`. Enter a listed
choice at each prompt; invalid choices ask again. `Q` saves and leaves, while
`B` pauses. Resume an existing terminal exercise with
`./start practice --terminal --resume PATH_TO_EXERCISE`.

If an older Mac run stopped at submission with “submitted artifact must be a
file inside the prepared workspace”, update the checkout and resume the printed
personal exercise directory. A macOS temporary-path alias caused the earlier
workspace check to reject the file. The saved v2 draft is retained. Confirm
checkpoint recovery when prompted; the gap since the stopped process stays
outside recorded work.

## Record a participant session

Run `./start record` in an interactive terminal with the participant. It sets
up one ordinary handoff for a pagination task and starts the browser recorder.
This is exploratory v1 material. Planned measurement collection follows the
[v2 retry pilot procedure](PILOT.md), with actual people, a filled private plan
and an agreed timing reference. The planner can save an unfinished private
roster before any recording is created; invalid entries are corrected in place.
Read the local recording prompt together. The terminal prints the editable
workspace and the location of `NEXT_STEPS.md`, which contains the resume,
verification and assessment commands. After recording work, finish with Ctrl-C
in the terminal to save a report snapshot. Use
`./start record --no-open` to open the printed local URL yourself.

Use one local shared recording console. Select the actual person and stage
before starting work; the page names everyone still active. The assigned
reviewer explicitly reveals task material after starting their relevant stage.
Preparation or answering work does not silently reveal a future reviewer's
task. A second page can inspect state, but must explicitly take over before it
writes. A second server for the same recording is refused while the first is
running. These controls do not authenticate participant identity.

The browser shows the exact prepared file path and distinguishes working bytes
from an immutable captured submission. Save edits in the external editor, then
refresh the working source before capture. Submitted results include readable
coverage and the exact next commands. Missing prerequisites are explained by
the corresponding control; coverage and corrections remain explicit declarations.

Contact and sleep gaps require recovery through confirmed checkpoints. The
browser being in the background does not imply the person stopped working in
their editor. Keep uncertain work unknown or make a permitted explicit timing
correction with its reason; never infer complete effort from an unconfirmed gap.

For the measurement pilot, agree on the task’s acceptance criteria and an
independent timing reference with the participant before starting. Compare the
recorded time with that reference, look for omitted work, and ask how much the
recording itself interrupted the review. An assessor can then inspect the exact
submitted code. For other tasks or planned roles use the preparation and
assessment commands below.

## Continue a saved recording

Use `./start record --resume PATH` for the same recording and its original plan.
The terminal shows the current state and the next required action. Follow an
explicit recovery choice if a work interval was interrupted. Each later snapshot
uses a fresh path.

Run `./start finish PATH` after a submission to choose ordinary verification or
an actual assessor audit. The verification operator identifies themselves, reads
the fixed-check results and decides whether to submit the checked candidate.
The audit asks the actual assessor for criterion findings, reasons, a decision
and their independence declaration. The result remains bound to that captured
submission. Missing judgments and incomplete coverage stay visible.
Type `cancel` to retain an unfinished assessor draft and its timed segment.
Starting that assessor flow again resumes the same submission-bound criteria.
Invalid answers reprompt locally. A changed submitted candidate needs a separate
audit; earlier findings and effort remain attached to their original attempt.
Study-only audit work stays separate from ordinary operational sign-off. An
unbound older judgment with no supplied duration has unknown audit time; an
unrelated measurement interval for the same person cannot establish its coverage.

Use `./start summary PATH_TO_REPORT --run PATH_TO_SEALED_RUN` to generate a
readable HTML summary. The optional run supplies captured submitted-code links.
The summary stays outside the evidence bundle so its original replay remains
valid. `--no-open` prints the file path on a headless machine.
The header identifies capture time, manifest digest, run and recorded source.
Continuation commands use the live recording and can show newer work; they do
not update this saved snapshot. New reports use fresh destinations. With only
an evidence export, the summary offers inspection/replay without inventing a
local editable workspace.

The pilot protocol, timing-reference worksheet and diagnostics are described in
[PILOT.md](PILOT.md). A protected comparison and publication require the human
inputs listed in [COMPARISON.md](COMPARISON.md) and [PUBLICATION.md](PUBLICATION.md).

## Setup recovery

| What you see | Next step |
|---|---|
| `destination path 'ScopeBench' already exists` | Use the README's existing-checkout commands inside your repository. Keep the existing directory. |
| `python: command not found` or `uv: command not found` after following older instructions | Update the checkout and run `./start`; it supplies both tools without shell activation. |
| Git refuses `pull --ff-only` | Stop at Git's message. Preserve your edits and resolve the local branch before updating; the launcher never resets or stashes your work. |
| A tool or dependency download fails | Check the connection or proxy, then rerun the same command. Setup stops at the failed step and keeps earlier demo runs. |
| The report does not open automatically | Open the printed `index.html` file yourself, or use `./start --no-open` on a headless machine. |
| An output directory already exists with the older `handoff demo --out` command | Choose a fresh path. `./start` allocates a new run automatically. |

Session/practice v2 and new report/manifest v4 have explicit version boundaries.
Version 0.8.0 binds assessment-attempt inputs and UTC capture time in each new
report. Reproduce earlier report/manifest v3 using its recorded 0.7.0 source,
and session v1/report v2 with [the pinned 0.6.2 source](ARCHIVE.md).
Replay verifies frozen inputs and reconstructs accounting offline. It is not a
second human performance, and old data is not backfilled with invented coverage.

## Prepare the work and people

Keep collection under the ignored `.scopebench-runs/` root or outside the Git
checkout. Before a real session, define the operational endpoint, actual people,
planned stages, coverage and preparation allocation in the
[research contract](RESEARCH.md#the-measurement-contract). Use pseudonyms; keep
the private identity mapping elsewhere. A blank plan is not a protected study.

Prepare one development assignment and start the local recorder:

```bash
./start -- handoff prepare --case clamp_correct --condition ordinary --participant REVIEWER --out .scopebench-runs/work
./start -- handoff review --assignment .scopebench-runs/work/assignment.json
```

The default preparation is useful for instrumentation; it leaves work scope
undeclared. For actual planned collection, supply `prepare --work-plan FILE`
containing the real participant/stage plan. Its shape is:

```json
{
  "participants": [
    {"actor_id": "REVIEWER", "role": "reviewer"},
    {"actor_id": "AUTHOR", "role": "preparer"}
  ],
  "work_scope_declared": true,
  "work_requirements": [
    {"actor_id": "REVIEWER", "activity": "review"},
    {"actor_id": "AUTHOR", "activity": "preparation"}
  ]
}
```

Replace those example pseudonyms and stages with the actual plan. Register any
respondent/operator before collection rather than recording their work under
the reviewer's name. Keep the same role plan on resume; a mismatch requires a
deliberate amendment, not silent substitution. Do not mark the scope declared
until the real required work has been identified.

For a clarification fixture, the designated respondent receives only the matching
entry from [respondent_packets.json](../studies/software_handoff_v1/respondent_packets.json).
The facilitator keeps grader-only material out of participant instructions and
gives all conditions equal respondent access. The public development pack is not
protected or blind material. The page records exchanges; it does not contact
anybody or deliver packets automatically.

Seal intended assignments before collection with the local run owner:

```bash
./start -- handoff run-init --assignment .scopebench-runs/work/assignment.json --out .scopebench-runs/pilot
./start -- handoff status .scopebench-runs/pilot
```

Repeat `--assignment` for every intended assignment, including those that may
later have no session. Use `--plan` for the actual collection plan. `run-init`
writes `run.json`, `seal.json` and a `checks/` directory. Sealing files establishes
local consistency, not consent, independent custody or external registration.
Do not infer the assignment roster from successful sessions.

## Record ordinary operational work

Keep the server terminal running and open its printed loopback URL. Work in your
normal editor on `.scopebench-runs/work/workspace/solution.py`; the page is a
recorder and preview, not an editor. Save editor changes before capturing them.

- Start the actual person's stage before work. Pause unrelated interruptions.
  Different people's concurrent work adds; one person's overlapping work is
  invalid. A heartbeat is a recovery checkpoint, not proof of attention.
- Record condition-specific preparation, review, normal checks/sign-off,
  questions, respondent answering, repair and recheck. Recording the question
  text does not record the respondent's effort; their timer must cover it.
- Pause every active person before a candidate submission. Captured bytes and
  the submission identifier are immutable. Later editor changes do not replace
  what the assessor/checker judged.
- If ordinary verification requires more work, explicitly reopen the same
  assignment with the responsible operator and reason. Retain the prior
  submission/assessment and record the repair/recheck. All work remains under
  one assignment; a new condition or invented participant is not a retry.
- Use unresolved/abandoned when appropriate, with the actual blocker/reason.
  Missing artifacts and unsuccessful work remain evidence; they must not be
  turned into a successful-looking file merely to finish the recorder.
- Declare each planned or observed actor/stage as recorded, legitimately not
  applicable with a reason, or unknown. Unknown remains unknown. Declaration is
  not authentication or proof that somebody truthfully recorded all their time.

The local page supports coverage and explicit continuation. CLI equivalents are
`coverage --assignment FILE --session FILE --actor ID --activity STAGE --coverage
recorded|not_applicable|unknown --reason TEXT` and `reopen --assignment FILE
--session FILE --actor ID --reason TEXT`. Supply the actual coverage/reason;
do not manufacture a complete declaration to remove a report warning.

Restart/reconnect and interrupted intervals require explicit recovery. Uncertain
downtime is not counted as work. Corrections retain the original interval,
correcting operator and reason. Recovered records remain incomplete by default;
the evaluation plan must state their treatment. Do not edit saved JSON to make
coverage complete or a result pass.

Extra blind outcome audit belongs to study-only measurement overhead. It is
separate from normal operational sign-off. The protocol must state which results
are fed back for repair; the blind assessor is not an unlimited answer oracle.

## Check and independently assess the captured result

After submission, run fixed checks only on code trusted for this environment:

```bash
./start -- handoff verify --assignment .scopebench-runs/work/assignment.json --session .scopebench-runs/work/session.json --allow-code-execution --out .scopebench-runs/pilot/checks/automated.json
```

Execution requires opt-in. Restricted syntax/builtins, an empty environment and
a timeout reduce accidental effects; this is not an OS security sandbox. The
current boundary is supported pure Python functions, not arbitrary repositories
or deployment. Unsupported syntax, invalid grader, worker/launch error and
timeout leave quality unknown. A completed required-check failure is different.
Fixed checks cover their declared criteria, not independent human acceptance.
For `verify`, a completed pass or completed task-check failure returns exit 0
with an explicit acceptance result. Unknown checker execution saves its error
record and returns exit 3; invalid command/input returns exit 2. Inspect status
and quality determination rather than treating every non-pass as a task defect.

Prepare an assessor-only packet:

```bash
./start -- handoff assessor-packet --assignment .scopebench-runs/work/assignment.json --session .scopebench-runs/work/session.json --out .scopebench-runs/assessment
```

It contains `packet.json`, `submitted_solution.py` and `criteria.template.json`.
The actual separate assessor examines the captured artifact, task criteria and
rubric. Copy the criteria template to a separate filled file and replace every
null satisfaction value and empty rationale with their real findings. Do not
preselect or generate a human verdict. For observed assessments, `assess`
requires `--criteria FILE`, the actual assessor ID, their accepted/rejected
decision, material-error count and rationale. Save its output in the intended
run's `checks/` directory. Use `assess --help` for the full options.

The optional `--assessment-seconds` records actual study-only audit effort; an
omitted value is unknown, not zero. `--supersedes ID --supersession-reason TEXT`
and `--adjudicates ID` retain explicit correction/adjudication links. Preserve
earlier ratings and follow the planned rule; never select the favorable judgment
or overwrite a rejection.

Use `--independent` only when that assessor is independent of the operational
participants. Identity, conflicts and independence remain supplied declarations.
Each check/assessment must bind the same assignment, session, submission and
artifact it actually examined.
By default the command uses the latest submitted candidate. Use `--submission ID`
on verify/assess/assessor-packet to examine a retained earlier submission. An
earlier rating is not silently applied to a repaired later candidate.

## Report and reproduce

For the sealed run:

```bash
./start -- handoff report --run .scopebench-runs/pilot --out .scopebench-runs/report
./start -- handoff replay .scopebench-runs/report
```

The original explicit `--assignments`, `--sessions` and `--verifications` inputs
remain available. For multi-assignment collection, prefer the sealed run and use
`status` to find missing work rather than excluding it. Keep unrelated packet or
template JSON out of input directories. Import errors should identify the
offending file; fix the recording or retain the documented unknown/invalid state,
not silently skip a difficult case.

Inspect effort by role/stage, measurement overhead, failed/unverified work,
coverage, all assigned attempts, verified completion, material errors,
incorrect acceptance and unresolved/missing outcomes together. Incomplete time
stays a lower bound; a missing assessment is not an error-free result. The
descriptive report cannot choose a statistical winner or establish quality
equivalence. The actual precision/quality/clustered analysis plan remains a
human-methodology dependency after the pilot.

Report provenance identifies available source/build/environment and analysis
fingerprints. Unknown provenance is explicit. Keep the recorded source and
environment for old evidence. Replaying a report checks its accounting; outside
verification also needs permitted task/criteria/checker material, submitted bytes
and actual judgments.

## Privacy and safe failure reports

Before collection, agree participant information, permitted observations, data
access/retention, withdrawal/deletion boundaries and publication terms. Obtain
separate permission for any independent timing observation. Preserve private
originals and an appropriate backup; do not assume public export is permitted.

The run root can contain participant identifiers, private paths, questions,
answers and submitted code. Keep credentials, raw runs and the private identity
mapping out of Git. `.gitignore` is a convenience, not a publication review.

The export owner requires explicit permission for observed evidence:

```bash
./start -- handoff export --report .scopebench-runs/report --work-root .scopebench-runs --permission permission.json --out public-export
```

The permission receipt has this shape. These deliberately inactive values must
be replaced only from actual permission and closure of collection; the exporter
will refuse this blank receipt:

```json
{
  "schema_version": "scopebench.handoff.permission.v1",
  "publication_authorized": false,
  "participant_ids": [],
  "include_interactions": false,
  "include_artifacts": false,
  "include_judgments": false,
  "include_study_material": false,
  "include_collection_plan": false,
  "collection_closed": false,
  "authorization_reference": ""
}
```

For a complete observed export, actual permission must cover every assigned or
planned actor and assessor and all included content categories. Do not release
withheld task/grader material before collection closes. The exporter produces a
derived bundle with disclosed path-field removals and original hashes; private
originals remain unchanged. Review free text and all permitted files before any
publication. The tool does not publish automatically. A fixture export remains a
fixture; a permission file is a supplied declaration, not proof of consent.
The collection plan is a separate permission category because it may contain
private notes; review that free text as well as participant exchanges.

For software failures, use the repository's
[Issues page](https://github.com/petrakol/ScopeBench/issues) with a small sanitized
reproducer: instrument version/source, supported environment, command or action,
expected/actual behavior and non-sensitive fixture data. Never paste credentials,
participant records, private submitted code or sensitive local paths into a
public ticket. If confidential evidence is necessary, ask the maintainer for an
available private route before sharing it; no private address is invented here.

Actual sessions, independent assessment, outside reproduction and any public
record release still require real people and permission. Paid model collection
remains pending. For engineering checks, see [CONTRIBUTING.md](../CONTRIBUTING.md).
