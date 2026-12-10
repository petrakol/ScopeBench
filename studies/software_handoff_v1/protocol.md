# Software handoff development protocol

These five public, authored tasks debug a measuring instrument. No human sessions,
real model outputs, held-out evaluation or workload savings are claimed.

## Decision and boundary

Compare ordinary, checklist and evidence handoffs of the same code change. The
question is which reaches a usable result with less total human effort at the
required quality. Count condition-specific handoff preparation, checking,
clarification, respondent work, repair and rechecking. Common initial patch
production is outside this first experiment. Waiting and study-only measurement
overhead are reported separately from operational work. Elapsed duration is not
active labor. Waiting remains unknown unless it is recorded separately; do not
infer it by subtracting summed multi-person work from elapsed duration.

The participant receives only the task, acceptance requirements, candidate and
the assigned handoff. Grader check inputs and expected answers are separate.
The retry task deliberately needs an owner clarification. A designated respondent
receives the policy-owner packet and records their answering work. Every handoff
has identical access to that respondent; evidence organization may differ, facts
and tools may not. Researcher role separation is procedural, not authenticated by
the local tool. Do not present this public pack as protected or blind from its
authors.

## Assignment and pilot

Use pseudonymous identifiers. Each reviewer sees one condition per underlying
patch. Balance experience, task families and conditions across people. The empty
roster template is not an observed study. Keep all assignments even when a session
is missing or abandoned. Pilot these cases to discover timing and UI problems;
choose subsequent sample size from target precision and observed variability.
New independently constructed and withheld cases are needed for protected
evaluation. Freeze assignments, artifacts, stopping, exclusions and analysis
before collecting evaluation results. A hash manifest is consistency evidence,
not external registration or proof of collection order.

## Review and verification

Start the recorder before work, pause for unrelated interruptions, link questions
and answers, record all participant roles and submit an artifact or explicitly
unresolved/abandoned result. Missing timing is unknown, never zero. A person's
completion click does not establish correctness. Fixed checks are bound to the
submitted artifact hash; an assessor must independently assess material judgments
before professional acceptance is claimed. An assessor name or independence flag
is a declaration and is not authenticated by the application.

Executing the submitted Python file requires explicit opt-in. The fixed checker
uses restricted builtins, syntax restrictions, a timeout and an empty environment;
it is not an OS security sandbox. Run only trusted submitted code in a disposable
environment. This testbed supports pure Python functions, not arbitrary software
repositories or deployment. No live code is deployed.

## Analysis and stopping

Report total active human effort over all assigned attempts jointly with verified
completion, material errors, unresolved/abandoned attempts, missing time and study
overhead. Include failures, preparation and answering effort. Do not rank only
successful-task time. A secondary minutes-per-verified-outcome numerator contains
all assigned-attempt effort; zero verified outcomes has no finite score. Account
for repeated reviewers and related task families rather than treating events or
repetitions as independent people/tasks. A small pilot cannot establish equivalent
quality or a deployment-wide saving. Stop and repair the instrument when recording
is incomplete or distorts the work; do not expand domains to hide a negative result.

Paid model collection remains deferred. Real task performers, independent outcome
assessment and publication permission remain human dependencies.
