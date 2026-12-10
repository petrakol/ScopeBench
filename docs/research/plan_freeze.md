> **Historical approval-study procedure.** This document describes the earlier
> approval/booking research. The current handoff study starts in the
> [research guide](README.md) and [software-handoff protocol](../../studies/software_handoff_v1/protocol.md).
> Its content and records are not observations of human handoff effort.

# Prospective plan freeze

`scopebench.research_plan` validates a prospective plan and writes a new,
hash-bound manifest. It records exact study/rubric/prompt files, code/scripts and
locked environment, configuration IDs, hypotheses, outcomes, analysis units and
resource/stopping rules. Creation refuses an existing output file.

A consistency manifest is a **frozen protocol candidate**, not independently
registered research. It does not authenticate a person, prove withholding or
collection order, or authorize spending. Preserve its immutable commit before
new collection if using it as a prospective protocol record.

## Diagnostic plan

The [scripted template](diagnostic_plan.template.json) contains zero-cost
instrument settings. Replace the source binding with the actual public code
commit at which the study will run:

```bash
python scripts/freeze_research_plan.py freeze --plan docs/research/diagnostic_plan.template.json --study-dir studies/approval_trajectories_v1 --source-commit ACTUAL_FULL_CODE_SHA --out /tmp/diagnostic-plan.json
python scripts/freeze_research_plan.py verify --manifest /tmp/diagnostic-plan.json --study-dir studies/approval_trajectories_v1 --config-id scripted-scopebench-conversation --mode scripted
python scripts/run_trajectory_study.py --mode scripted --condition conversation --method scopebench --witness authorized --plan-manifest /tmp/diagnostic-plan.json --plan-config-id scripted-scopebench-conversation --out /tmp/diagnostic-plan-run
```

The template's missing source SHA deliberately prevents freezing it without an
explicit binding. If the plan omits `frozen_at`, the freezer records the actual
current time. A supplied declared time is validated and preserved, separately
from the tool's actual freeze time. Neither timestamp proves independent
registration.

Verification fails if source, environment, study files, rubric, prompt or plan
content change. The public source commit is a declared identifier accompanied
by authoritative file hashes; the software does not query GitHub to authenticate
that declaration.

## Bind actual run parameters

Both study runners accept `--plan-manifest` and `--plan-config-id`. They check
the frozen study and source plus actual configuration before creating a result
directory or making model calls. Matching runs retain the plan and record
`verified_frozen_plan_candidate` in the report and manifest. Runs without a plan
remain explicitly exploratory. A mismatch fails rather than weakening a plan to
fit a run.

The runners call `verify_plan_manifest(..., expected_run=...)`. The mapping
supports configuration fields `provider`, `model`, `harness`,
`condition`, `method`, `settings`, plus plan fields `collection_mode`,
`repetitions`, `selected_families` and a subset of named `limits`. Unknown keys
are rejected, and every supplied field must match the frozen plan exactly.

Supply all relevant actual parameters. The result explicitly identifies the
fields checked and that binding covers **supplied fields only**; an empty map
does not verify a run. A valid plan file without actual-parameter checks does not
establish that a later experiment followed it. The CLI verifier accepts a JSON
mapping through `--actual-run` for the same check.

The structured runner identifies its harness as `scopebench.scalar_study`,
condition as `structured_request`, and method as `all_methods`. Its settings bind
the split, ablation choice, model settings and complete collection configuration.
The trajectory runner binds `scopebench.trajectories`, the selected condition,
method, witness or model settings, maximum steps and any model-gate configuration.
Both bind selected families, repetitions and effective resource limits. Offline
and scripted policies have zero API calls, tokens and spend. A frozen live plan
requires explicit provider/model metadata and an actual configured spend cap;
an unknown model identity cannot satisfy a named-model plan.

## Empirical plan remains unfilled

The checked-in [diagnostic consistency example](../../studies/approval_trajectories_v1/plans/diagnostic.json)
binds the actual public code commit and frozen trajectory inputs. Verification
and a matching zero-call scripted run succeeded locally. This is a software
exercise, separate from the exploratory reference runs; it is not an empirical
preregistration or independent evidence about collection order.

The [empirical template](run_plan.template.json) deliberately leaves model IDs,
families, repetition/precision choices and resource limits unfilled. It fails
validation until the actual operator supplies them. Petra chose to defer paid
collection and arrange reviewers later, so no empirical freeze or model run is
claimed. The freezing mechanism does not create an additional approval step or
replace an authorization already given in the working session.
