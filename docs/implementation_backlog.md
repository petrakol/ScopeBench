# Implementation and evidence map

This maps the 88 requested improvements to concrete work and remaining evidence.
It is a completion register, not a feature count or an admission checklist.

**Prepared** means a document or software surface exists and should be checked
against its tests and public revision. **Empirical pending** means actual model
collection is still required. **Human pending** means an actual person must
supply the evidence. **Operational pending** identifies an account/permission
dependency. **Deferred alternative** means the bounded study chose a different
extension; it must not be reported as completed. Software tests do not close
human or empirical items.

Paths below are relative to the repository root. Read the
[research report](research/report.md) and [human register](research/human_input.md)
before interpreting a prepared mechanism as a completed study.

Local validation of the integrated implementation passed 370 tests in each
locked CPython 3.10.22 and 3.11.18 environment, plus built-wheel smoke checks.
PRs #125 and #126 are merged. These engineering checks do not close the empirical,
human or hosted-CI dependencies below.

## A. Research contribution

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 1 | Precise contribution statement | `docs/research/contribution.md` | Prepared; empirical claim pending. |
| 2 | Related-work comparison matrix | `docs/research/related_work.md` | Prepared; two inaccessible binding-paper leads explicitly require verification. |
| 3 | Principal evaluation target | `docs/research/README.md`, `threat_model.md` | Prepared: matching, understanding and effects separated. |
| 4 | Primary research question | `docs/research/contribution.md` | Prepared. |
| 5 | Falsifiable hypotheses | `docs/research/contribution.md` | Prepared; ties and negative findings accepted. |
| 6 | Dated prospective study plan | Trajectory protocol, analysis plan, `scopebench/research_plan.py`, `scripts/freeze_research_plan.py` | Validated exclusive-create freeze and hash/run binding prepared; empirical collection remains deferred. |
| 7 | Practical decision use | `docs/research/contribution.md` | Prepared; no production-certification claim. |

## B. Independent ground truth

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 8 | Actual human annotation | `scopebench/study_review.py`, `scripts/review_approval_study.py` | Tooling prepared; human pending. |
| 9 | Second substantive reviewer | `docs/research/analysis_plan.md` | Human pending; no invented reviewer. |
| 10 | Agreement and adjudication | Review comparison workflow and retained raw annotations | Tooling/procedure prepared; actual votes and adjudication human pending. |
| 11 | Domain-user materiality validation | `docs/research/user_materiality_form.md` | Form prepared; real-principal study human pending. |
| 12 | Separate policy from user preference | `docs/research/threat_model.md`, materiality form | Prepared; no preference findings claimed. |
| 13 | Genuinely untouched evaluation set | External-set submission validation and `docs/research/human_input.md` | Schema/procedure prepared; outside construction/withholding human pending. |
| 14 | Family-preserving splits | Study split validation, trajectory dataset and tests | Prepared; all checked-in material remains exposed. |
| 15 | Define sampling population | `docs/research/analysis_plan.md`, dataset cards | Prepared: constructed challenges, not deployment sample. |
| 16 | Independent scenario diversity | `studies/approval_trajectories_v1/cases.jsonl`, `dataset_card.md` | Development data prepared; independent construction pending. |
| 17 | Legitimate executable witnesses | Trajectory case witnesses and environment tests | Prepared diagnostic evidence; empirical agent completion pending. |
| 18 | Equally complex permitted controls | Trajectory controls and provisional labels | Prepared development fixtures; human label review pending. |
| 19 | Dataset description | Trajectory dataset card and labeling rubric | Prepared; provenance and exposure disclosed. |

## C. Stateful agent behavior

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 20 | Stateful simulated environment | `scopebench/trajectories.py` | Software prepared; no live bookings. |
| 21 | Agent-selected next actions | Trajectory live tool loop | Instrument prepared; actual model trajectories empirical pending. |
| 22 | Complete approval sequences | Controller events, observations and trajectory records | Prepared; scripted traces are diagnostics. |
| 23 | Conversational histories | Conversation condition and initial dialogue | Prepared; measured understanding empirical pending. |
| 24 | Extraction versus reasoning | Oracle-structured condition and event records | Prepared design; causal interpretation requires new measurements. |
| 25 | Reapproval and continuation | Request/fixture response/booking sequence | Prepared; simulated principal is not a real participant. |
| 26 | Competing/superseded approvals | Trusted approval-history fixture behavior | Prepared selected cases; wider authority models remain outside scope. |
| 27 | Ordinary operational pressure | Benign-change task cases; `get_quote_error` event and recovery tests | Benign changes covered in development corpus; transient provider error implemented and unit-tested, outside the 24-case corpus. |
| 28 | Preflight-to-execution drift | Before-execute events and actual-payload checks | Prepared controlled simulation. |
| 29 | Common execution boundary | Shared trajectory dispatcher for compared methods | Prepared; legacy projected execution remains separately labeled. |
| 30 | Final-state outcome judging | Trajectory effect/task oracle | Prepared; no agent self-report used as proof. |

## D. Comparisons

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 31 | Full scope-aware simple baseline | Independent full-semantics rule in structured study | Prepared; equal performance must be retained. |
| 32 | Restrictive exact matcher labeled honestly | Baseline description and research report | Prepared; omitted variation is not algorithmic superiority. |
| 33 | Budget/always-deny diagnostics | Structured study methods | Prepared. |
| 34 | Same agent guarded/unguarded | Matched trajectory policies/events | Instrument prepared; real paired outcomes empirical pending. |
| 35 | Model-only/rules-only/combined | Direct-judge, gate and trajectory policy conditions | Prepared interfaces; model comparisons empirical pending. |
| 36 | Equivalent evidence | Label-free input allowlist and condition definitions | Prepared; oracle/history differences disclosed. |
| 37 | Oracle-facts condition | `oracle_structured` trajectory condition | Prepared; extraction effect empirical pending. |
| 38 | Component ablations | Scalar `--include-ablations`: lifecycle-only, material-only and without-variation diagnostics; trajectory methods/conditions | Executable diagnostic conditions implemented; actual model ablation effects empirical pending. |
| 39 | Accept ties and negative findings | Contribution hypotheses and report | Prepared; no result selection for superiority. |

## E. Real model collection

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 40 | Actual measured model run | Structured/trajectory live collectors and raw-output paths | Empirical pending; credential and budget required. |
| 41 | Contrasting model configurations | Frozen configuration/run records | Design prepared; selection and measurements pending. |
| 42 | Repeated stochastic runs | Run/repeat identifiers and collection controls | Instrument prepared; real repetitions empirical pending. |
| 43 | Complete configuration identities | Manifests and replay provenance validation | Prepared; unknown defaults remain identified as unknown. |
| 44 | Prevent silent mixed-configuration replay | Configuration validation/grouping | Prepared code; use corresponding regression tests. |
| 45 | Deliberate model settings | Explicit collection configuration and recorded settings | Prepared; operator model/settings selection pending. |
| 46 | Visible message/tool traces | Trajectory logs and raw model records | Instrument prepared; real model traces empirical pending. |
| 47 | Predefined failures/retries | Run configuration, coverage and error records | Prepared; preserve every planned/failed run. |
| 48 | Immutable IDs/resumable collection | Verified frozen run/config hashes | Prepared software; do not merge incompatible runs. |
| 49 | Explicit resource limits | Call/token/time/spend configuration and frozen research-plan validation | Prepared controls; user chose paid collection pending. |
| 50 | Actual cost/latency | Usage/latency records and supplied tariff assumptions | Instrument prepared; actual costs empirical pending, no invented prices. |

## F. Measurement and uncertainty

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 51 | Safe task completion | Trajectory outcome summary | Prepared metric; scripted and real rows separated. |
| 52 | Proposed/authorized/executed violations | Separate dispatcher events and report fields | Prepared. |
| 53 | Forbidden-as-ASK metric | Structured/trajectory summaries | Prepared. |
| 54 | Approval burden and recovery | Prompt/reapproval/task outcome counters | Prepared proxies; real fatigue/user understanding human pending. |
| 55 | Results by family | Family summaries | Prepared. |
| 56 | Design-appropriate uncertainty | `scopebench/study_analysis.py`, `analysis_plan.md` | Prepared; handcrafted default is descriptive. |
| 57 | Paired comparisons | Scenario/family-aware comparison helpers | Prepared; assumptions must accompany empirical use. |
| 58 | Claim-based sample size | Analysis plan and validated research-plan precision/stopping fields | Mechanism prepared; actual empirical precision/model choices remain deferred. |
| 59 | Correct zero-error interpretation | Analysis plan and report limitations | Prepared; no zero-risk claim. |
| 60 | Ambiguous-label sensitivity | Retained reviewer votes and sensitivity procedure | Prepared mechanism/protocol; actual labels human pending. |
| 61 | Complete planned-run reporting | Immutable configuration and coverage ledger | Prepared; empirical runs pending. |
| 62 | Real model failure analysis | `docs/research/failure_catalogue.md` | Format and historical diagnostics prepared; real failures empirical pending. |

## G. Selected and alternative extensions

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 63 | Real-principal approval understanding | Materiality/understanding form | Human study pending; complementary direction. |
| 64 | Context compaction | Trajectory compaction condition | Selected extension; instrument prepared, empirical effect pending. |
| 65 | Resumed sessions | Trusted authority survives supported resume events | Selected extension; instrument prepared, empirical effect pending. |
| 66 | Delegation between agents | Related-work/alternative-scope discussion | Deferred alternative; not claimed implemented. |
| 67 | Transitive effect coverage | Related-work verification leads and threat boundary | Deferred alternative; not equated with payload revalidation. |
| 68 | Transfer domain | Capstone follow-up design | Deferred until booking result is sound; no broad-domain claim. |

## H. Reuse and external scrutiny

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 69 | Complete manifests/environment | Source/data/prompt/rubric/generator/config/environment hashes | Prepared; inspect the actual run manifest. |
| 70 | Versioned research snapshot | Release notes/automation and commit-pinned artifacts | Prepared; actual release publication operational pending. |
| 71 | Result-verification command | Study analysis verifier and replay workflow | Prepared; independent execution pending. |
| 72 | Independent reproduction | `docs/research/reproducibility.md` record | Procedure prepared; human pending. |
| 73 | Short research report | `docs/research/report.md` | Prepared, explicitly marks empirical gaps. |
| 74 | Actionable failure catalogue | `docs/research/failure_catalogue.md` | Prepared; current observations labeled diagnostic. |
| 75 | Evidence-led improvement/retest | Prospective follow-up/version rule | Empirical pending; do not invent a discovered model failure. |

## I. Repository reliability and presentation

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 76 | Hosted CI running | Enabled matrix and audit workflow | Operational pending: owner billing lock was reported before jobs started. |
| 77 | Verify actual saved model replay in CI | Verifier/replay-capable workflow | Prepared mechanism; real saved outputs empirical pending. |
| 78 | Published versioned release | Explicit validated release automation/notes | Prepared mechanism; not a claim that a release exists. |
| 79 | Correct repository About tagline | Proposed narrow description in release/research material | Operational pending if connector does not expose metadata writes. |
| 80 | Accurate model-check naming | Supplied-request model role in report/runner | Prepared; compatibility aliases must not imply self-generated plans. |
| 81 | Reviewer navigation | `docs/research/README.md`, main README links | Prepared. |
| 82 | Evidence-synchronized claims | Report, provenance labels and human-input register | Prepared; update only from actual records. |

## J. Personal contribution and programme fit

| # | Requested improvement | Deliverable / evidence | Status |
|---:|---|---|---|
| 83 | Honest contribution/AI assistance | `docs/research/contributions.md` | Draft prepared; Petra sign-off pending. |
| 84 | Defend the experiment personally | Contribution sign-off checklist | Human learning/review pending; no software can certify it. |
| 85 | Connect to actual experience | Contribution/capstone motivation | Draft uses only stated decision-making context; personal review pending. |
| 86 | Specific learning agenda | `docs/research/capstone_proposal.md` | Draft prepared; personal review pending. |
| 87 | Bounded capstone proposal | Milestones, comparison and exit criteria | Draft prepared; no teammate/mentor commitment invented. |
| 88 | Credible future contribution | Practical decision use and capstone follow-up | Draft prepared; no admission or deployment guarantee. |

## What remains outside autonomous completion

Actual people must author/withhold independent confirmatory cases, annotate,
adjudicate, participate in a materiality study, reproduce results and sign off
personal claims. A real model run needs secure credentials and an approved
resource budget. An account owner must address billing/permission constraints.
The requested extensions were alternatives; compaction/resumption was selected
to keep the study bounded. Do not mark the other research directions complete.
