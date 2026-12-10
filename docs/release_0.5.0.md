# ScopeBench 0.5.0: focused handoff instrument

This cleanup removes the superseded approval and plan-risk toolkit so that the
repository contains one research instrument: human work through a verified,
usable software-change handoff.

## Removed

- Approval and booking-trajectory engines, policy backends and risk scoring.
- The general server/workbench, templates, plugins, integrations and tracing.
- Their examples, datasets, frozen diagnostics, scripts and tests.
- Documentation, tutorials and notebooks for those retired interfaces.
- Direct runtime requirements used only by the retired toolkit.

This is an intentional compatibility break for the old commands and imports.
Their last compatible source and reproduction material remain available through
the [archive](legacy_approval_studies.md); Git history is not deleted.

## Retained

The `scopebench handoff …` commands, software-handoff development study, local
recorder, outcome assessment, artifact bindings and offline report replay remain.
Handoff module and study paths stay fixed so saved handoff reports can be checked
against their recorded source hashes. Packaging, CI and installed-wheel checks
cover the focused instrument.

This cleanup does not establish a workload improvement. Actual reviewer sessions,
independent acceptance, protected evaluation and outside reproduction remain
pending. Paid model collection stays deferred. Local validation, hosted CI and
an actually published release remain separate evidence.

See the [cleanup validation record](../studies/validation/v0.5.0/cleanup-validation.json)
for the tests, saved-report replay and unchanged artifact hashes.
