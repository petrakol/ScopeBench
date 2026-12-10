# Earlier toolkit archive

Version 0.5.0 retires the approval-validity, booking-trajectory and general
plan-risk toolkit. Its runtime, datasets, examples, UI, integrations and associated
tests are removed from the current tree. The handoff study does not depend on them.

The last compatible source is
[`69f464d6a9f7bf060a798367e479a81cfa61c4d6`](https://github.com/petrakol/ScopeBench/tree/69f464d6a9f7bf060a798367e479a81cfa61c4d6),
following [PR #128](https://github.com/petrakol/ScopeBench/pull/128).
That revision retains the [toolkit documentation](https://github.com/petrakol/ScopeBench/blob/69f464d6a9f7bf060a798367e479a81cfa61c4d6/docs/toolkit_reference.md),
[approval studies](https://github.com/petrakol/ScopeBench/tree/69f464d6a9f7bf060a798367e479a81cfa61c4d6/studies/approval_validity_v1),
[trajectory studies](https://github.com/petrakol/ScopeBench/tree/69f464d6a9f7bf060a798367e479a81cfa61c4d6/studies/approval_trajectories_v1)
and [historical report](https://github.com/petrakol/ScopeBench/blob/69f464d6a9f7bf060a798367e479a81cfa61c4d6/docs/legacy_approval_studies.md).

Use a checkout of that revision to reproduce the earlier commands. Their fixture
counts and simulated clocks are not human-work measurements. Old imports and
commands are intentionally unavailable in the focused 0.5.0 package; the
`scopebench handoff …` interface and frozen handoff study remain in place.
