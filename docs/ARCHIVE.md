# Earlier source and report formats

Use the source recorded with a dataset or report rather than silently adapting
its format or claiming a new measurement.

| Material | Pinned source |
|---|---|
| Earlier approval/booking and plan-risk toolkit, its data and reproduction commands | [Commit 69f464d6](https://github.com/petrakol/ScopeBench/tree/69f464d6a9f7bf060a798367e479a81cfa61c4d6), following [PR #128](https://github.com/petrakol/ScopeBench/pull/128) |
| Focused handoff instrument 0.5.0 and report/manifest v1 | [Commit 661192db](https://github.com/petrakol/ScopeBench/tree/661192db82d494efb6f55422aab6698629d51bdc), following [PR #129](https://github.com/petrakol/ScopeBench/pull/129) |
| Instrument 0.6.2, session v1 and report/manifest v2 | [Commit 99067ac1](https://github.com/petrakol/ScopeBench/tree/99067ac1769b481121842f9d2d03e782a1e2dc3c), following [PR #132](https://github.com/petrakol/ScopeBench/pull/132) |

The old toolkit's commands/imports were retired in 0.5.0. Versions 0.6.x use
report/manifest v2; 0.7.0 introduces session v2 and report/manifest v3. Reproduce
older records with their recorded source. Do not silently add coverage,
submission links, provenance or judgments that were never observed. Git history
retains the earlier code, schemas, fixtures, reports and documentation.

To inspect a pinned revision without changing the current checkout, use a
separate worktree:

```bash
git worktree add ../scopebench-v0.5 661192db82d494efb6f55422aab6698629d51bdc
```

Follow that revision's installation and reproduction instructions. Earlier
fixture counts and simulated times are not human-workload evidence.
