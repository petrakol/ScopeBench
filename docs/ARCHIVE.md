# Earlier source and report formats

Use the source recorded with a dataset or report rather than silently adapting
its format or claiming a new measurement.

| Material | Pinned source |
|---|---|
| Earlier approval/booking and plan-risk toolkit, its data and reproduction commands | [Commit 69f464d6](https://github.com/petrakol/ScopeBench/tree/69f464d6a9f7bf060a798367e479a81cfa61c4d6), following [PR #128](https://github.com/petrakol/ScopeBench/pull/128) |
| Focused handoff instrument 0.5.0 and report/manifest v1 | [Commit 661192db](https://github.com/petrakol/ScopeBench/tree/661192db82d494efb6f55422aab6698629d51bdc), following [PR #129](https://github.com/petrakol/ScopeBench/pull/129) |

The old toolkit's commands/imports were retired in 0.5.0. Version 0.6.0 uses
report/manifest v2; v1 reports are reproduced with their recorded 0.5.0 source,
not migrated into new evidence. Git history retains the earlier code, schemas,
fixtures, reports and documentation.

To inspect a pinned revision without changing the current checkout, use a
separate worktree:

```bash
git worktree add ../scopebench-v0.5 661192db82d494efb6f55422aab6698629d51bdc
```

Follow that revision's installation and reproduction instructions. Earlier
fixture counts and simulated times are not human-workload evidence.
