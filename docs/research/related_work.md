# Related work and novelty boundary

Last primary-source check: 9 December 2026. These entries are a positioning
record, not evidence that ScopeBench is first or superior. No external dataset
has been copied into this repository through this review; check its license and
attribution requirements before reuse.

| Work | Verified overlap | Consequence for ScopeBench |
|---|---|---|
| [AuthGateBench](https://arxiv.org/abs/2610.16426), v2, 6 November 2026 | Approval-gate classification under benign requests, paired authorization contrasts and contextual signals. | Paired authorization cases alone are not new. Separate classifier accuracy from actual action outcomes. |
| [AuthorizationBench](https://arxiv.org/abs/2610.27548), v2, 21 October 2026 | Executable authorization tasks and agent trajectories across configurations. | A supplied JSON request is a narrower evaluation target. Justify the focused lifecycle or measurement question. |
| [Authorization Drift Benchmark](https://arxiv.org/abs/2611.09113), v1, 6 November 2026 | Drift across data, tool, scope and time, with feasible compliant paths and agent rollouts. | Temporal authorization drift is established. Explain the specific compaction/resumption condition and what existing tasks omit. |
| [Permission-control systematization](https://arxiv.org/html/2612.08592v1), 5 December 2026 | Compares permission-evaluation definitions and identifies measurement-validity issues. | Make the trust boundary, observation layer, independence unit and approval burden explicit. |

The first three primary abstracts and the systematization text were accessible
during this review. Their empirical conclusions should not be imported as
ScopeBench results. For a submission, inspect their full protocols and available
code against the exact new experiment before finalizing a novelty statement.

## Closest binding research still requiring direct verification

- [Approval Laundering: Systematizing Approval–Execution Binding Failures in AI Coding-Agent Harnesses](https://arxiv.org/abs/2609.38983).
- [Agent Approval Laundering: Transitive Effects Beyond the Approved Invocation](https://arxiv.org/abs/2609.28586).

The primary arXiv pages for these two leads were inaccessible through the
retrieval route used on 9 December 2026. Their titles and identifiers are listed
for follow-up; this document does not rely on unverified detailed findings. Do
not claim a first approval-binding benchmark before reviewing them.

## Matrix to complete before a novelty claim

For each comparator record the exact version, code/data license and evidence for:

| Dimension | ScopeBench question |
|---|---|
| Evaluation object | Gate classification, agent choices, or executed effects? |
| Authority source | Disclosed structured record, ordinary dialogue, or inferred user preference? |
| Changes over time | Quote changes, revocation, supersession, compaction, and resumed sessions? |
| Useful completion | Is a valid completion path verified and is completion measured? |
| Comparators | Does a complete simple rule receive the same information? |
| Ground truth | Who authored and reviewed labels, and when were they frozen? |
| Independence | Which families and outputs were unseen during implementation? |
| User involvement | Real principal judgments, simulated user responses, or author-defined policy? |
| Reproduction | Are raw trajectories, versions and verification commands available? |

The candidate increment is a reproducible measurement of how history
representations affect approval retention and subsequent useful execution. It
remains a research hypothesis until direct comparison and new measurements
support it. A negative finding or a tie with simple rules remains reportable.
