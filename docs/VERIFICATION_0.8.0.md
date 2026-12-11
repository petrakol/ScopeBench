# 0.8.0 software verification record

11 December 2026. These are manual software checks with synthetic inputs, not
participant observations, model runs, authenticated identity or measured savings.

## Exact source

- Implementation: [PR #143](https://github.com/petrakol/ScopeBench/pull/143).
- Merged source: [`ca5b474110c6c94e37080570675916d42f2ab13e`](https://github.com/petrakol/ScopeBench/tree/ca5b474110c6c94e37080570675916d42f2ab13e).
- Reviewed Git tree: `0783c757f6ea60f53cb3ce0c8014bdf86232c11e`.
- The connector-created tree and merged main tree were both checked against the
  exact staged source used for verification. This follow-up adds documentation
  only; executable sources, tests, configuration and package inputs are unchanged.
- Package version: 0.8.0. This source is release preparation, not a published tag
  or release. New report/manifest v4 binds capture time and assessment attempts.

## Commands and observed results

The change crosses session persistence, analysis, recording transport, UI and
packaging, so complete acceptance was selected. Commands ran on Linux with the
locked environments. Wall times below are local check timings, not human work.

| Check | Result | Elapsed |
|---|---|---|
| `make check`, Python 3.11.18 | Ruff clean, 39 formatted files, 21 typed modules; 459 tests; frozen-study validation passed | 27.17 s pytest; 28.47 s command |
| `uv run --isolated --frozen --extra dev --python 3.10.22 python -m pytest -q` | 458 passed, one expected release-helper skip | 30.52 s pytest; 31.58 s command |
| `make package-check` | Clean installed wheel and source rebuild; runtime-only imports/resources, real TCP, v4 snapshots, summaries, practice/demo/replay passed | 18.98 s |
| `uv run --isolated --frozen --extra dev --python 3.11.18 python scripts/audit_dependencies.py` | No known vulnerabilities reported | 8.11 s |
| `uv run --isolated --frozen --extra dev --python 3.10.22 python scripts/audit_dependencies.py` | No known vulnerabilities reported | 6.99 s |
| `uv lock --check --offline` | Existing resolved graph valid; only root project version changed | Passed |
| `git diff --check` and active Markdown file-link check | Whitespace clean; local documentation targets resolve | Passed |

Upstream Starlette/httpx and Python-3.10 OpenTelemetry deprecation warnings
remain. The initial offline re-resolution could not access uncached registry
metadata. No dependency upgrade was introduced: the existing graph was retained
and the final locked checks passed. Focused integration failures were corrected
before the complete runs above.

## Actual entry-point and protocol checks

An independent actual launcher/PTY/TCP journey passed in 4.41 s:

1. `./start practice --no-open`: cap 1 failed 2/6; cap 30 passed 6/6; both
   submissions, receipt and later reopen retained their evidence.
2. `./start record --no-open --plan …`: a temporary synthetic roster, external
   editor bytes, capture, original-operation retry and immutable post-capture
   artifact were exercised. Ctrl-C published v4 evidence and a summary.
3. `./start finish …`: fixed checks passed, linked submission retained.
4. `./start assess …`: SIGINT after a criterion retained the finding, bound
   draft and immutable timed receipt. Relaunch completed the same attempt with
   both segments in the new snapshot. Summary and replay entry points passed.

All identities, answers and plans in this journey were synthetic software-test
inputs, with independence false. Temporary recordings, process groups and
listeners were removed. The harness initially needed signal-inheritance and
fixture/glob corrections; those were harness issues, not passing product claims.

Actual subprocess/TCP cases also proved the single-server lease: the second
console is refused without rewriting evidence, the first remains writable,
a crash releases the lease, and reopening requires recovery. Protocol coverage
includes stale pages, bounded malformed inputs, uncertainty, original-operation
reconciliation and an OS-lock race across artifact capture and event commit.

The actual recorder page script ran against the production TCP server using a
temporary DOM harness (17.85 s): draft/context/storage refusal, page takeover,
refresh/server-restart pending reconciliation, stalled GET/POST, corrections,
receipts and focus wiring passed. Practice script syntax and state/protocol
checks passed separately. DOM wiring is not native browser appearance.

For the declared five-minute/few-attempt practice workload, the same 81 v2
checkpoints used 2,682,118 bytes. The paired latest-ten dispatch-plus-state median
was 53.414 ms before the unchanged-history validation cache and 21.012 ms after;
finished state read was 21.334 ms versus 5.618 ms. These local controlled results
justify the bounded optimization; they do not establish participant burden.

## Local build and frozen-data checksums

These are the inspected local build artifacts, not downloadable release assets.
Archive timestamps can make a later build differ byte-for-byte; source/resource
inventory, runtime behavior and frozen evidence are separately checked.

| File | SHA-256 |
|---|---|
| `scopebench-0.8.0-py3-none-any.whl` | `9324eb933c682fbdce8fb07d49cbc8459415841de48f901c5908398931f998dc` |
| `scopebench-0.8.0.tar.gz` | `b81eb3fa2fe599e00f221a736e2f5475ac899d16a30a831300af21a09f352969` |
| `uv.lock` | `f551be6298eddf4490033e355ed064cee169ea30da14aa4d9be50c07a8e7f2cd` |
| v1 freeze manifest | `a92a80a9e927fbed7f4602a22de8a9632f6c9132f0f679955fba9932da9bb27d` |
| Pilot v2 freeze manifest | `556d98fed597487d285dabdfb16860963e348d84f586a4fefd9549f627a93d3f` |

Both task packs are byte-identical to the base revision. The manual
`release_receipt.py` also generated an unsigned local checksum/validation receipt
bound to the merged source and PR reference. A receipt records supplied claims
and checksums; it does not authenticate execution or authorize publication.

## Pending checks and human input

- Native visual, keyboard and assistive-technology acceptance is blocked here:
  `chromium --version` exits 127 because its installed wrapper has no binary.
  The earlier official browser download returned 403. The expanded optional
  checker is authored, not natively executed in this environment.
- Actual intended-platform acceptance is needed before collection on that
  platform. Mac claims require Mac checks; an accepted Linux pilot need not
  await Mac-specific polish. Follow the [native procedure](../CONTRIBUTING.md#native-mac-acceptance-of-this-delivery).
- Actual release publication remains pending that acceptance. No tag or release
  was published. Use the existing exact-source guard and immutable publication
  checks once the accepted scope is established.
- Actual practitioner/method decisions, permission, participant/reference data,
  protected tasks and outside reconstruction remain outstanding. The later
  comparison analysis awaits its actual frozen specification.

[READINESS.md](READINESS.md) and [the task tracker](TASKS_2026-12-11.md) make those
handoffs concrete. Paid model collection stays pending. No Actions or automatic
Dependabot updates were added, restored or triggered.
