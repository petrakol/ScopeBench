# Manual verification of the connected workflow

This receipt covers the 12 December 2026 end-to-end software delivery from main
`630bd15b4d74e567c811a837af6dd82829780f08`. The implementing PR identifies the
reviewed commit/tree. The runtime package is 0.9.0. Neither a release tag nor a
human study is claimed by this record.

## Automated software acceptance

| Selection | Observed result |
|---|---|
| `make check` | Static checks passed, 482 tests passed on Python 3.11.18 in 23.37 seconds, frozen study validated. |
| Full pytest on Python 3.10.22 | 481 passed, one expected release-helper skip, in 25.47 seconds. |
| Final affected recorder/assessment selection | 105 passed on 3.11.18 in 10.46 seconds and 105 on 3.10.22 in 11.11 seconds, following bounded UI/shutdown corrections. |
| Final timed-preflight assessment selection | 37 passed on 3.11.18 in 2.79 seconds and 37 on 3.10.22 in 3.29 seconds. |
| `make static` | Ruff, formatting and mypy passed. 43 formatted files and 25 typed source modules. |
| `make package-check` | Clean runtime wheel installation, actual HTTP, trusted verification, practice save/resume, repeat-safe example, summary/replay and source-distribution rebuild passed on the settled source in 12.72 seconds. |
| Locked dependency audits | Both Python 3.11.18 and 3.10.22 reported no known vulnerabilities. |
| `uv lock --check --offline` | Passed. Only project version metadata changed in the lockfile. |

Later focused verification and any source corrections are recorded in the
implementation ledger. Upstream httpx/Starlette and Python 3.10 telemetry
deprecation warnings remain. One temporary verification command used an absent
`/usr/bin/time`; it did not launch the application. The actual cold-start test
was then timed through Python and passed.

The last measurement correction moves browser code inspection, execution consent,
check inspection and the sign-off decision inside the actual operator's timed
verification interval. Refusal/cancel preserves the interval and original capture,
creates no checker record and publishes a new snapshot. Terminal opt-out remains
read-only. Three regression cases were added after the 482-test full run; final
focused assessment acceptance covers those and the existing owner. The final
package acceptance rebuilds the exact settled source.

## Actual entry points and native browser

All sessions in these checks used explicitly synthetic people, declarations and
times in temporary directories. They are software fixtures, never participant
observations. The listeners were closed and temporary private recordings removed.

- A cold `./start --no-open` installed its isolated runtime, generated the retry
  example and replayed the canonical evidence in 10.16 seconds on Linux.
- An independent actual CLI and loopback HTTP journey exercised plan save/export,
  planned multi-person recording, a defective capture, 19/23 checks, linked clean
  repair, 23/23 checks, independent-assessor declarations and criterion findings,
  coverage, a fresh summary/report/replay and the locked reference diagnostic.
  Four submissions remained in one assignment and original artifact bytes stayed
  unchanged. The journey passed in 4.60 seconds before the final timing refinement.
- Native Linux WebKitGTK checked the generated demo at 320, 768 and 1280 pixels,
  with 63 interaction/layout assertions at each width, including hypothetical
  comparison, retained versions and original accounting/replay.
- Practice at 1360 and 390 pixels exercised the saved unresolved 30-second draft,
  cancellation without submission, explicit six-check capture and finish.
- Planner at 320 and 1280 pixels exercised error focus, adding people/stages,
  durable save, reviewed export and refresh with scope confirmation cleared.
- Recorder at 320, 390 and 1280 pixels exercised deliberate task reveal, pause,
  clearing task content and paused file preview. Real HTTP regressions covered
  changed-since-preview refusal, concurrent editor writes and exact capture bytes.
- Observer worksheet at 360 and 1280 pixels exercised blank values, an omitted
  owner, save, explicit immutable lock and readable repair-required diagnostic.
- Browser verification and assessment at 390 and 1280 pixels exercised prompts,
  criterion findings, exact judgment, fresh report and summary access. A first
  narrow helper launch timed out before page load. Its isolated retry passed.
- Summary appearance and overflow were inspected at 390 and 1280 pixels.

Screenshots were inspected locally. This is native Linux WebKit coverage of the
listed states. The optional Chromium Playwright checker was updated but was not
run because its Chromium binary is unavailable. Native Mac, assistive technology
and observation of first-time users remain pending. No human measurement
validity, consent, independence, workload savings or outside reproduction is
established by these software checks.

## Preserved boundaries

Both frozen task packs are byte-for-byte unchanged. Their freeze-manifest SHA-256
values remain `a92a80a9e927fbed7f4602a22de8a9632f6c9132f0f679955fba9932da9bb27d`
(v1) and `556d98fed597487d285dabdfb16860963e348d84f586a4fefd9549f627a93d3f`
(pilot v2). Session/practice v2 and report/manifest v4 are unchanged. GitHub Actions
and automatic Dependabot updates remain absent. Paid model collection is pending.
