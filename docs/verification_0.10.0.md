# Manual verification for 0.10.0

Verified on Linux with the locked runtime and dependencies on 12 December 2026.
The changes span recording, persistence, quality verification, analysis, browser
interfaces and package resources. Complete application acceptance was selected
because those contracts cross several owners. Focused checks also exercised the
reproduced failures through their actual entry points.

## Executed commands

| Command | Result |
|---|---|
| `make check` | Ruff passed. 48 Python files formatted. Mypy passed 27 modules. 579 tests passed on Python 3.11.18 in 30.37 seconds. Frozen-study validation passed. |
| `uv run --isolated --frozen --extra dev --python 3.10.22 python -m pytest -q` | 578 passed and one expected release-helper skip in 31.47 seconds. |
| `make package-check` | Wheel inventory, clean runtime installation, source-distribution rebuild, actual loopback HTTP, trusted verification, unrelated practice, historical resume, repeated quickstart and exact replay passed. |
| `uv run --isolated --frozen --extra dev --python 3.11.18 python scripts/audit_dependencies.py` | No known vulnerabilities reported. |
| `uv run --isolated --frozen --extra dev --python 3.10.22 python scripts/audit_dependencies.py` | No known vulnerabilities reported. |
| `uv lock --check --offline` | Passed. Only the root project version changed in the lock. |
| `uv run --frozen --extra dev python scripts/build_public_demo.py` | Generated the standalone authored example from the maintained template. Local paths are rejected. |
| `git diff --check` | Passed after regenerating the standalone example. |

Package-check and audit elapsed durations were not captured as separate receipts.
The logs completed successfully. Upstream Starlette/httpx and Python 3.10
OpenTelemetry deprecation warnings remain. No GitHub Actions were configured or
triggered by this implementation.

## Native browser acceptance

Used actual Linux WebKitGTK over loopback HTTP and inspected screenshots.
These are automated software fixtures with authored inputs. No participant,
permission, identity, independence or workload-savings observation is asserted.

- Guided public choice, whole-team reveal, exposure gate, quality witness,
  receipt, back/undo, saved state and editable comparison assumptions at 1366,
  390 and 320 pixels. No page overflow was observed.
- Actual `./start --no-open` to its served example and direct practice launch at
  390 pixels. Warm setup presented the workspace address without repeated setup
  logs. The standalone file retained its offline security policy.
- Unrelated practice through policy lookup, deliberately wrong submission,
  repair, successful recheck and saved history at 390 pixels. Historical retry
  practice remains separately tested.
- Planner export and method reuse at 1366 and 390 pixels. An export still
  requires supplied method decisions and reviewer confirmation.
- Recorder start, explicit reveal, in-browser editing, save and active inspection,
  pause retaining preview, capture of exact bytes, actual child verification,
  ordinary sign-off and saved report at 1366 and 390 pixels. Editor state stayed
  visible after saving. Keyboard Tab moved from editor to Save.
- Follow-up chooser persistence across polling, combined criterion/reason,
  private pause/resume, restored input, final review and bound report access.
- Independent CSV preview, person/stage filtering, observer locking, diagnostic,
  exact report companion and preserved corrections at 1366 and 390 pixels.

The maintained Playwright/Chromium runner was updated for the current journeys
and its fixtures were exercised through production setup. Its complete Chromium
command remains unexecuted here. The available Chromium wrapper lacks a native
browser executable. Native Mac, assistive-technology, forced-colors and full
accessibility acceptance remain outstanding in their respective environments.

## Failures found and corrected

The actual browser exposed an offline security policy blocking local launch
requests, and a draft-save response failing to restore the authorized participant
packet. Both were fixed and the affected real browser journeys passed again.
A separate software review reproduced duplicate live practice/planner servers
for one saved run. Saved-directory reuse now preserves the existing process and
URL, with actual subprocess tests and independent software reruns.

Earlier full runs failed or were interrupted while the new default record route
and formatted templates were being integrated. Cancellation and installed-package
fixtures now explicitly select the exploratory task they exercise. Transport
fixtures extract the actual token independently of quotation/formatting, and the
observer warning assertion normalizes whitespace. No denial, persistence or
historical-record assertion was removed to obtain a pass. The final complete
results are listed above.

## Local package hashes

These identify the locally checked artifacts. They are separate from a published
release or authenticated verification service.

```text
7f83cd09eea2fb7f115e078c8d0b90c1e524626b4dedd1be1e6d4086c3bd2b7d  scopebench-0.10.0-py3-none-any.whl
d9208c03f3c11d36a3f1e6aae867dc904424dd9355bce663154df4c71a983e7a  scopebench-0.10.0.tar.gz
514f3abf460bae38226a25c6de78ec995653b669bcb992bdb554a02bf8440cff  uv.lock
```

Both original frozen study packs have no diff. New personal training has its own
version. Old records keep their original interpretation and require their
recorded analysis source for replay. Paid model collection remains pending.
Actual reviewers, measurement validation, protected comparison and outside
reproduction remain human evidence requirements in the audit register.
