# Complete browser and pilot continuity verification

Reviewed source is
[`320ee45f1671c56edabfdc9d070d61fde0925807`](https://github.com/petrakol/ScopeBench/commit/320ee45f1671c56edabfdc9d070d61fde0925807),
with a clean checkout during the successful browser run. Application source
remained unchanged throughout acceptance. A following documentation commit adds
this record and the captured JSON receipt. The changes are in
[PR 148](https://github.com/petrakol/ScopeBench/pull/148).

These are software fixtures and actual browser interactions. They do not supply
participant observations, authenticated independence or a workload-savings result.

## Executed acceptance

The scope includes persistence, planner launch identity, shared navigation,
recording recovery, browser interactions and package resources. Complete manual
acceptance was selected because these contracts cross multiple existing owners.

| Command | Executed result |
|---|---|
| `make check` | Ruff passed. 48 Python files formatted. Mypy passed 27 modules. Python 3.11.18 passed 601 tests in 68.18 seconds. Frozen-study validation passed. |
| `uv run --isolated --frozen --extra dev --python 3.10.22 python -m pytest -q` | 600 passed and one expected release-helper skip in 73.75 seconds. |
| `make package-check` | Clean wheel installation, source rebuild, three frozen inventories, actual local HTTP, trusted verification, unrelated practice, historical resume and replay passed. |
| Locked dependency audit on Python 3.11.18 | No known vulnerabilities reported. |
| Locked dependency audit on Python 3.10.22 | No known vulnerabilities reported. |
| Complete `scripts/check_browser.py` command | Native Chromium passed 34 journey checks with 36 desktop/mobile screenshots in 31.86 seconds. |
| Focused planner and return navigation | 47 record/workspace tests passed in 12.10 seconds. Native Chromium checked refresh, earlier-version selection, selected method reuse and returning to the actual workspace. |
| Release helpers and wheel inventory | 31 release tests passed on Python 3.11. Python 3.10 passed 30 plus one expected skip. Four affected inventory tests passed. |

The full runs used concurrent isolated test/package processes. Package-check and
dependency audit elapsed times were not captured separately. Existing upstream
Starlette/httpx and Python 3.10 OpenTelemetry deprecation warnings remain.

## Native browser evidence

The [machine-readable receipt](acceptance/chromium_2026-12-12.json) records the
clean source, 87 source/resource hashes, lock hash, runner hash, exact executable
hash, runtime versions and all screenshot hashes and sizes. The application
source is checked again before success is recorded. A changed-source run is
retained as incomplete and must be rerun.

The successful browser was the official Debian Chromium headless shell
156.0.8078.149, controlled through Playwright 1.62.0 on Linux x86_64 with Python
3.11.18. Headless rendering is recorded explicitly. Desktop checks used
1440 × 1100 and phone checks used 390 × 844. Screenshots were inspected for
readability, layout and clipping. No JavaScript error or page overflow occurred.

The exact successful command was run from the repository root. Output was retained
in `.scopebench-runs/chromium-final-320ee45.log` and the exit status was 0.

```sh
uv run --frozen --extra dev --with playwright==1.62.0 python scripts/check_browser.py \
  --chromium /workspace/scratch/b3caf70fb75d/browser-tools/chromium/usr/lib/chromium/chromium-headless-shell \
  --out .scopebench-runs/chromium-final-320ee45
```

Playwright was supplied temporarily in the acceptance environment. It is not a
new project or runtime dependency. No PYTHONPATH override was used.

The run exercised the recorder through browser editing, active inspection,
pausing, exact capture, takeover and recovery; failed/repaired practice and
historical resume; planner confirmation and method reuse; combined assessor
findings and private draft recovery; observer CSV preview, locking, bound report
inspection and a preserved correction; the public example, report and keyboard
focus paths. Screenshot hashes identify the captured output. Clocks and live
interval displays do not promise identical pixels on a later run.

The default Chromium wrapper lacked its executable. The official Playwright
browser download returned HTTP 403. Native browser packages were then obtained
through the configured signed Debian snapshot package source, using normal apt
signature/hash validation and extraction into scratch. A desktop Chromium launch
could not create its profile socket under the environment's permissions. The
official headless shell ran within those permissions. No network restrictions
were weakened and no system browser or repository dependency was changed.

```text
Debian source
https://snapshot.debian.org/archive/debian-security/20261211T020000Z
trixie-security/main

Packages
chromium-headless-shell 156.0.8078.149-1~deb13u1
chromium-common 156.0.8078.149-1~deb13u1

Package SHA-256
69e83eee93fb1d87e8a8886f8730fc1749c1179d5560fe1fddd6d91b43e6a267  chromium-headless-shell .deb
e2fc6da8ca5ca6687f22335ab1033a345b8ca5e9035c51f35b7ba5c4e97110e3  chromium-common .deb

Executable SHA-256
0439941c32889526ea77360a5c9bce63ab008bf13244aed5fb0c775d373b7ef4

Browser receipt SHA-256
a22fdb61dca7a3a18221be9137afb4a068da23206529b3ae67858aaefd9c8ebc
```

## Corrections established by the actual flows

A planner refresh previously lost its reviewed export controls. Exports now
retain the plan hash and original worksheet. After restart, a version resumes
its existing sealed assignment. Changed, linked, incomplete or ambiguous launch
artifacts are refused without silently creating replacements. Legacy v1 exports
remain inspectable and require a newly reviewed version for launch.

Verification and assessment previously used distinct child-process keys despite
sharing one exclusive follow-up owner. They now reuse the chooser, while the
in-page actions retain their role and privacy checks. Child pages link back to
a validated local workspace and remind users to pause active work first.

The real browser exposed a hidden recovered-time warning during in-progress
work and a correction save message still describing unsaved work. Both are
fixed. Criteria and available evidence now render as semantic lists. Earlier
failed or source-changing browser runs were not counted as passes. Stale harness
expectations were corrected to open the actual history and resume controls while
retaining their evidence assertions.

Release checks resolve annotated tags to their underlying commit and refuse
wrong targets or invalid chains. Release receipts v2 bind all three frozen
study/training manifests and accurately identify the receipt environment.
Historical receipts and all frozen study bytes remain unchanged.

## Local artifacts and remaining limits

The package-check artifacts have these hashes. Actual publication must use the
final merged source and a fresh release receipt. An unsigned receipt records its
supplied reference and hashes. It cannot authenticate that a human review took
place.

```text
bd98229cd6e4a5c761aba0145a506f413989c97dc1cbd7817e7c26ecdc7b66df  scopebench-0.10.0-py3-none-any.whl
cd284d8e3b5cbd2b227297cb99fda738f86282bbc3c97caefb3fc72d8934e843  scopebench-0.10.0.tar.gz
514f3abf460bae38226a25c6de78ec995653b669bcb992bdb554a02bf8440cff  uv.lock
```

Native Mac, assistive-technology and full accessibility acceptance still require
those platforms and checks. Actual independent reviewers, timing validity,
recording burden, practitioner materiality judgments, the protected comparison
and outside reconstruction remain human evidence requirements. Paid model
collection stays pending. GitHub Actions and automatic dependency updates remain
absent.
