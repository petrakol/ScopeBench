"""Verify the focused wheel through an isolated installation outside checkout.

The temporary environment reuses locked dependency directories, but installs
ScopeBench itself from the wheel. Explicit path assertions catch editable-install
leaks. The wheel inventory allows only the application and its frozen development study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import site
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path

PACKAGE_FILES = {
    "scopebench/__init__.py",
    "scopebench/cli.py",
    "scopebench/handoffs/review.html",
} | {
    f"scopebench/handoffs/{name}.py"
    for name in (
        "__init__",
        "analysis",
        "cli",
        "recorder",
        "records",
        "study",
        "verification",
        "web",
    )
}

SMOKE = """
import json
import re
import sys
from importlib.metadata import distribution
from pathlib import Path
import scopebench
from scopebench.handoffs.study import default_study_dir, load_study
from scopebench.handoffs.web import create_app

package = Path(scopebench.__file__).resolve().parent
assert Path(sys.prefix).resolve() in package.parents, (sys.prefix, package)
assert (package / 'handoffs/review.html').is_file()
study_dir = default_study_dir().resolve()
assert Path(sys.prefix).resolve() in study_dir.parents, (sys.prefix, study_dir)
study = load_study(study_dir)
assert len(study['cases']) == 5
assert {c['condition_id'] for c in study['conditions']} == {'ordinary', 'checklist', 'evidence'}
metadata = distribution('scopebench')
entry = next(point for point in metadata.entry_points if point.name == 'scopebench')
assert entry.value == 'scopebench.cli:main'
runtime = set()
for requirement in metadata.requires or []:
    if 'extra ==' in requirement:
        continue
    runtime.add(re.split(r'[<=>!\\[\\s]', requirement, maxsplit=1)[0].lower().replace('_', '-'))
assert runtime == {'pydantic', 'fastapi', 'uvicorn'}, runtime
print(json.dumps({'wheel_package': str(package), 'resources': 'ok', 'runtime_dependencies': sorted(runtime)}))
"""


def verify_inventory(wheel: Path) -> None:
    manifest_path = (
        Path(__file__).resolve().parents[1] / "studies/software_handoff_v1/freeze_manifest.json"
    )
    manifest_bytes = manifest_path.read_bytes()
    study_files = json.loads(manifest_bytes)["files"] | {
        "freeze_manifest.json": hashlib.sha256(manifest_bytes).hexdigest()
    }
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    metadata = {name.split("/", 1)[0] for name in names if name.endswith(".dist-info/WHEEL")}
    if len(metadata) != 1 or not next(iter(metadata)).startswith("scopebench-"):
        raise ValueError("expected one ScopeBench distribution")
    distribution = next(iter(metadata)).removesuffix(".dist-info")
    study_prefix = f"{distribution}.data/data/share/scopebench/studies/software_handoff_v1/"
    allowed = PACKAGE_FILES | {study_prefix + name for name in study_files}
    unexpected = {
        name
        for name in names
        if name not in allowed and not name.startswith(f"{distribution}.dist-info/")
    }
    missing = allowed - set(names)
    if unexpected or missing:
        raise ValueError(
            f"wheel inventory differs: unexpected={sorted(unexpected)}, missing={sorted(missing)}"
        )
    with zipfile.ZipFile(wheel) as archive:
        for name, expected in study_files.items():
            if hashlib.sha256(archive.read(study_prefix + name)).hexdigest() != expected:
                raise ValueError(f"frozen study resource differs from source: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    if wheel.suffix != ".whl":
        parser.error("wheel must be a .whl file")
    verify_inventory(wheel)

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    with tempfile.TemporaryDirectory(prefix="scopebench-wheel-") as temporary:
        root = Path(temporary)
        environment = root / "venv"
        venv.EnvBuilder(
            with_pip=False, system_site_packages=False, symlinks=os.name != "nt"
        ).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        command = environment / ("Scripts/scopebench.exe" if os.name == "nt" else "bin/scopebench")
        # Append locked dependencies after the new environment's own site-packages.
        # A venv created from another venv does not inherit its parent's packages.
        dependency_dirs = list(site.getsitepackages([sys.prefix]))
        if site.ENABLE_USER_SITE:
            dependency_dirs.append(site.getusersitepackages())
        target_site = Path(
            subprocess.check_output(
                [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
                cwd=root,
                env=env,
            ).strip()
        )
        (target_site / "scopebench_smoke_dependencies.pth").write_text(
            "".join(
                str(Path(path).resolve()) + "\n" for path in dependency_dirs if Path(path).is_dir()
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [str(python), "-m", "pip", "install", "--no-deps", "--ignore-installed", str(wheel)],
            check=True,
            cwd=root,
            env=env,
        )
        subprocess.run([str(python), "-c", SMOKE], check=True, cwd=root, env=env)
        for arguments in (["--help"], ["handoff", "--help"], ["handoff", "validate-study"]):
            subprocess.run(
                [str(command), *arguments],
                check=True,
                cwd=root,
                env=env,
                stdout=subprocess.DEVNULL,
            )

        work = root / "work"
        subprocess.run(
            [
                str(command),
                "handoff",
                "prepare",
                "--case",
                "clamp_correct",
                "--condition",
                "ordinary",
                "--participant",
                "wheel-reviewer",
                "--out",
                str(work),
            ],
            check=True,
            cwd=root,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        assignment = json.loads((work / "assignment.json").read_text())
        assert assignment["case_id"] == "clamp_correct"
        assert (work / "workspace/solution.py").is_file()
        participant = json.loads((work / "participant.json").read_text())
        assert "grader" not in participant
        reports = root / "handoff-results"
        subprocess.run(
            [str(command), "handoff", "demo", "--out", str(reports)],
            check=True,
            cwd=root,
            env=env,
        )
        report = json.loads((reports / "report.json").read_text())
        assert report["evidence_kind"] == "fixture"
        assert report["schema_version"] == "scopebench.handoff.report.v2"
        assert report["assigned_attempts"] == 3
        assert report["winner"] is None
        assert len(report["conditions"]) == 1
        condition = report["conditions"][0]
        assert condition["verified_completions"] == 1
        assert condition["unresolved"] == 1 and condition["missing_sessions"] == 1
        assert condition["total_active_human_minutes"] is None
        subprocess.run(
            [str(command), "handoff", "replay", str(reports)],
            check=True,
            cwd=root,
            env=env,
        )
    print("Focused wheel inventory, installation, resources and offline replay passed.")


if __name__ == "__main__":
    main()
