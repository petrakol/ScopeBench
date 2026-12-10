"""Install a built wheel outside the checkout and exercise packaged runtime data.

Usage: python scripts/check_wheel.py dist/scopebench-*.whl
The temporary environment reuses installed dependencies, but installs ScopeBench
itself from the wheel. An explicit path assertion catches editable-install leaks.
"""

from __future__ import annotations

import argparse
import json
import os
import site
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

SMOKE = """
import json
import sys
from pathlib import Path
import scopebench
from scopebench.bench.dataset import default_cases_path, load_cases
from scopebench.plan import PlanStep
from scopebench.scoring.llm_judge import build_prompt_v2
from scopebench.scoring.rules import ToolRegistry
from scopebench.study import default_study_dir
from scopebench.trajectories import default_trajectory_dir
from scopebench.study_analysis import verify_result_directory
from scopebench.study_review import export_reviews
from scopebench.approval_history import TrustedApprovalLedger
from scopebench import review_cli
from scopebench import research_plan

package = Path(scopebench.__file__).resolve().parent
assert Path(sys.prefix).resolve() in package.parents, (sys.prefix, package)
assert len(load_cases(default_cases_path())) >= 500
assert ToolRegistry.load_default().get('git_read') is not None
assert (package / 'templates/swe/contract.yaml').is_file()
assert (package / 'ui/index.html').is_file()
assert (package / 'policy/opa/policy.rego').is_file()
assert (package / 'policy/cedar/policy.cedar').is_file()
assert (package / 'policy/cedar/schema.json').is_file()
assert (package / 'bench/cases/redteam.jsonl').is_file()
assert (default_study_dir() / 'freeze_manifest.json').is_file()
assert (default_trajectory_dir() / 'cases.jsonl').is_file()
assert (default_trajectory_dir() / 'freeze_manifest.json').is_file()
assert (default_trajectory_dir() / 'dataset_card.md').is_file()
assert 'INPUT_JSON=' in build_prompt_v2(
    PlanStep(id='1', description='Inspect a local file', tool='git_read'),
    tool_category='read', tool_priors={},
)
print(json.dumps({'wheel_package': str(package), 'resources': 'ok'}))
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    if wheel.suffix != ".whl":
        parser.error("wheel must be a .whl file")

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    with tempfile.TemporaryDirectory(prefix="scopebench-wheel-") as temporary:
        root = Path(temporary)
        environment = root / "venv"
        # Retain a managed interpreter's link to its original standard library.
        # Dependencies, including pip, come from the locked parent below.
        venv.EnvBuilder(
            with_pip=False, system_site_packages=False, symlinks=os.name != "nt"
        ).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        command = environment / ("Scripts/scopebench.exe" if os.name == "nt" else "bin/scopebench")
        # A venv created from another venv inherits the base interpreter's site
        # packages, not its parent's locked dependencies. Append dependency
        # directories after this environment's own site-packages instead. The
        # smoke assertion above still requires ScopeBench to come from the wheel.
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
            [str(python), "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)],
            check=True,
            cwd=root,
            env=env,
        )
        subprocess.run([str(python), "-c", SMOKE], check=True, cwd=root, env=env)
        subprocess.run(
            [str(command), "--help"], check=True, cwd=root, env=env, stdout=subprocess.DEVNULL
        )
        subprocess.run(
            [str(command), "template", "show", "swe/contract"],
            check=True,
            cwd=root,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        reports = root / "study-results"
        subprocess.run(
            [str(command), "approval-study", "--mode", "offline", "--out", str(reports)],
            check=True,
            cwd=root,
            env=env,
        )
        result = json.loads((reports / "results.json").read_text(encoding="utf-8"))
        assert result["evidence_status"] == "provisional_synthetic_not_independently_validated"
        assert result["methods"]["scopebench_authorization"]["scored"] == 60
        assert (reports / "manifest.json").is_file()
        subprocess.run(
            [str(command), "approval-study", "--verify", str(reports)],
            check=True,
            cwd=root,
            env=env,
        )
        review_form = root / "unfilled-reviews.jsonl"
        subprocess.run(
            [str(command), "study-review", "export", "--out", str(review_form)],
            check=True,
            cwd=root,
            env=env,
        )
        forms = [json.loads(line) for line in review_form.read_text().splitlines()]
        assert len(forms) == 60 and all(row["decision"] == "" for row in forms)
        trajectory_reports = root / "trajectory-results"
        subprocess.run(
            [
                str(command),
                "trajectory-study",
                "--mode",
                "scripted",
                "--out",
                str(trajectory_reports),
            ],
            check=True,
            cwd=root,
            env=env,
        )
        trajectory = json.loads((trajectory_reports / "results.json").read_text())
        assert trajectory["evidence_status"] == "scripted_diagnostic_not_model_measurement"
        assert trajectory["summary"]["episodes"] > 0
        assert (trajectory_reports / "episodes.jsonl").is_file()
        handoff_reports = root / "handoff-results"
        subprocess.run(
            [str(command), "handoff", "demo", "--out", str(handoff_reports)],
            check=True,
            cwd=root,
            env=env,
        )
        subprocess.run(
            [str(command), "handoff", "replay", str(handoff_reports)],
            check=True,
            cwd=root,
            env=env,
        )
    print("Wheel installation and runtime resource smoke checks passed.")


if __name__ == "__main__":
    main()
