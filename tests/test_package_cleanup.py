"""Keep the installed entry point usable without the retired toolkit."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys

import pytest
from packaging.requirements import Requirement

from scopebench.cli import main


@pytest.mark.parametrize("arguments", [[], ["--help"], ["-h"]])
def test_root_help_is_available(arguments, capsys):
    assert main(arguments) == 0
    output = capsys.readouterr().out
    assert "handoff" in output
    assert "verified outcomes" in output


def test_subcommand_help_reaches_the_study_parser(capsys):
    with pytest.raises(SystemExit) as result:
        main(["handoff", "--help"])
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "prepare" in output and "replay" in output and "assess" in output


def test_retired_commands_fail_clearly(capsys):
    with pytest.raises(SystemExit) as result:
        main(["approval-study", "--mode", "offline"])
    assert result.value.code == 2
    assert "legacy toolkit was retired" in capsys.readouterr().err


def test_entry_point_runs_demo_and_offline_replay(tmp_path):
    output = tmp_path / "demo"
    assert main(["handoff", "demo", "--out", str(output)]) == 0
    assert (output / "report.json").is_file()
    assert main(["handoff", "replay", str(output)]) == 0


def test_installed_metadata_has_only_active_runtime_dependencies():
    distribution = importlib.metadata.distribution("scopebench")
    requirements = [Requirement(value) for value in distribution.requires or []]
    runtime = {
        requirement.name.lower()
        for requirement in requirements
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""})
    }
    assert runtime == {"pydantic", "fastapi", "uvicorn"}
    entry_point = next(point for point in distribution.entry_points if point.name == "scopebench")
    assert entry_point.value == "scopebench.cli:main"


def test_help_does_not_import_runtime_or_legacy_dependencies():
    program = """
import builtins
original = builtins.__import__
forbidden = {'typer', 'yaml', 'rich', 'opentelemetry', 'pydantic', 'fastapi', 'uvicorn'}
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in forbidden:
        raise AssertionError('CLI help imported ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from scopebench.cli import main
assert main(['--help']) == 0
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "handoff" in result.stdout
