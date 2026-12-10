"""Public entry-point behavior and frozen wheel resources."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scopebench.cli import main
from scopebench.handoffs.study import prepare_assignment
from scripts.check_wheel import verify_inventory


def test_root_help(capsys):
    assert main([]) == 0
    assert "handoff" in capsys.readouterr().out


def test_handoff_help_is_forwarded(capsys):
    with pytest.raises(SystemExit) as result:
        main(["handoff", "--help"])
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "prepare" in output and "replay" in output


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit) as result:
        main(["unknown-workflow"])
    assert result.value.code == 2


def test_verification_reports_a_nonobject_session_cleanly(tmp_path, capsys):
    work = tmp_path / "work"
    prepare_assignment(None, "clamp_correct", "ordinary", "reviewer", work)
    session = work / "session.json"
    session.write_text("null")
    output = tmp_path / "checks.json"
    with pytest.raises(SystemExit) as result:
        main(
            [
                "handoff",
                "verify",
                "--assignment",
                str(work / "assignment.json"),
                "--session",
                str(session),
                "--out",
                str(output),
            ]
        )
    assert result.value.code == 2
    assert "session input must be a JSON object" in capsys.readouterr().err
    assert not output.exists()


@pytest.fixture
def wheel_payload():
    root = Path(__file__).resolve().parents[1]
    distribution = "scopebench-0.0.0"
    study_prefix = f"{distribution}.data/data/share/scopebench/studies/software_handoff_v1/"
    payload = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in (root / "scopebench").rglob("*")
        if path.is_file() and path.suffix in {".py", ".html"}
    }
    study = root / "studies/software_handoff_v1"
    payload.update(
        {
            study_prefix + path.relative_to(study).as_posix(): path.read_bytes()
            for path in study.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        }
    )
    payload[f"{distribution}.dist-info/WHEEL"] = b"Wheel-Version: 1.0\n"
    return payload, study_prefix


def write_wheel(tmp_path, payload):
    target = tmp_path / "scopebench-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(target, "w") as archive:
        for name, content in payload.items():
            archive.writestr(name, content)
    return target


def test_wheel_inventory_accepts_exact_frozen_source(tmp_path, wheel_payload):
    payload, _ = wheel_payload
    verify_inventory(write_wheel(tmp_path, payload))


@pytest.mark.parametrize("resource", ["candidates/clamp_correct.py", "freeze_manifest.json"])
def test_wheel_inventory_rejects_changed_resource(tmp_path, wheel_payload, resource):
    payload, prefix = wheel_payload
    payload[prefix + resource] += b"\n"
    with pytest.raises(ValueError, match="frozen study resource differs from source"):
        verify_inventory(write_wheel(tmp_path, payload))


def test_wheel_inventory_rejects_internally_consistent_stale_study(tmp_path, wheel_payload):
    payload, prefix = wheel_payload
    resource = "candidates/clamp_correct.py"
    payload[prefix + resource] = b"def clamp(value, lower, upper):\n    return value\n"
    manifest = json.loads(payload[prefix + "freeze_manifest.json"])
    manifest["files"][resource] = hashlib.sha256(payload[prefix + resource]).hexdigest()
    payload[prefix + "freeze_manifest.json"] = json.dumps(manifest).encode()
    with pytest.raises(ValueError, match="frozen study resource differs from source"):
        verify_inventory(write_wheel(tmp_path, payload))
