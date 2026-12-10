"""The public entry point dispatches to the handoff instrument."""

import pytest

from scopebench.cli import main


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
