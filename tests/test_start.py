"""Exercise the POSIX first-run entry point without network access or caller Python."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
UV_VERSION = "uv 0.13.13 (fixture-platform)"

UV_STUB = """#!{python} -I
import json, os, signal, sys
with open(os.environ["TEST_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({{"tool": "uv", "args": sys.argv[1:], "cwd": os.getcwd(),
        "env": {{key: os.environ.get(key) for key in (
            "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH",
            "UV_PROJECT_ENVIRONMENT", "UV_PYTHON_INSTALL_DIR", "UV_CACHE_DIR",
            "UV_WORKING_DIR", "UV_HTTP_TIMEOUT", "UV_HTTP_RETRIES")}}}}) + "\\n")
if sys.argv[1:] == ["--version"]:
    print({version!r})
elif os.environ.get("TEST_UV_FAIL") == sys.argv[1]:
    print("fixture setup failure", file=sys.stderr)
    sys.exit(7)
elif sys.argv[1] == "run":
    if os.environ.get("TEST_CLOSE_RECORDING"):
        # A terminal sends Ctrl-C to its foreground process group.
        signal.signal(signal.SIGINT, lambda signum, frame: print("Recording saved"))
        os.killpg(os.getpgrp(), signal.SIGINT)
    sys.exit(int(os.environ.get("TEST_COMMAND_EXIT", "0")))
"""

INSTALLER = r"""#!/bin/sh
set -eu
[ -n "$UV_UNMANAGED_INSTALL" ] && [ "$UV_NO_MODIFY_PATH" = 1 ]
case "$UV_UNMANAGED_INSTALL" in "$TMPDIR"/installed) ;; *) exit 5 ;; esac
curl -fsSL https://example.invalid/fixture-binary -o "$TMPDIR/binary"
checksum=$(sha256sum -b "$TMPDIR/binary" | awk '{printf $1}')
if [ "$checksum" != "$TEST_BINARY_SHA256" ]; then
    printf 'checksum mismatch\n' >&2
    exit 8
fi
if [ "${TEST_INSTALL_FAIL:-}" = 1 ]; then exit 6; fi
if [ "${TEST_INTERRUPT:-}" = 1 ]; then kill -TERM "$PPID"; exit 0; fi
mkdir -p "$UV_UNMANAGED_INSTALL"
cp "$TEST_UV_BINARY" "$UV_UNMANAGED_INSTALL/uv"
chmod 755 "$UV_UNMANAGED_INSTALL/uv"
"""

CURL_STUB = """#!{python} -I
import json, os, pathlib, sys
args = sys.argv[1:]
url = next(arg for arg in args if arg.startswith("https://"))
with open(os.environ["TEST_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({{"tool": "curl", "args": args}}) + "\\n")
stage = "installer" if url.endswith("/install.sh") else "binary"
if os.environ.get("TEST_CURL_FAIL") == stage:
    print("fixture connection failure", file=sys.stderr)
    sys.exit(22)
target = pathlib.Path(args[args.index("-o") + 1])
payload = {installer!r} if stage == "installer" else "fixture binary"
if stage == "binary" and os.environ.get("TEST_CORRUPT_BINARY"):
    payload += " corrupt"
target.write_text(payload, encoding="utf-8")
"""


class Checkout:
    def __init__(self, base):
        self.root = base / "checkout with spaces"
        self.root.mkdir()
        shutil.copy2(ROOT / "start", self.root / "start")
        for name in ("pyproject.toml", "uv.lock"):
            (self.root / name).write_text("fixture\n", encoding="utf-8")
        self.bin = base / "tools"
        self.bin.mkdir()
        for command in (
            "awk",
            "cat",
            "chmod",
            "cp",
            "dirname",
            "ln",
            "mkdir",
            "mktemp",
            "rm",
            "sh",
            "shasum",
        ):
            (self.bin / command).symlink_to(shutil.which(command))
        self.write(self.bin / "uname", '#!/bin/sh\nprintf "%s\\n" "${TEST_OS:-Darwin}"\n')
        self.write(self.bin / "curl", CURL_STUB.format(python=sys.executable, installer=INSTALLER))
        self.uv = base / "pinned-uv"
        self.write_uv(self.uv)
        self.log = base / "calls.jsonl"
        self.home = base / "home"
        self.home.mkdir()
        self.profile = self.home / ".zshrc"
        self.profile.write_text("keep this profile\n", encoding="utf-8")
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("UV_")}
        self.env.update(
            PATH=str(self.bin),
            HOME=str(self.home),
            TEST_LOG=str(self.log),
            TEST_UV_BINARY=str(self.uv),
            TEST_BINARY_SHA256=hashlib.sha256(b"fixture binary").hexdigest(),
        )

    @staticmethod
    def write(path, content):
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def write_uv(self, path, version=UV_VERSION):
        self.write(path, UV_STUB.format(python=sys.executable, version=version))

    def run(self, *args, cwd=None, start_new_session=False):
        return subprocess.run(
            [str(self.root / "start"), *args],
            cwd=cwd or self.root,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=10,
            start_new_session=start_new_session,
        )

    def calls(self, tool=None):
        rows = (
            [json.loads(row) for row in self.log.read_text().splitlines()]
            if self.log.exists()
            else []
        )
        return [row for row in rows if tool is None or row["tool"] == tool]

    def commands(self):
        return [row for row in self.calls("uv") if row["args"] != ["--version"]]

    def assert_clean(self):
        assert not list((self.root / ".scopebench-tools").glob(".bootstrap.*"))
        assert self.profile.read_text(encoding="utf-8") == "keep this profile\n"


@pytest.fixture
def checkout(tmp_path):
    return Checkout(tmp_path)


def test_first_run_installs_without_python_and_preserves_existing_work(checkout):
    dev = checkout.root / ".venv"
    dev.mkdir()
    (dev / "keep").write_text("developer environment")
    evidence = checkout.root / ".scopebench-runs" / "existing"
    evidence.mkdir(parents=True)
    (evidence / "record.json").write_text("original evidence")
    for key in (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONHOME",
        "PYTHONPATH",
        "UV_PROJECT_ENVIRONMENT",
        "UV_WORKING_DIR",
    ):
        checkout.env[key] = str(checkout.home / "external")
    subdir = checkout.root / "nested"
    subdir.mkdir()
    result = checkout.run("--no-open", "--out", "demo reports", cwd=subdir)
    assert result.returncode == 0, result.stderr
    assert "[1/3]" in result.stdout and "[3/3]" in result.stdout
    curls = checkout.calls("curl")
    assert len(curls) == 2
    assert "https://astral.sh/uv/0.13.13/install.sh" in curls[0]["args"]
    for call in curls:
        assert call["args"][call["args"].index("--max-time") + 1] == "120"
        assert call["args"][call["args"].index("--connect-timeout") + 1] == "15"
    python, sync, run = checkout.commands()
    assert python["args"] == ["python", "install", "--no-bin", "3.11.18"]
    assert sync["args"] == [
        "sync",
        "--frozen",
        "--no-dev",
        "--managed-python",
        "--python",
        "3.11.18",
        "--project",
        str(checkout.root),
    ]
    assert run["args"] == [
        "run",
        "--frozen",
        "--no-dev",
        "--no-sync",
        "--managed-python",
        "--python",
        "3.11.18",
        "--project",
        str(checkout.root),
        "scopebench",
        "handoff",
        "workspace",
        "--no-open",
        "--out",
        "demo reports",
    ]
    for call in (python, sync, run):
        assert call["cwd"] == str(checkout.root)
        assert all(
            call["env"][key] is None
            for key in ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH")
        )
        assert call["env"]["UV_PROJECT_ENVIRONMENT"] == str(
            checkout.root / ".scopebench-tools/runtime"
        )
        assert call["env"]["UV_PYTHON_INSTALL_DIR"] == str(
            checkout.root / ".scopebench-tools/python"
        )
        assert call["env"]["UV_WORKING_DIR"] == str(checkout.root)
        assert call["env"]["UV_HTTP_TIMEOUT"] == "60"
        assert call["env"]["UV_HTTP_RETRIES"] == "1"
    assert (dev / "keep").read_text() == "developer environment"
    assert (evidence / "record.json").read_text() == "original evidence"
    checkout.assert_clean()
    assert os.access(checkout.root / ".scopebench-tools/uv-0.13.13/uv", os.X_OK)


def test_repeat_run_reuses_local_tool_and_regular_commands_are_passed_through(checkout):
    assert checkout.run("--no-open").returncode == 0
    (checkout.bin / "curl").unlink()
    result = checkout.run("--", "handoff", "replay", "existing evidence")
    assert result.returncode == 0, result.stderr
    assert "[1/3]" not in result.stdout
    assert len(checkout.calls("curl")) == 2
    assert checkout.commands()[-1]["args"][-4:] == [
        "scopebench",
        "handoff",
        "replay",
        "existing evidence",
    ]
    checkout.assert_clean()


@pytest.mark.parametrize(
    "mode,command,options",
    [
        ("demo", "quickstart", ["--no-open", "--out", "demo folder"]),
        ("practice", "practice", ["--out", "private practice"]),
        ("practice", "practice", ["--resume", "previous practice"]),
        ("practice", "practice", ["--no-open", "--resume", "previous practice"]),
        ("practice", "practice", ["--new", "--no-open"]),
        ("practice", "practice", ["--browser", "--out", "browser practice"]),
        ("practice", "practice", ["--terminal", "--resume", "terminal practice"]),
        ("record", "record", ["--out", "pilot folder", "--no-open"]),
        ("record", "record", ["--resume", "previous recording"]),
        (
            "record",
            "record",
            [
                "--plan",
                "plan file",
                "--study",
                "pilot study",
                "--case",
                "case-1",
                "--condition",
                "ordinary",
            ],
        ),
        ("plan", "plan", ["--out", "private plans", "--resume", "saved plan", "--no-open"]),
        ("reference", "reference", ["saved report", "--out", "observer", "--no-open"]),
        ("finish", "finish", ["saved recording"]),
        ("finish", "finish", ["saved recording", "--no-open"]),
        ("finish", "finish", ["saved recording", "--terminal"]),
        ("assess", "guided-assess", ["saved recording"]),
        (
            "summary",
            "summary",
            [
                "saved report",
                "--run",
                "saved recording/run",
                "--no-open",
                "--out",
                "readable summary.html",
            ],
        ),
    ],
)
def test_named_modes_forward_options_to_their_own_entrypoint(checkout, mode, command, options):
    checkout.write_uv(checkout.bin / "uv")
    result = checkout.run(mode, *options)
    assert result.returncode == 0, result.stderr
    forwarded = options
    if mode in {"practice", "finish", "assess"} and not (
        {"--browser", "--terminal"} & set(options)
    ):
        forwarded = ["--browser", *options]
    expected = ["scopebench", "handoff", command, *forwarded]
    assert checkout.commands()[-1]["args"][-len(expected) :] == expected


@pytest.mark.parametrize("version,downloads", [(UV_VERSION, 0), ("uv 0.12.0", 2)])
def test_path_uv_is_reused_only_at_the_pinned_version(checkout, version, downloads):
    checkout.write_uv(checkout.bin / "uv", version)
    result = checkout.run("--no-open")
    assert result.returncode == 0, result.stderr
    assert len(checkout.calls("curl")) == downloads
    assert version in (checkout.bin / "uv").read_text()
    checkout.assert_clean()


@pytest.mark.parametrize(
    "setting,value,expected,commands",
    [
        ("TEST_CURL_FAIL", "installer", "Could not download uv", []),
        ("TEST_CURL_FAIL", "binary", "Could not install uv", []),
        ("TEST_INSTALL_FAIL", "1", "Could not install uv", []),
        ("TEST_UV_FAIL", "python", "Python setup failed", ["python"]),
        ("TEST_UV_FAIL", "sync", "locked runtime could not be prepared", ["python", "sync"]),
    ],
)
def test_setup_failure_stops_before_later_steps_and_cleans_temp(
    checkout, setting, value, expected, commands
):
    checkout.env[setting] = value
    result = checkout.run("--no-open")
    assert result.returncode != 0
    assert expected in result.stderr
    assert result.stderr.count("Next step:") == 1
    assert "[3/3]" not in result.stdout
    assert [row["args"][0] for row in checkout.commands()] == commands
    checkout.assert_clean()


def test_wrong_downloaded_version_is_not_published(checkout):
    checkout.write_uv(checkout.uv, "uv 0.13.12")
    result = checkout.run()
    assert result.returncode == 1
    assert "downloaded tool is not uv 0.13.13" in result.stderr
    assert not (checkout.root / ".scopebench-tools/uv-0.13.13/uv").exists()
    assert not checkout.commands()
    checkout.assert_clean()


def test_wrong_local_version_is_preserved_and_refused(checkout):
    local = checkout.root / ".scopebench-tools/uv-0.13.13/uv"
    local.parent.mkdir(parents=True)
    checkout.write_uv(local, "uv 0.12.0")
    original = local.read_bytes()
    result = checkout.run()
    assert result.returncode == 1
    assert "local uv is not version 0.13.13" in result.stderr
    assert local.read_bytes() == original
    assert not checkout.calls("curl")
    assert not checkout.commands()


@pytest.mark.parametrize(
    "option,expected",
    [
        ("missing_curl", "curl is needed"),
        ("unsupported_os", "supports macOS and Linux"),
        ("symlink", "symbolic link"),
    ],
)
def test_prerequisite_failure_has_one_recovery_and_does_not_run_tools(checkout, option, expected):
    if option == "missing_curl":
        (checkout.bin / "curl").unlink()
    elif option == "unsupported_os":
        checkout.env["TEST_OS"] = "FreeBSD"
    else:
        (checkout.root / ".scopebench-tools").symlink_to(checkout.home, target_is_directory=True)
    result = checkout.run()
    assert result.returncode == 1
    assert expected in result.stderr
    assert result.stderr.count("Next step:") == 1
    assert not checkout.calls()
    assert list(checkout.home.iterdir()) == [checkout.profile]


@pytest.mark.parametrize(
    "args",
    [
        ("--help",),
        ("demo", "-h"),
        ("practice", "--help"),
        ("record", "-h"),
        ("finish", "--help"),
        ("assess", "--help"),
        ("summary", "--help"),
    ],
)
def test_mode_help_is_available_before_setup(checkout, args):
    result = checkout.run(*args)
    assert result.returncode == 0
    assert all(
        text in result.stdout
        for text in ("demo", "practice", "record", "-- <scopebench arguments>")
    )
    assert not checkout.calls()
    assert not (checkout.root / ".scopebench-tools").exists()


@pytest.mark.parametrize(
    "args",
    [
        ("--unknown",),
        ("--out",),
        ("--out", ""),
        ("--",),
        ("practice", "--terminal", "--no-open"),
        ("practice", "--no-open", "--terminal"),
        ("practice", "--browser", "--terminal"),
        ("practice", "--terminal", "--browser"),
        ("practice", "--new", "--terminal"),
        ("practice", "--terminal", "--new"),
        ("practice", "--new", "--resume", "previous practice"),
        ("practice", "--resume", "previous practice", "--new"),
        ("demo", "--browser"),
        ("demo", "--new"),
        ("record", "--terminal"),
        ("record", "--out"),
        ("record", "--case"),
        ("practice", "--resume"),
        ("demo", "--resume", "old run"),
        ("finish",),
        ("assess", "first", "second"),
        ("finish", "saved run", "--terminal", "--no-open"),
        ("summary", "saved report", "--plan", "plan.json"),
    ],
)
def test_invalid_arguments_do_not_bootstrap(checkout, args):
    result = checkout.run(*args)
    assert result.returncode == 1
    assert "Next step:" in result.stderr
    assert not checkout.calls()
    assert not (checkout.root / ".scopebench-tools").exists()


def test_signal_cleans_only_owned_temporary_files(checkout):
    checkout.env["TEST_INTERRUPT"] = "1"
    unrelated = checkout.root / ".scopebench-tools" / ".bootstrap.keep"
    unrelated.mkdir(parents=True)
    (unrelated / "keep").write_text("unrelated")
    result = checkout.run()
    assert result.returncode == 143
    assert "interrupted" in result.stderr
    assert not checkout.commands()
    assert (unrelated / "keep").read_text() == "unrelated"
    assert list(unrelated.parent.glob(".bootstrap.*")) == [unrelated]


def test_scopebench_failure_exit_status_is_preserved(checkout):
    checkout.env["TEST_COMMAND_EXIT"] = "4"
    result = checkout.run("--", "handoff", "replay", "missing")
    assert result.returncode == 4
    assert len(checkout.commands()) == 3
    assert "ScopeBench stopped" not in result.stderr


def test_record_handles_terminal_interrupt_after_setup(checkout):
    checkout.env["TEST_CLOSE_RECORDING"] = "1"
    result = checkout.run("record", start_new_session=True)
    assert result.returncode == 0, result.stderr
    assert "Recording saved" in result.stdout
    assert "interrupted" not in result.stderr
    checkout.assert_clean()


def test_mac_checksum_adapter_verifies_archive_before_running_tool(checkout):
    # The fixture PATH has native shasum and deliberately lacks sha256sum.
    assert not (checkout.bin / "sha256sum").exists()
    result = checkout.run("demo", "--no-open")
    assert result.returncode == 0, result.stderr
    assert (checkout.root / ".scopebench-tools/uv-0.13.13/uv").is_file()
    checkout.assert_clean()


def test_native_sha256sum_also_verifies_before_install(checkout):
    (checkout.bin / "shasum").unlink()
    (checkout.bin / "sha256sum").symlink_to(shutil.which("sha256sum"))
    result = checkout.run("demo", "--no-open")
    assert result.returncode == 0, result.stderr
    checkout.assert_clean()


def test_corrupt_archive_never_executes_or_publishes_uv(checkout):
    checkout.env["TEST_CORRUPT_BINARY"] = "1"
    result = checkout.run("demo", "--no-open")
    assert result.returncode == 1
    assert "checksum mismatch" in result.stderr
    assert "Could not install uv" in result.stderr
    assert not checkout.calls("uv")
    assert not (checkout.root / ".scopebench-tools/uv-0.13.13/uv").exists()
    checkout.assert_clean()


def test_missing_checksum_tool_refuses_instead_of_skipping(checkout):
    (checkout.bin / "shasum").unlink()
    result = checkout.run("demo", "--no-open")
    assert result.returncode == 1
    assert "SHA-256 checker is required" in result.stderr
    assert not checkout.calls("uv")
    assert not (checkout.root / ".scopebench-tools/uv-0.13.13/uv").exists()
    checkout.assert_clean()


def test_practice_defaults_to_browser_and_terminal_is_explicit(checkout):
    checkout.write_uv(checkout.bin / "uv")
    browser = checkout.run("practice")
    assert browser.returncode == 0, browser.stderr
    assert checkout.commands()[-1]["args"][-4:] == [
        "scopebench",
        "handoff",
        "practice",
        "--browser",
    ]
    assert "guided review workspace" in browser.stdout

    terminal = checkout.run("practice", "--terminal")
    assert terminal.returncode == 0, terminal.stderr
    assert checkout.commands()[-1]["args"][-4:] == [
        "scopebench",
        "handoff",
        "practice",
        "--terminal",
    ]
    assert "Starting your terminal review" in terminal.stdout
    checkout.assert_clean()


@pytest.mark.parametrize("failed", [False, True])
def test_warm_workspace_is_quiet_but_setup_errors_are_visible(checkout, failed):
    tool = checkout.root / ".scopebench-tools/uv-0.13.13/uv"
    tool.parent.mkdir(parents=True)
    checkout.write_uv(tool)
    runtime = checkout.root / ".scopebench-tools/runtime/bin/python"
    runtime.parent.mkdir(parents=True)
    checkout.write(runtime, "#!/bin/sh\nexit 0\n")
    if failed:
        checkout.env["TEST_UV_FAIL"] = "sync"
    result = checkout.run("--no-open")
    assert "[1/3]" not in result.stdout
    if failed:
        assert result.returncode == 1
        assert "fixture setup failure" in result.stderr
        assert "locked runtime could not be prepared" in result.stderr
        assert all(row["args"][0] != "run" for row in checkout.commands())
    else:
        assert result.returncode == 0
        assert "Opening ScopeBench" in result.stdout
        assert result.stderr == ""
    assert not list((checkout.root / ".scopebench-tools").glob(".setup.*"))
