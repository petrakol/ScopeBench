"""Fixed task checks bound to a submitted artifact, never an acceptance click.

Execution requires an explicit opt-in. Restricted builtins, syntax checks, a
timeout and stripped environment reduce accidental effects, but this process is
not an OS security sandbox. Run only code the assessor trusts to execute.
"""

from __future__ import annotations

import hashlib
import math
import platform
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

from .outcomes import parse_outcome
from .policy_checks import policy_checks, policy_suite_hash
from .study import case_by_id, case_hash, file_hash, load_study, read_json, validate_grader

WORKER = r"""
import ast, copy, json, sys

def exact(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(exact(value[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(value) == len(expected) and all(exact(a, b) for a, b in zip(value, expected))
    return value == expected

def run(data):
    try:
        tree = ast.parse(data["source"])
    except SyntaxError:
        return {"checks": [], "error_kind": "source_syntax", "error": "submitted code is not valid Python syntax"}
    blocked = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal,
               ast.With, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom)
    allowed_methods = {"append", "extend", "copy", "count", "index", "sort", "pop",
                       "strip", "lower", "upper", "split", "join", "items", "values", "keys", "get", "fromkeys"}
    for node in ast.walk(tree):
        if isinstance(node, blocked) or (isinstance(node, ast.Name) and node.id.startswith("_")) or (isinstance(node, ast.Attribute) and node.attr not in allowed_methods):
            return {"checks": [], "error_kind": "unsupported_syntax", "error": "submitted code uses unsupported pure-function syntax"}
    safe = {name: getattr(__builtins__, name) for name in (
        "len", "range", "enumerate", "sorted", "sum", "min", "max", "abs", "round",
        "int", "float", "str", "list", "dict", "set", "tuple", "bool", "zip", "all", "any",
        "ValueError", "TypeError", "isinstance")}
    env = {"__builtins__": safe}
    try:
        exec(compile(tree, "submitted_solution.py", "exec"), env, env)
        function = env[data["function"]]
        if not callable(function): raise TypeError("submitted function is not callable")
    except Exception:
        return {"checks": [], "error_kind": "source_execution", "error": "submitted function could not be loaded"}
    results = []
    diagnostics = []
    for check in data["checks"]:
        args = copy.deepcopy(check.get("args", []))
        kwargs = copy.deepcopy(check.get("kwargs", {}))
        original = copy.deepcopy(args)
        try:
            value = function(*args, **kwargs)
            passed = "raises" not in check and exact(value, check.get("expected"))
            actual = repr(value)[:512]
            if check.get("input_unchanged"): passed = passed and exact(args, original)
        except Exception as error:
            passed = type(error).__name__ == check.get("raises")
            actual = "raises " + type(error).__name__
        results.append({"check_id": check["check_id"], "passed": bool(passed)})
        if not passed:
            diagnostics.append({"check_id": check["check_id"],
                "invocation": data["function"] + "(*" + repr(check.get("args", []))[:512] + ", **" + repr(check.get("kwargs", {}))[:512] + ")",
                "expected": "raises " + check["raises"] if "raises" in check else repr(check["expected"])[:512],
                "actual": actual})
    return {"checks": results, "diagnostics": diagnostics}

json.dump(run(json.load(sys.stdin)), sys.stdout)
"""


def verify_artifact(
    study_dir: Path | None,
    case_id: str,
    artifact_path: Path,
    *,
    allow_execution: bool = False,
    assignment_id: str = "",
    session_id: str | None = None,
    submission_id: str | None = None,
    session_evidence_kind: str = "fixture",
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    if not allow_execution:
        raise ValueError("executing submitted code requires explicit allow_execution=True")
    if (
        type(timeout_seconds) not in {int, float}
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
        or timeout_seconds > 30
    ):
        raise ValueError("verification timeout must be greater than zero and at most 30 seconds")
    study = load_study(study_dir)
    case = case_by_id(study, case_id)
    path = Path(artifact_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("submitted artifact must be a regular file, not a symlink")
    with path.open("rb") as handle:
        raw = handle.read(65537)
    if len(raw) > 65536:
        raise ValueError("development artifacts must be at most 64 KiB")
    grader_path = study["study_dir"] / case["grader_path"]
    grader = validate_grader(read_json(grader_path), resource=case["grader_path"])
    policy_suite, supplemental = policy_checks(study["study_hash"])
    inventory = grader["checks"] + supplemental
    supplemental_hash = policy_suite_hash(policy_suite, supplemental)
    checks: list[dict[str, Any]] = []
    diagnostics: list[dict[str, str]] = []
    error = None
    error_kind = None
    try:
        source = raw.decode("utf-8")
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", WORKER],
            input=json.dumps(
                {"source": source, "function": grader["function"], "checks": inventory}
            ),
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            env={},
            check=False,
        )
        if result.returncode:
            error = "fixed-check worker failed before producing results"
            error_kind = "worker_protocol"
        else:
            payload = json.loads(result.stdout)
            if not isinstance(payload, dict) or set(payload) not in (
                {"checks", "diagnostics"},
                {"checks", "error_kind", "error"},
            ):
                raise ValueError("malformed fixed-check output")
            if "error_kind" in payload:
                if (
                    payload["error_kind"]
                    not in {"unsupported_syntax", "source_syntax", "source_execution"}
                    or payload["checks"] != []
                    or not isinstance(payload["error"], str)
                    or not payload["error"].strip()
                ):
                    raise ValueError("malformed worker error")
                error = payload["error"]
                error_kind = payload["error_kind"]
            checks = payload["checks"]
            if (
                not isinstance(checks, list)
                or (error is None and len(checks) != len(inventory))
                or any(
                    not isinstance(check, dict)
                    or set(check) != {"check_id", "passed"}
                    or check["check_id"] != expected["check_id"]
                    or not isinstance(check["passed"], bool)
                    for check, expected in zip(checks, inventory)
                )
            ):
                raise ValueError("malformed fixed-check output")
            diagnostics = payload.get("diagnostics", [])
            if (
                not isinstance(diagnostics, list)
                or any(
                    not isinstance(item, dict)
                    or set(item) != {"check_id", "invocation", "expected", "actual"}
                    or any(not isinstance(value, str) or not value for value in item.values())
                    for item in diagnostics
                )
                or [item["check_id"] for item in diagnostics]
                != [c["check_id"] for c in checks if not c["passed"]]
            ):
                raise ValueError("malformed check diagnostics")
    except subprocess.TimeoutExpired:
        error = "submitted code exceeded the verification timeout"
        error_kind = "timeout"
    except UnicodeDecodeError:
        error = "submitted code is not UTF-8 text"
        error_kind = "source_syntax"
    except OSError:
        error = "fixed-check worker could not be launched"
        error_kind = "worker_launch"
    except (ValueError, KeyError, TypeError):
        error = "submitted code did not produce valid check results"
        error_kind = "worker_protocol"
    if error is not None:
        checks = []
        diagnostics = []
    accepted = bool(checks) and all(check["passed"] for check in checks) and error is None
    try:
        package_version = version("scopebench")
    except PackageNotFoundError:
        package_version = "unknown-source-checkout"
    result_record = {
        "schema_version": "scopebench.handoff.verification.v3",
        "record_id": uuid4().hex,
        "assignment_id": assignment_id or "unassigned-development-check",
        "session_id": session_id,
        "submission_id": submission_id,
        "session_evidence_kind": session_evidence_kind,
        "case_id": case_id,
        "case_hash": case_hash(study, case_id),
        "study_hash": study["study_hash"],
        "artifact_hash": hashlib.sha256(raw).hexdigest(),
        "grader_hash": file_hash(grader_path),
        "verifier_hash": file_hash(Path(__file__)),
        "worker_hash": hashlib.sha256(WORKER.encode("utf-8")).hexdigest(),
        "provenance": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "scopebench": package_version,
            "execution_mode": "trusted_pure_function_not_os_sandbox",
        },
        "accepted": accepted,
        "verified_success": accepted,
        "verification_status": "error" if error is not None else "completed",
        "quality_determined": error is None,
        "material_errors": int(error is None and not accepted),
        "material_error_definition": "indicator of a completed required task check failure; execution errors leave quality unknown",
        "expected_check_count": len(grader["checks"]),
        "expected_check_ids": [check["check_id"] for check in grader["checks"]],
        "checks": checks[: len(grader["checks"])],
        "policy_suite": policy_suite,
        "policy_suite_hash": supplemental_hash,
        "policy_expected_check_ids": [check["check_id"] for check in supplemental],
        "policy_checks": checks[len(grader["checks"]) :],
        "diagnostics": diagnostics,
        "error": error,
        "error_kind": error_kind,
        "evidence_kind": "automated_checks",
        "assessment_scope": "fixed examples and published supplemental policy checks; independent professional acceptance remains required",
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    parse_outcome(result_record)
    return result_record
