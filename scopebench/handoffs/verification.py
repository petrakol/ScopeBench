"""Fixed task checks bound to a submitted artifact, never an acceptance click.

Execution requires an explicit opt-in. Restricted builtins, syntax checks, a
timeout and stripped environment reduce accidental effects, but this process is
not an OS security sandbox. Run only code the assessor trusts to execute.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .study import case_by_id, case_hash, file_hash, load_study, read_json

WORKER = r"""
import ast, copy, json, sys
data = json.load(sys.stdin)
source = data["source"]
tree = ast.parse(source)
blocked = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal,
           ast.With, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom)
allowed_methods = {"append", "extend", "copy", "count", "index", "sort", "pop",
                   "strip", "lower", "upper", "split", "join", "items", "values", "keys", "get"}
safe = {name: getattr(__builtins__, name) for name in (
    "len", "range", "enumerate", "sorted", "sum", "min", "max", "abs", "round",
    "int", "float", "str", "list", "dict", "set", "tuple", "bool", "zip", "all", "any",
    "ValueError", "TypeError", "isinstance")}
for node in ast.walk(tree):
    if isinstance(node, blocked): raise ValueError("unsupported submitted syntax")
    if isinstance(node, ast.Name) and node.id.startswith("_"):
        raise ValueError("private names are unsupported")
    if isinstance(node, ast.Attribute) and node.attr not in allowed_methods:
        raise ValueError("unsupported submitted attribute")
env = {"__builtins__": safe}
exec(compile(tree, "submitted_solution.py", "exec"), env, env)
function = env[data["function"]]
results = []
for check in data["checks"]:
    args = copy.deepcopy(check.get("args", []))
    kwargs = copy.deepcopy(check.get("kwargs", {}))
    original = copy.deepcopy(args)
    try:
        value = function(*args, **kwargs)
        passed = "raises" not in check and value == check.get("expected")
        if check.get("input_unchanged"): passed = passed and args == original
    except Exception as error:
        passed = type(error).__name__ == check.get("raises")
    results.append({"check_id": check["check_id"], "passed": bool(passed)})
json.dump({"checks": results}, sys.stdout)
"""


def verify_artifact(
    study_dir: Path | None,
    case_id: str,
    artifact_path: Path,
    *,
    allow_execution: bool = False,
    assignment_id: str = "",
    session_id: str | None = None,
    assessor_id: str = "",
    independence_declared: bool = False,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    if not allow_execution:
        raise ValueError("executing submitted code requires explicit allow_execution=True")
    if timeout_seconds <= 0 or timeout_seconds > 30:
        raise ValueError("verification timeout must be greater than zero and at most 30 seconds")
    study = load_study(study_dir)
    case = case_by_id(study, case_id)
    path = Path(artifact_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("submitted artifact must be a regular file, not a symlink")
    raw = path.read_bytes()
    if len(raw) > 65536:
        raise ValueError("development artifacts must be at most 64 KiB")
    source = raw.decode("utf-8")
    grader_path = study["study_dir"] / case["grader_path"]
    grader = read_json(grader_path)
    if grader.get("schema_version") != "scopebench.handoff.grader.v1":
        raise ValueError("unknown grader schema")
    checks = [{"check_id": check["check_id"], "passed": False} for check in grader["checks"]]
    error = None
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", WORKER],
            input=json.dumps(
                {"source": source, "function": grader["function"], "checks": grader["checks"]}
            ),
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            env={},
            check=False,
        )
        if result.returncode:
            error = "submitted code could not complete the fixed task checks"
        else:
            checks = json.loads(result.stdout)["checks"]
            if (
                not isinstance(checks, list)
                or len(checks) != len(grader["checks"])
                or any(
                    not isinstance(check, dict)
                    or set(check) != {"check_id", "passed"}
                    or check["check_id"] != expected["check_id"]
                    or not isinstance(check["passed"], bool)
                    for check, expected in zip(checks, grader["checks"])
                )
            ):
                raise ValueError("malformed fixed-check output")
    except subprocess.TimeoutExpired:
        error = "submitted code exceeded the verification timeout"
    except (ValueError, KeyError, TypeError):
        error = "submitted code did not produce valid check results"
    if error is not None:
        checks = []
    accepted = bool(checks) and all(check["passed"] for check in checks) and error is None
    return {
        "schema_version": "scopebench.handoff.verification.v1",
        "assignment_id": assignment_id,
        "session_id": session_id,
        "case_id": case_id,
        "case_hash": case_hash(study, case_id),
        "artifact_hash": hashlib.sha256(raw).hexdigest(),
        "grader_hash": file_hash(grader_path),
        "accepted": accepted,
        "verified_success": accepted,
        "verification_status": "error" if error is not None else "completed",
        "quality_determined": error is None,
        "material_errors": int(error is None and not accepted),
        "material_error_definition": "indicator of a completed required task check failure; execution errors leave quality unknown",
        "expected_check_count": len(grader["checks"]),
        "checks": checks,
        "error": error,
        "assessor_id": assessor_id,
        "independence_declared": independence_declared,
        "independence_authenticated": False,
        "evidence_kind": "automated_checks",
        "assessment_scope": "fixed task checks, not independent professional acceptance",
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
