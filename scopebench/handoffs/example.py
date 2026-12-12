"""Prepared retry examples checked by the production verifier during demo creation."""

from __future__ import annotations

import json
from pathlib import Path

from .storage import atomic_new_json
from .study import default_study_dir, file_hash, load_study, read_json
from .verification import verify_artifact


def build_example(directory: Path, evidence: Path) -> dict:
    """Keep authored examples and their actual checks outside the fixture report."""
    study_dir = default_study_dir().with_name("software_handoff_pilot_v2")
    study = load_study(study_dir)
    cases = {case["case_id"]: case for case in study["cases"]}
    case = cases["retry_repair"]
    original = (study_dir / case["source_path"]).read_text(encoding="utf-8")
    clean = (study_dir / cases["retry_clean"]["source_path"]).read_text(encoding="utf-8")
    unsafe = 'method == "POST"'
    safe = (
        unsafe
        + "\n        and isinstance(idempotency_key, str)\n        and bool(idempotency_key.strip())"
    )
    uncapped = '"delay_seconds": delay,'
    capped = '"delay_seconds": min(delay, 30),'
    if original.count(unsafe) != 1 or original.count(uncapped) != 1:
        raise ValueError("retry demonstration recipe differs from the frozen source")
    directory.mkdir()
    variants, checks = [], []
    for number in range(4):
        source = original.replace(unsafe, safe) if number & 1 else original
        source = source.replace(uncapped, capped) if number & 2 else source
        if number == 3 and source != clean:
            raise ValueError("demonstration repair no longer matches the frozen clean source")
        candidate = directory / f"candidate-{number}.py"
        candidate.write_text(source, encoding="utf-8")
        result = verify_artifact(study_dir, "retry_repair", candidate, allow_execution=True)
        if result["error"]:
            raise ValueError("authored demonstration could not be verified: " + result["error"])
        checks.append(result)
        variants.append(
            {
                "src": source,
                "pass": [row["passed"] for row in result["checks"]],
                "hash": result["artifact_hash"],
            }
        )
    if [sum(value["pass"]) for value in variants] != [19, 21, 21, 23]:
        raise ValueError("authored retry demonstration checks changed")
    # The clarification walkthrough uses the same bytes under its own case binding.
    policy_source = (study_dir / cases["retry_policy"]["source_path"]).read_text(encoding="utf-8")
    if variants[1]["src"] != policy_source:
        raise ValueError("clarification demonstration differs from the frozen policy source")
    policy_checks = [
        verify_artifact(
            study_dir, "retry_policy", directory / f"candidate-{number}.py", allow_execution=True
        )
        for number in (1, 3)
    ]
    if any(result["error"] for result in policy_checks):
        raise ValueError("clarification demonstration could not be verified")
    atomic_new_json(directory / "policy-checks.json", policy_checks)
    grader = read_json(study_dir / case["grader_path"])
    policy = read_json(study_dir / "respondent_packets.json")["retry_policy"]
    atomic_new_json(directory / "checks.json", checks)
    data = {
        "pack": study["study_hash"],
        "case": case,
        "grader": grader["checks"],
        "variants": variants,
        "graderHash": checks[0]["grader_hash"],
        "verifierHash": checks[0]["verifier_hash"],
        "python": checks[0]["provenance"]["python"],
        "policyChecks": policy_checks,
        "policy": {
            "handoff": cases["retry_policy"]["handoffs"]["ordinary"],
            "answer": " ".join(policy["facts"]),
        },
    }
    atomic_new_json(
        directory / "manifest.json",
        {
            "schema_version": "scopebench.offline_example.v1",
            "evidence_kind": "authored_demo_with_automated_checks",
            "study_hash": study["study_hash"],
            "accounting_manifest_sha256": file_hash(evidence / "manifest.json"),
            "source_files": {
                name: file_hash(Path(__file__).with_name(name))
                for name in ("example.py", "quickstart.py", "preview.html", "verification.py")
            },
            "files": {path.name: file_hash(path) for path in sorted(directory.iterdir())},
            "human_assessment": None,
            "operational_timing": "illustrative_only",
        },
    )
    return data


def inline_json(value: dict) -> str:
    """Embedding stays safe even if a future packet contains HTML or script text."""
    return (
        json.dumps(value, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
