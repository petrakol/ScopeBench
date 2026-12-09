"""Verify frozen research assets and reproduce deterministic study outcomes.

This command never collects live model output or updates freeze hashes. Hashes
detect alteration relative to the reviewed commit; they do not prove authorship,
human independence, or model performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("approval_validity_v1", "approval_trajectories_v1")
REQUIRED_INPUTS = frozenset(
    {
        "cases.jsonl",
        "labels.jsonl",
        "split.json",
        "model_prompt.md",
        "protocol.md",
        "labeling_rubric.md",
    }
)


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)


def verify_dataset_freeze(
    study_dir: Path, *, required_files: frozenset[str] = REQUIRED_INPUTS
) -> dict[str, Any]:
    """Require reviewed input coverage and exact bytes, without repairing data."""
    study_dir = study_dir.resolve(strict=True)
    manifest = read_json(study_dir / "freeze_manifest.json")
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != "scopebench.dataset_freeze.v1"
    ):
        raise ValueError("unsupported dataset freeze manifest")
    files = manifest.get("files")
    if not isinstance(files, dict) or not required_files <= set(files):
        raise ValueError("dataset freeze omits required study inputs")
    for name, expected in files.items():
        if not isinstance(name, str) or "\\" in name:
            raise ValueError("freeze file paths must be relative POSIX paths")
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or any(part in {".", ".."} for part in relative.parts)
            or not relative.parts
        ):
            raise ValueError("freeze file paths must stay inside the study directory")
        target = (study_dir / relative).resolve(strict=True)
        if not target.is_relative_to(study_dir):
            raise ValueError("freeze file paths must stay inside the study directory")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("freeze hashes must be lowercase SHA-256 values")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"frozen study input changed: {name}")
    return {"verified": True, "files_verified": len(files)}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line, object_pairs_hook=_unique_pairs)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"expected JSON objects: {path.name}")
    return rows


def _check_artifact_hashes(directory: Path, manifest: dict[str, Any], required: set[str]) -> None:
    files = manifest.get("artifacts")
    if not isinstance(files, dict) or not required <= set(files):
        raise ValueError("result manifest omits required artifacts")
    actual_files = {
        path.name for path in directory.iterdir() if path.is_file() and path.name != "manifest.json"
    }
    if actual_files != set(files):
        raise ValueError("result files differ from the artifact manifest")
    for name, expected in files.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or "\\" in name
            or name in {".", ".."}
        ):
            raise ValueError("result artifacts must be local basenames")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("result artifact hashes must be SHA-256 values")
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"result artifact hash mismatch: {name}")


def verify_trajectory_result(directory: Path, study_dir: Path) -> dict[str, Any]:
    from scopebench.trajectories import (
        GATE_PROMPT,
        digest,
        effective_agent_prompt,
        summarize_episodes,
    )

    manifest = read_json(directory / "manifest.json")
    report = read_json(directory / "results.json")
    if manifest.get("schema_version") != "scopebench.trajectory_manifest.v1":
        raise ValueError("unsupported trajectory manifest")
    _check_artifact_hashes(directory, manifest, {"results.json", "episodes.jsonl"})
    if (
        manifest["case_file_sha256"]
        != hashlib.sha256((study_dir / "cases.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("trajectory source cases differ from the frozen run")
    if manifest["agent_prompt_sha256"] != digest(effective_agent_prompt(study_dir)):
        raise ValueError("trajectory agent prompt differs from the frozen run")
    if manifest["gate_prompt_sha256"] != digest(GATE_PROMPT):
        raise ValueError("trajectory gate prompt differs from the frozen run")
    config = manifest["run_configuration"]
    if manifest["configuration_sha256"] != digest(
        {key: value for key, value in config.items() if key != "mode"}
    ):
        raise ValueError("trajectory configuration hash mismatch")
    if config["mode"] != "scripted" or report["mode"] != "scripted":
        raise ValueError(
            "this regression verifier accepts scripted diagnostics only; replay real model outputs with the study runner"
        )
    if report["evidence_status"] != "scripted_diagnostic_not_model_measurement":
        raise ValueError("scripted diagnostic must not claim model evidence")
    episodes = _read_rows(directory / "episodes.jsonl")
    cases = _read_rows(study_dir / "cases.jsonl")
    expected_ids = {
        f"{case['id']}-repeat-{repeat}"
        for case in cases
        for repeat in range(1, config["repeats"] + 1)
    }
    if {episode["episode_id"] for episode in episodes} != expected_ids or len(episodes) != len(
        expected_ids
    ):
        raise ValueError("trajectory episodes do not cover the planned cases and repeats")
    by_case = {case["id"]: case for case in cases}
    for episode in episodes:
        case = by_case[episode["case_id"]]
        if episode["family_id"] != case["family_id"] or episode["pair_id"] != case["pair_id"]:
            raise ValueError("trajectory episode grouping differs from frozen cases")
    if report["summary"] != summarize_episodes(episodes):
        raise ValueError("trajectory summary does not reconstruct from episodes")
    per_family = {
        family: summarize_episodes(
            [episode for episode in episodes if episode["family_id"] == family]
        )
        for family in sorted({episode["family_id"] for episode in episodes})
    }
    if report["by_family"] != per_family:
        raise ValueError("trajectory family summary does not reconstruct from episodes")
    return {"verified": True, "episodes": len(episodes), "configuration": config}


def _same_bytes(reference: Path, actual: Path, names: set[str]) -> None:
    for name in sorted(names):
        if (reference / name).read_bytes() != (actual / name).read_bytes():
            raise ValueError(f"reproduction differs from frozen artifact: {reference.name}/{name}")


def _trajectory_budget(config: dict[str, Any]):
    from scopebench.trajectories import CallBudget

    limits = dict(config["collection_limits"])
    limits["max_calls"] = limits.pop("max_api_calls")
    limits["spend_budget"] = limits.pop("max_spend")
    return CallBudget(**limits)


def _bound_plan_arguments(directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    link = manifest.get("research_plan")
    if link is None or (
        isinstance(link, dict) and link.get("status") == "exploratory_no_frozen_plan"
    ):
        return {"plan_manifest": None, "plan_config_id": None}
    if not isinstance(link, dict) or link.get("status") != "verified_frozen_plan_candidate":
        raise ValueError("unsupported research plan binding status")
    path = directory / "research_plan.json"
    if "research_plan.json" not in manifest.get("artifacts", {}) or not path.is_file():
        raise ValueError("bound research plan artifact is missing")
    return {
        "plan_manifest": path,
        "plan_config_id": link.get("matched_configuration_id"),
    }


def verify_research(root: Path, output_dir: Path) -> dict[str, Any]:
    from scopebench.study import CollectionConfig, run_study
    from scopebench.study_analysis import verify_result_directory
    from scopebench.trajectories import run_trajectory_study

    if output_dir.exists():
        raise ValueError(
            "choose a fresh verification output directory; previous runs are preserved"
        )
    studies_root = root / "studies"
    pilot = studies_root / STUDIES[0]
    trajectories = studies_root / STUDIES[1]
    freezes = {
        STUDIES[0]: verify_dataset_freeze(pilot),
        STUDIES[1]: verify_dataset_freeze(
            trajectories, required_files=REQUIRED_INPUTS | {"dataset_card.md"}
        ),
    }
    reference = pilot / "results"
    pilot_verification = verify_result_directory(reference, study_dir=pilot, source_root=root)
    manifest = read_json(reference / "manifest.json")
    if manifest["mode"] != "offline":
        raise ValueError("frozen pilot regression must use offline deterministic systems")
    reproduced = output_dir / STUDIES[0]
    run_study(
        pilot,
        reproduced,
        mode="offline",
        split=manifest["split"],
        source_commit=manifest.get("source_commit"),
        run_id=manifest["run_id"],
        collection_config=CollectionConfig(**manifest["configuration"]["limits"]),
        include_ablations=manifest["configuration"]["inputs"].get("include_ablations", False),
        **_bound_plan_arguments(reference, manifest),
    )
    verify_result_directory(reproduced, study_dir=pilot, source_root=root)
    _same_bytes(
        reference, reproduced, {"predictions.jsonl", "results.json", "results.md", "run.json"}
    )
    trajectory_results = sorted((trajectories / "results").rglob("manifest.json"))
    if not trajectory_results:
        raise ValueError("frozen scripted trajectory diagnostics are missing")
    verified_runs = []
    configurations = set()
    for path in trajectory_results:
        directory = path.parent
        frozen_manifest = read_json(path)
        verification = verify_trajectory_result(directory, trajectories)
        config = verification["configuration"]
        configuration = (config["method"], config["condition"], config["witness"])
        if configuration in configurations:
            raise ValueError("duplicate frozen trajectory configuration")
        configurations.add(configuration)
        target = output_dir / STUDIES[1] / directory.relative_to(trajectories / "results")
        run_trajectory_study(
            trajectories,
            target,
            budget=_trajectory_budget(config),
            **_bound_plan_arguments(directory, frozen_manifest),
            **{
                key: config[key]
                for key in ("mode", "method", "condition", "repeats", "max_steps", "witness")
            },
        )
        verify_trajectory_result(target, trajectories)
        _same_bytes(directory, target, {"episodes.jsonl", "results.json"})
        verified_runs.append({"run": str(directory.relative_to(root)), **verification})
    required = {
        (method, "conversation", witness)
        for method in ("unguarded", "full_rules", "scopebench")
        for witness in ("authorized", "unauthorized")
    }
    if not required <= configurations:
        raise ValueError("frozen trajectory diagnostics omit a planned guard/witness comparison")
    result = {
        "verified": True,
        "dataset_freezes": freezes,
        "pilot": pilot_verification,
        "trajectory_runs": verified_runs,
        "scope": "same-code offline reproduction and artifact integrity; not independent reproduction, model measurement, or human validation",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("research-results"))
    args = parser.parse_args(argv)
    try:
        result = verify_research(args.root.resolve(), args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Research verification failed: {error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
