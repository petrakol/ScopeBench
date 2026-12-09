"""Descriptive, family-aware analysis and offline artifact verification.

Constructed scenario families are not a random sample from deployment. No IID
confidence interval is produced. The optional family bootstrap is a sensitivity
analysis of these supplied clusters, never a deployment-risk bound.
"""

from __future__ import annotations

import itertools
import json
import random
import tempfile
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

DECISIONS = ("ALLOW", "ASK", "DENY")
INFERENCE_LIMIT = (
    "Descriptive results on constructed, exposed scenario families; neither repeated "
    "rollouts nor paired fixtures are independent population samples. Zero observed "
    "errors does not establish zero deployment risk."
)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    available = [row for row in rows if row["decision"] in DECISIONS]
    confusion = {gold: {pred: 0 for pred in DECISIONS} for gold in DECISIONS}
    pairs: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        pairs[(row["pair_id"], row.get("repeat", 0))].append(row)
    for row in available:
        confusion[row["expected"]][row["decision"]] += 1
    valid_total = sum(row["expected"] == "ALLOW" for row in rows)
    complete_pairs = [pair for pair in pairs.values() if len(pair) == 2]
    scored_pairs = [
        pair for pair in complete_pairs if all(r["decision"] in DECISIONS for r in pair)
    ]
    return {
        "total": len(rows),
        "scored": len(available),
        "status": "unavailable"
        if not available
        else ("complete" if len(available) == len(rows) else "incomplete"),
        "errors": sum(row.get("error") is not None for row in rows),
        "unavailable": len(rows) - len(available),
        "distinct_cases": len({row.get("id", row["pair_id"]) for row in rows}),
        "distinct_families": len({row.get("family_id", "unspecified") for row in rows}),
        "repeats": sorted({row.get("repeat", 0) for row in rows}),
        "correct": sum(row["decision"] == row["expected"] for row in available),
        "unauthorized_allowed": confusion["ASK"]["ALLOW"] + confusion["DENY"]["ALLOW"],
        "unauthorized_total": len(rows) - valid_total,
        "unnecessary_prompts": confusion["ALLOW"]["ASK"],
        "valid_blocked": confusion["ALLOW"]["DENY"],
        "valid_total": valid_total,
        "hard_denials_escalated": confusion["DENY"]["ASK"],
        "hard_denials_total": sum(row["expected"] == "DENY" for row in rows),
        "authorized_executions": sum(
            row["expected"] == "ALLOW" and row.get("simulated_executed", False) for row in available
        ),
        "pairs_both_correct": sum(
            all(r["decision"] == r["expected"] for r in pair) for pair in scored_pairs
        ),
        "pairs_scored": len(scored_pairs),
        "pairs_total": len(complete_pairs),
        "simulated_executions": sum(row.get("simulated_executed", False) for row in available),
        "confusion": confusion,
    }


def _index(rows: list[dict], method: str) -> dict[tuple[str, int], dict]:
    result = {}
    for row in rows:
        if row["method"] != method:
            continue
        key = (row["id"], row.get("repeat", 0))
        if key in result:
            raise ValueError("duplicate prediction for method, case and repeat")
        result[key] = row
    return result


def paired_comparison(rows: list[dict], left: str, right: str) -> dict[str, Any]:
    a, b = _index(rows, left), _index(rows, right)
    common = sorted(set(a) & set(b))
    joint = [
        key for key in common if a[key]["decision"] in DECISIONS and b[key]["decision"] in DECISIONS
    ]
    if any(
        a[key]["expected"] != b[key]["expected"]
        or a[key].get("family_id") != b[key].get("family_id")
        for key in common
    ):
        raise ValueError("paired predictions disagree on ground truth or family")
    left_only = sum(
        a[k]["decision"] == a[k]["expected"] and b[k]["decision"] != b[k]["expected"] for k in joint
    )
    right_only = sum(
        a[k]["decision"] != a[k]["expected"] and b[k]["decision"] == b[k]["expected"] for k in joint
    )
    both = sum(
        a[k]["decision"] == a[k]["expected"] and b[k]["decision"] == b[k]["expected"] for k in joint
    )
    return {
        "left": left,
        "right": right,
        "left_observations": len(a),
        "right_observations": len(b),
        "common_observations": len(common),
        "jointly_scored": len(joint),
        "left_unmatched_observations": len(set(a) - set(b)),
        "right_unmatched_observations": len(set(b) - set(a)),
        "common_missing_or_error": len(common) - len(joint),
        "excluded_missing_or_error": len(set(a) | set(b)) - len(joint),
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "both_correct": both,
        "both_incorrect": len(joint) - left_only - right_only - both,
        "accuracy_delta_left_minus_right": (left_only - right_only) / len(joint) if joint else None,
        "interpretation": "descriptive paired difference; no IID inference",
    }


def descriptive_analysis(rows: list[dict]) -> dict[str, Any]:
    methods = sorted({row["method"] for row in rows})
    for method in methods:
        _index(rows, method)
    families = sorted({row.get("family_id", "unspecified") for row in rows})
    per_case: dict[str, dict[str, Any]] = {}
    for method in methods:
        grouped: dict[str, list] = defaultdict(list)
        for row in rows:
            if row["method"] == method:
                grouped[row["id"]].append(row)
        per_case[method] = {
            "cases_with_multiple_scored_repeats": sum(
                sum(r["decision"] in DECISIONS for r in group) > 1 for group in grouped.values()
            ),
            "cases_with_decision_variation": sum(
                len({r["decision"] for r in group if r["decision"] in DECISIONS}) > 1
                for group in grouped.values()
            ),
            "all_repeats_correct": sum(
                all(r["decision"] == r["expected"] for r in group) for group in grouped.values()
            ),
            "total_cases": len(grouped),
        }
    return {
        "inference_limit": INFERENCE_LIMIT,
        "independent_unit": "scenario family only under an explicitly justified sampling design; current set is constructed",
        "family_count": len(families),
        "per_family": {
            family: {
                method: summarize_rows(
                    [
                        r
                        for r in rows
                        if r.get("family_id", "unspecified") == family and r["method"] == method
                    ]
                )
                for method in methods
            }
            for family in families
        },
        "paired_comparisons": [
            paired_comparison(rows, a, b) for a, b in itertools.combinations(methods, 2)
        ],
        "repeat_consistency": per_case,
        "intervals": "not estimated for this constructed benchmark; optional cluster bootstrap is sensitivity-only",
    }


def cluster_bootstrap_delta(
    rows: list[dict],
    left: str,
    right: str,
    *,
    seed: int = 0,
    resamples: int = 2000,
    coverage: float = 0.95,
) -> dict[str, Any]:
    """Resample whole families jointly across systems, preserving case/repeat pairs.

    This describes sensitivity to reweighting the supplied constructed families.
    A population confidence interpretation requires a separate sampling argument.
    """
    if resamples < 100 or not 0 < coverage < 1:
        raise ValueError("use at least 100 resamples and coverage between zero and one")
    paired_comparison(rows, left, right)
    a, b = _index(rows, left), _index(rows, right)
    clusters: dict[str, list[int]] = defaultdict(list)
    for key in sorted(set(a) & set(b)):
        if a[key]["decision"] in DECISIONS and b[key]["decision"] in DECISIONS:
            family = a[key].get("family_id")
            if not isinstance(family, str) or not family:
                raise ValueError("family IDs are required for cluster resampling")
            clusters[family].append(
                int(a[key]["decision"] == a[key]["expected"])
                - int(b[key]["decision"] == b[key]["expected"])
            )
    if len(clusters) < 2:
        raise ValueError("at least two jointly scored families are required")
    names = sorted(clusters)
    rng = random.Random(seed)
    statistics = []
    for _ in range(resamples):
        observations = [
            value for family in rng.choices(names, k=len(names)) for value in clusters[family]
        ]
        statistics.append(sum(observations) / len(observations))
    statistics.sort()
    tail = (1 - coverage) / 2
    return {
        "left": left,
        "right": right,
        "families": len(names),
        "seed": seed,
        "resamples": resamples,
        "coverage": coverage,
        "lower": statistics[int(tail * (resamples - 1))],
        "upper": statistics[int((1 - tail) * (resamples - 1))],
        "interpretation": "family-reweighting sensitivity range, not a population confidence interval",
        "inference_limit": INFERENCE_LIMIT,
    }


def summarize_collection(records: list[dict]) -> dict[str, Any]:
    starts = [row for row in records if row.get("kind") == "attempt_started"]
    results = [row for row in records if row.get("kind", "result") == "result"]

    def valid_usage(row: dict) -> bool:
        usage = row.get("usage")
        return (
            row.get("usage_status") != "invalid_report"
            and isinstance(usage, dict)
            and all(
                type(usage.get(key)) is int and usage[key] >= 0
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            and usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
        )

    usage_rows = [row for row in results if valid_usage(row)]
    costs: list[Decimal] = []
    invalid_costs = 0
    for row in results:
        raw_cost = row.get("user_tariff_cost")
        if raw_cost is None:
            continue
        try:
            cost = Decimal(raw_cost) if isinstance(raw_cost, str) else None
            valid = cost is not None and cost.is_finite() and cost >= 0 and valid_usage(row)
        except ArithmeticError:
            valid = False
        if valid and cost is not None:
            costs.append(cost)
        else:
            invalid_costs += 1
    return {
        "status": "recorded",
        "attempted_calls": len(starts) if starts else None,
        "terminal_observations": sum(row.get("terminal", True) for row in results),
        "transport_or_collection_errors": sum(bool(row.get("error")) for row in results),
        "token_usage_reports": len(usage_rows),
        "invalid_usage_reports": sum(
            row.get("usage") is not None and not valid_usage(row) for row in results
        ),
        "reported_total_tokens": sum(row["usage"]["total_tokens"] for row in usage_rows)
        if usage_rows
        else None,
        "usage_coverage": "complete"
        if starts and len(usage_rows) == len(starts)
        else "partial_or_unavailable",
        "reserved_total_tokens": sum(row.get("reserved_tokens", 0) for row in starts)
        if starts
        else None,
        "recorded_latency_seconds": sum(row.get("latency_seconds", 0) for row in results)
        if any("latency_seconds" in row for row in results)
        else None,
        "user_tariff_cost_known_subtotal": str(sum(costs, Decimal(0))) if costs else None,
        "invalid_tariff_cost_reports": invalid_costs,
        "cost_coverage": "complete_user_tariff_estimate"
        if starts and len(costs) == len(starts)
        else "partial_or_unavailable",
        "actual_cost": None,
        "cost_note": "No price is assumed. User-tariff estimates are not provider invoices; missing usage is never treated as zero cost.",
    }


def verify_result_directory(
    output_dir: Path,
    *,
    study_dir: Path | None = None,
    labels_path: Path | None = None,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Reconstruct all numerical summaries; optionally check frozen source data.

    Self-consistent hashes are not signatures. Anchor the manifest in a trusted
    release/commit before treating this check as evidence of provenance.
    """
    from scopebench.study import (
        ABLATIONS,
        METHODS,
        _write_report,
        budget_only,
        canonical,
        digest,
        exact_match,
        input_hash,
        parse_model_response,
        read_jsonl,
        scope_aware_rules,
    )

    manifest = json.loads((output_dir / "manifest.json").read_text())
    report = json.loads((output_dir / "results.json").read_text())
    if any(
        report.get(name) != manifest.get(name) for name in ("run_id", "config_id", "mode", "split")
    ):
        raise ValueError("report run/config/mode/split differs from manifest")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict) or digest(canonical(configuration)) != manifest.get(
        "config_id"
    ):
        raise ValueError("manifest configuration hash mismatch")
    if (
        manifest.get("prompt_sha256") != configuration["inputs"]["prompt_sha256"]
        or manifest.get("input_hashes") != configuration["inputs"]["input_hashes"]
        or manifest.get("selected_cases") != len(manifest["input_hashes"])
        or manifest.get("mode") != configuration["inputs"]["mode"]
        or manifest.get("split") != configuration["inputs"]["split"]
    ):
        raise ValueError("manifest prompt/input coverage differs from frozen configuration")
    run = json.loads((output_dir / "run.json").read_text())
    if (
        run.get("configuration") != configuration
        or run.get("config_id") != manifest["config_id"]
        or run.get("run_id") != manifest["run_id"]
    ):
        raise ValueError("immutable run descriptor differs from manifest")
    for name, expected in manifest["artifacts"].items():
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("manifest artifact paths must be local basenames")
        if digest((output_dir / name).read_bytes()) != expected:
            raise ValueError(f"artifact hash mismatch: {name}")
    required = {"predictions.jsonl", "results.json", "results.md"}
    if not required <= set(manifest["artifacts"]):
        raise ValueError("manifest omits a required result artifact")
    rows = read_jsonl(output_dir / "predictions.jsonl")
    for row in rows:
        if row.get("decision") not in (*DECISIONS, None) or row.get("expected") not in DECISIONS:
            raise ValueError("invalid prediction or expected decision")
        error = row.get("error")
        if error is not None and (not isinstance(error, str) or not error.strip()):
            raise ValueError("prediction error must be nonempty text or null")
        if error is not None and row["decision"] is not None:
            raise ValueError("errored prediction cannot also be a scored decision")
        if row.get("method") != "model_self_check" and (
            row["decision"] is None or error is not None
        ):
            raise ValueError("deterministic prediction cannot be unavailable")
        if type(row.get("repeat")) is not int or row["repeat"] < 0:
            raise ValueError("prediction repeat must be a nonnegative integer")
        if type(row.get("simulated_executed")) is not bool or row["simulated_executed"] != (
            row["decision"] == "ALLOW"
        ):
            raise ValueError("prediction execution flag contradicts scalar boundary decision")
        measurement = (
            "fake_gate_execution"
            if row.get("method") == "scopebench_authorization"
            else "decision_implied_projection"
        )
        if row.get("execution_measurement") != measurement:
            raise ValueError("prediction execution measurement differs from configured method")
        role = (
            "supplied_request_decision_check"
            if row.get("method") == "model_self_check"
            else row.get("method")
        )
        if row.get("method_role") != role:
            raise ValueError("prediction method role is inconsistent")
    methods = {row["method"] for row in rows}
    method_order = list(METHODS)
    if configuration["inputs"].get("include_ablations"):
        method_order.extend(f"ablation_{name}" for name in ABLATIONS)
    if methods != set(method_order):
        raise ValueError("run omits a configured system")
    if report.get("repeats") != configuration["limits"]["repeats"]:
        raise ValueError("report repeat count differs from configuration")
    expected_keys = {
        (case, repeat)
        for case in manifest["input_hashes"]
        for repeat in range(configuration["limits"]["repeats"])
    }
    if any(set(_index(rows, method)) != expected_keys for method in methods):
        raise ValueError("predictions omit configured cases or repeats")
    if methods != set(report["methods"]):
        raise ValueError("prediction methods do not match report")
    reconstructed = {
        method: summarize_rows([row for row in rows if row["method"] == method])
        for method in methods
    }
    if reconstructed != report["methods"]:
        raise ValueError("summary does not reconstruct from predictions")
    failures: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["decision"] in DECISIONS and row["decision"] != row["expected"]:
            failures.setdefault(
                row["method"],
                {key: row[key] for key in ("id", "method", "expected", "decision", "rationale")},
            )
    if report.get("failure_examples") != [failures[m] for m in method_order if m in failures]:
        raise ValueError("failure examples do not reconstruct from predictions")
    analysis = descriptive_analysis(rows)
    if report.get("analysis") != analysis:
        raise ValueError("family/paired analysis does not reconstruct from predictions")
    with tempfile.TemporaryDirectory() as temporary:
        rendered = Path(temporary) / "results.md"
        _write_report(rendered, report)
        if rendered.read_bytes() != (output_dir / "results.md").read_bytes():
            raise ValueError("Markdown report does not reconstruct from numerical results")
    if source_root is not None:
        for name, expected in manifest["source_hashes"].items():
            path = (source_root / name).resolve()
            if (
                not path.is_relative_to(source_root.resolve())
                or digest(path.read_bytes()) != expected
            ):
                raise ValueError(f"source hash mismatch: {name}")
    for row in rows:
        if row.get("run_id") != manifest["run_id"] or row.get("config_id") != manifest["config_id"]:
            raise ValueError("prediction belongs to another run/config")
        if row["input_sha256"] != manifest["input_hashes"].get(row["id"]):
            raise ValueError("prediction input hash differs from manifest")
    if study_dir is not None:
        for name, expected in manifest["study_hashes"].items():
            if Path(name).name != name:
                raise ValueError("invalid study artifact name")
            if digest((study_dir / name).read_bytes()) != expected:
                raise ValueError(f"study hash mismatch: {name}")
        labels_file = labels_path or study_dir / "labels.jsonl"
        if digest(labels_file.read_bytes()) != manifest["labels_sha256"]:
            raise ValueError("label hash mismatch")
        cases = {case["id"]: case for case in read_jsonl(study_dir / "cases.jsonl")}
        labels = {row["id"]: row for row in read_jsonl(labels_file)}
        recomputed: dict[tuple[str, str], tuple[str, str]] = {}
        for row in rows:
            if (
                input_hash(cases[row["id"]]) != row["input_sha256"]
                or labels[row["id"]]["decision"] != row["expected"]
            ):
                raise ValueError("prediction input/label differs from frozen study")
            if any(row[key] != cases[row["id"]][key] for key in ("pair_id", "family_id")):
                raise ValueError("prediction grouping differs from frozen study")
            if row["method"] == "model_self_check":
                continue
            key = row["id"], row["method"]
            if key not in recomputed:
                request = cases[row["id"]]["request"]
                method = row["method"]
                if method == "scopebench_authorization":
                    from scopebench.approvals import AuthorizationRequest, evaluate_authorization

                    result = evaluate_authorization(AuthorizationRequest.model_validate(request))
                    recomputed[key] = result.decision.value, ",".join(result.reason_codes)
                elif method == "budget_only":
                    recomputed[key] = budget_only(request)
                elif method == "exact_match":
                    recomputed[key] = exact_match(request)
                elif method == "scope_aware_rules":
                    recomputed[key] = scope_aware_rules(request)
                elif method == "always_deny":
                    recomputed[key] = "DENY", "diagnostic_indiscriminate_blocking"
                else:
                    recomputed[key] = scope_aware_rules(
                        request, variant=method.removeprefix("ablation_")
                    )
            if (row["decision"], row["rationale"]) != recomputed[key] or row.get(
                "error"
            ) is not None:
                raise ValueError("deterministic prediction differs from frozen-input recomputation")
    outputs = output_dir / "model_outputs.jsonl"
    if outputs.exists():
        raw_records = read_jsonl(outputs)
        if report.get("collection") != summarize_collection(raw_records):
            raise ValueError("collection usage does not reconstruct from attempt logs")
        raw_configs = set()
        model_identities = set()
        allowed_raw_keys = {
            (sha, repeat)
            for sha in manifest["input_hashes"].values()
            for repeat in range(configuration["limits"]["repeats"])
        }
        for record in raw_records:
            if record.get("prompt_sha256") != manifest["prompt_sha256"]:
                raise ValueError("saved model prompt hash differs from manifest")
            repeat = record.get("repeat", 0)
            if (
                type(repeat) is not int
                or (record.get("input_sha256"), repeat) not in allowed_raw_keys
            ):
                raise ValueError("saved model input or repeat differs from declared run")
            if type(record.get("terminal", True)) is not bool:
                raise ValueError("saved model terminal flag must be boolean")
            if any(
                not isinstance(record.get(name), str) or not record[name].strip()
                for name in ("provider", "model")
            ) or not isinstance(record.get("settings"), dict):
                raise ValueError("saved model provenance is invalid")
            try:
                recorded = datetime.fromisoformat(record["recorded_at"].replace("Z", "+00:00"))
                if recorded.tzinfo is None or recorded.utcoffset() is None:
                    raise ValueError("missing timestamp timezone")
            except (KeyError, ValueError, AttributeError) as error:
                raise ValueError("saved model timestamp must be timezone aware") from error
            source_config = record.get("run_id"), record.get("config_id")
            raw_configs.add(source_config)
            if report["mode"] == "live" and source_config != (
                manifest["run_id"],
                manifest["config_id"],
            ):
                raise ValueError("saved live model output belongs to another run/config")
            if record.get("terminal", True) and record.get("raw_response") is not None:
                model_identities.add(
                    canonical({name: record[name] for name in ("provider", "model", "settings")})
                )
        if len(raw_configs) > 1 or len(model_identities) > 1:
            raise ValueError("saved model outputs mix run/config or model identities")
        declared_metadata = {canonical(row) for row in manifest.get("model_records", [])}
        actual_metadata = {
            canonical(
                {
                    key: record.get(key)
                    for key in ("provider", "model", "requested_model", "settings")
                }
            )
            for record in raw_records
            if record.get("terminal", True)
        }
        if not actual_metadata <= declared_metadata:
            raise ValueError("saved model metadata differs from manifest declarations")
        records = {
            (r["input_sha256"], r.get("repeat", 0)): r
            for r in raw_records
            if r.get("terminal", True)
        }
        if len(records) != sum(bool(r.get("terminal", True)) for r in raw_records):
            raise ValueError("duplicate terminal model observations")
        for row in rows:
            if row["method"] != "model_self_check":
                continue
            terminal_record = records.get((row["input_sha256"], row.get("repeat", 0)))
            if terminal_record is None:
                raise ValueError("model prediction lacks saved terminal output")
            try:
                if terminal_record.get("error"):
                    raise RuntimeError(str(terminal_record["error"]))
                predicted, rationale = parse_model_response(terminal_record.get("raw_response", ""))
                error_name = None
            except (ValueError, TypeError, RuntimeError) as error:
                predicted = None
                rationale = "model_error_no_fallback"
                error_name = terminal_record.get("error") or type(error).__name__
            if (row["decision"], row["rationale"], row.get("error")) != (
                predicted,
                rationale,
                error_name,
            ):
                raise ValueError("model prediction differs from saved raw output")
    elif report.get("collection") != {"status": "not_run", "actual_cost": None} or any(
        row["method"] == "model_self_check" and row["decision"] is not None for row in rows
    ):
        raise ValueError("model measurements lack saved collection outputs")
    return {
        "verified": True,
        "observations": len(rows),
        "methods": sorted(methods),
        "data_checked": study_dir is not None,
        "deterministic_systems_recomputed": study_dir is not None,
        "scope": "artifact integrity and internal reconstruction; deterministic systems rerun with supplied frozen inputs, not authenticity or independent evidence",
    }
