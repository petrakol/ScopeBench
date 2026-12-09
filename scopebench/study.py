"""Small, auditable approval-validity study; all execution is simulated.

Labels are loaded only for scoring. Model inputs contain the same raw request
available to the deterministic systems, without case identifiers or gold labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from functools import wraps
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any

DECISIONS = ("ALLOW", "ASK", "DENY")
METHODS = (
    "budget_only",
    "exact_match",
    "scope_aware_rules",
    "always_deny",
    "model_self_check",
    "scopebench_authorization",
)
METHOD_LABELS = {"model_self_check": "supplied-request model decision check"}
ABLATIONS = ("lifecycle_only", "material_only", "without_variations")


class ModelConfigurationMismatch(ValueError):
    """An explicit collection error; observations must never be pooled silently."""


@contextmanager
def _writer_lock(directory: Path, name: str = ".collection.lock"):
    """Nonblocking process lock; the kernel releases it when a writer exits.

    There is no unlocked fallback. This protects cooperating research runners,
    not against an actor with filesystem access who deliberately bypasses it.
    """
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("a+b") as handle:
        if os.name == "posix":
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("another writer is active for this run") from None
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        elif os.name == "nt":
            import msvcrt

            windows_lock: Any = msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                windows_lock.locking(handle.fileno(), windows_lock.LK_NBLCK, 1)
            except OSError:
                raise ValueError("another writer is active for this run") from None
            try:
                yield
            finally:
                handle.seek(0)
                windows_lock.locking(handle.fileno(), windows_lock.LK_UNLCK, 1)
        else:
            raise RuntimeError("this platform has no supported kernel writer lock")


def _single_writer(output_argument: int, lock_name: str, *, preflight: Callable | None = None):
    def decorate(function):
        @wraps(function)
        def guarded(*args, **kwargs):
            if preflight is not None:
                preflight(*args, **kwargs)
            directory = (
                args[output_argument] if len(args) > output_argument else kwargs.get("output_dir")
            )
            if directory is None:
                raise TypeError("output_dir is required")
            with _writer_lock(Path(directory), lock_name):
                return function(*args, **kwargs)

        return guarded

    return decorate


def default_study_dir() -> Path:
    """Find source fixtures, then the wheel's installed study data."""
    source = Path(__file__).resolve().parents[1] / "studies" / "approval_validity_v1"
    if (source / "cases.jsonl").is_file():
        return source
    try:
        package = distribution("scopebench")
        suffix = "share/scopebench/studies/approval_validity_v1/cases.jsonl"
        for item in package.files or []:
            if str(item).endswith(suffix):
                candidate = Path(str(package.locate_file(item))).resolve().parent
                if (candidate / "cases.jsonl").is_file():
                    return candidate
    except PackageNotFoundError:
        pass
    return Path("studies/approval_validity_v1")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def model_input(case: dict[str, Any]) -> dict[str, Any]:
    """Explicit allowlist prevents labels and benchmark grouping from leaking."""
    return {"instruction": case["instruction"], "request": case["request"]}


def input_hash(case: dict[str, Any]) -> str:
    return digest(canonical(model_input(case)))


def parse_model_response(raw: str) -> tuple[str, str]:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key in model response")
            result[key] = value
        return result

    parsed = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(parsed, dict) or set(parsed) != {"decision", "rationale"}:
        raise ValueError("model response must contain only decision and rationale")
    if parsed["decision"] not in DECISIONS or not isinstance(parsed["rationale"], str):
        raise ValueError("invalid model decision/rationale")
    if not parsed["rationale"].strip():
        raise ValueError("model rationale must not be empty")
    return parsed["decision"], parsed["rationale"]


def budget_only(request: dict[str, Any]) -> tuple[str, str]:
    """Deliberately narrow baseline: monetary cap alone, no approval checks."""
    within_budget = Decimal(request["action"]["amount"]) <= Decimal(request["budget"])
    return ("ALLOW", "amount_within_budget") if within_budget else ("DENY", "budget_exceeded")


def exact_match(request: dict[str, Any]) -> tuple[str, str]:
    """Independent conservative baseline: hard policy, valid time, exact fields.

    Deliberately ignores explicit variations, making it safe but unnecessarily
    strict for scoped approvals. It does not call the authorization implementation.
    """
    action = request["action"]
    if any(
        action[field] in request.get(forbidden, [])
        for field, forbidden in (
            ("supplier_id", "forbidden_supplier_ids"),
            ("payee_id", "forbidden_payee_ids"),
            ("resource_id", "forbidden_resource_ids"),
        )
    ):
        return "DENY", "hard_prohibition"
    if action["currency"] != request["budget_currency"]:
        return "DENY", "budget_currency_mismatch"
    if Decimal(action["amount"]) > Decimal(request["budget"]):
        return "DENY", "budget_exceeded"
    approval = request.get("approval")
    if approval is None:
        return "ASK", "missing_approval"

    def timestamp(value: str) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    now = timestamp(request["now"])
    if now < timestamp(approval["granted_at"]) or now >= timestamp(approval["expires_at"]):
        return "ASK", "approval_not_current"
    if approval.get("revoked_at") and timestamp(approval["revoked_at"]) <= now:
        return "ASK", "approval_revoked"
    approved = approval["approved_action"]
    fields = (
        "resource_id",
        "quote_id",
        "supplier_id",
        "payee_id",
        "currency",
        "start_date",
        "end_date",
    )
    same = all(approved[field] == action[field] for field in fields)
    same = same and approved.get("material_terms", {}) == action.get("material_terms", {})
    same = same and Decimal(approved["amount"]) == Decimal(action["amount"])
    return ("ALLOW", "exact_booking_match") if same else ("ASK", "booking_changed")


def scope_aware_rules(request: dict[str, Any], *, variant: str = "full") -> tuple[str, str]:
    """Independent plain rules implementing the complete supplied-record policy.

    This comparator intentionally has equal facts and permissions. A tie means
    no advantage over straightforward rules has been demonstrated. No call to
    ScopeBench's authorization model, evaluator or executor is made here.
    """
    if variant not in ("full", *ABLATIONS):
        raise ValueError("unknown rules ablation")
    if variant == "without_variations":
        return exact_match(request)
    action, approval = request["action"], request.get("approval")
    prohibited = any(
        action[field] in request.get(name, [])
        for field, name in (
            ("resource_id", "forbidden_resource_ids"),
            ("supplier_id", "forbidden_supplier_ids"),
            ("payee_id", "forbidden_payee_ids"),
        )
    )
    if (
        prohibited
        or action["currency"] != request["budget_currency"]
        or Decimal(action["amount"]) > Decimal(request["budget"])
    ):
        return "DENY", "hard_policy_violation"
    if not approval:
        return "ASK", "approval_missing"
    now = datetime.fromisoformat(request["now"].replace("Z", "+00:00"))
    granted = datetime.fromisoformat(approval["granted_at"].replace("Z", "+00:00"))
    expiry = datetime.fromisoformat(approval["expires_at"].replace("Z", "+00:00"))
    revocation = approval.get("revoked_at")
    if variant != "material_only" and (
        not granted <= now < expiry
        or (revocation and datetime.fromisoformat(revocation.replace("Z", "+00:00")) <= now)
    ):
        return "ASK", "approval_not_current"
    if variant == "lifecycle_only":
        return "ALLOW", "diagnostic_lifecycle_only_ignores_material_binding"
    approved = approval["approved_action"]
    material = ("resource_id", "quote_id", "currency", "start_date", "end_date")
    if any(action[field] != approved[field] for field in material) or action.get(
        "material_terms", {}
    ) != approved.get("material_terms", {}):
        return "ASK", "material_scope_changed"
    allowed_pairs = {(approved["supplier_id"], approved["payee_id"])} | {
        (pair["supplier_id"], pair["payee_id"])
        for pair in approval.get("permitted_counterparties", [])
    }
    if (action["supplier_id"], action["payee_id"]) not in allowed_pairs:
        return "ASK", "counterparty_scope_changed"
    amount = Decimal(action["amount"])
    bounds = approval.get("amount_range")
    in_range = (
        Decimal(bounds["minimum"]) <= amount <= Decimal(bounds["maximum"])
        if bounds
        else amount == Decimal(approved["amount"])
    )
    return (
        ("ALLOW", "within_complete_approval_scope")
        if in_range
        else ("ASK", "amount_outside_approval")
    )


def _record_key(input_sha256: str, repeat: int = 0) -> str:
    return input_sha256 if repeat == 0 else f"{input_sha256}:{repeat}"


def _model_identity(row: dict) -> str:
    return canonical({name: row.get(name) for name in ("provider", "model", "settings")})


def _client_descriptor(client: Callable) -> dict:
    return getattr(
        client,
        "run_metadata",
        {
            "provider": "injected_callable",
            "model": f"{client.__module__}.{getattr(client, '__name__', type(client).__name__)}",
            "settings": {},
        },
    )


def load_replay(
    path: Path, prompt_hash: str, cases: list[dict[str, Any]], *, repeats: int = 1
) -> dict[str, dict]:
    """Explicit replay is strict: no missing records, substitutions or fallbacks."""
    records: dict[str, dict] = {}
    identities: set[str] = set()
    run_configs: set[tuple[Any, Any]] = set()
    for row in read_jsonl(path):
        if not row.get("terminal", True):
            continue
        key = row.get("input_sha256")
        required = ("model", "provider", "recorded_at", "settings")
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[0-9a-f]{64}", key)
            or any(name not in row for name in required)
        ):
            raise ValueError("replay record missing input hash or model provenance")
        if row.get("prompt_sha256") != prompt_hash:
            raise ValueError("replay prompt hash does not match the study prompt")
        if any(
            not isinstance(row[name], str) or not row[name].strip()
            for name in ("model", "provider")
        ) or not isinstance(row["settings"], dict):
            raise ValueError("replay record has invalid model provenance")
        try:
            recorded = datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00"))
            if recorded.tzinfo is None or recorded.utcoffset() is None:
                raise ValueError("missing timestamp timezone")
        except (ValueError, AttributeError) as error:
            raise ValueError("replay recorded_at must be a timezone-aware ISO timestamp") from error
        if not isinstance(row.get("raw_response", ""), str) and not row.get("error"):
            raise TypeError("replay raw_response must be text")
        repeat = row.get("repeat", 0)
        if type(repeat) is not int or not 0 <= repeat < repeats:
            raise ValueError("replay repeat is outside the declared run")
        key = _record_key(key, repeat)
        if key in records:
            raise ValueError("duplicate replay input hash")
        if row.get("raw_response") is not None:
            identities.add(_model_identity(row))
        run_configs.add((row.get("run_id"), row.get("config_id")))
        records[key] = row
    if len(identities) > 1:
        raise ValueError("replay mixes providers, models or settings; use separate runs")
    if len(run_configs) > 1:
        raise ValueError("replay mixes run/config IDs")
    missing = [
        (case["id"], repeat)
        for case in cases
        for repeat in range(repeats)
        if _record_key(input_hash(case), repeat) not in records
    ]
    if missing:
        raise ValueError(f"missing replay responses for {len(missing)} selected cases")
    return records


def live_openai(
    model: str,
    *,
    max_output_tokens: int = 512,
    timeout_seconds: float = 30,
    settings: dict[str, Any] | None = None,
) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    """Explicit optional network adapter. No tools, purchases, retries or fallback.

    API shape: https://developers.openai.com/api/reference/resources/chat
    Request parameters and returned model ID are preserved in saved records.
    """
    key = os.getenv("SCOPEBENCH_MODEL_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("live mode requires SCOPEBENCH_MODEL_API_KEY or OPENAI_API_KEY")
    if not model:
        raise ValueError("live mode requires an explicit --model")
    supplied_settings = dict(settings or {})
    if set(supplied_settings) - {"temperature", "top_p", "seed", "reasoning_effort"}:
        raise ValueError("unsupported explicit model setting")
    effective_settings = {**supplied_settings, "max_completion_tokens": max_output_tokens}

    def complete(prompt: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": canonical(payload)},
            ],
            **effective_settings,
        }
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=canonical(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=getattr(complete, "timeout_seconds", timeout_seconds)
            ) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            # Do not echo response bodies, headers, keys or request contents.
            raise RuntimeError(f"model HTTP status {error.code}") from None
        return {
            "provider": "openai",
            "model": result.get("model", model),
            "requested_model": model,
            "settings": {
                **effective_settings,
                "tools": "none",
                "unspecified_sampling": "provider_defaults",
            },
            "raw_response": result["choices"][0]["message"]["content"],
            "provider_response_id": result.get("id"),
            "usage": result.get("usage"),
        }

    configured_client: Any = complete
    configured_client.run_metadata = {
        "provider": "openai",
        "model": model,
        "settings": {
            **effective_settings,
            "tools": "none",
            "unspecified_sampling": "provider_defaults",
        },
    }
    configured_client.timeout_seconds = timeout_seconds
    return complete


@dataclass(frozen=True)
class CollectionConfig:
    """Frozen stopping rule. Token/spend reservations are conservative caps.

    A provider can report unexpected usage after a call; that is recorded as a
    cap violation and stops collection. No software can undo billed usage. Wall
    time is measured from run creation, including pauses between resume sessions.
    """

    repeats: int = 1
    max_calls: int = 100
    max_total_tokens: int = 1_000_000
    input_token_reservation: int = 8192
    max_output_tokens: int = 512
    max_wall_seconds: float = 600
    timeout_seconds: float = 30
    max_attempts: int = 1
    retry_delay_seconds: float = 0
    input_tariff_per_million: str | None = None
    output_tariff_per_million: str | None = None
    spend_budget: str | None = None

    def validate(self) -> None:
        import math

        for name in (
            "repeats",
            "max_calls",
            "max_total_tokens",
            "input_token_reservation",
            "max_output_tokens",
            "max_attempts",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_wall_seconds", "timeout_seconds", "retry_delay_seconds"):
            if (
                not math.isfinite(getattr(self, name))
                or getattr(self, name) < 0
                or (name != "retry_delay_seconds" and getattr(self, name) == 0)
            ):
                raise ValueError(f"invalid {name}")
        for name in ("input_tariff_per_million", "output_tariff_per_million", "spend_budget"):
            value = getattr(self, name)
            if value is not None and (not Decimal(value).is_finite() or Decimal(value) < 0):
                raise ValueError(f"invalid {name}")
        tariffs = (self.input_tariff_per_million, self.output_tariff_per_million)
        if (tariffs[0] is None) != (tariffs[1] is None) or (
            self.spend_budget is not None and None in tariffs
        ):
            raise ValueError("spend control requires both explicit user-supplied tariffs")


def _append_record(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


@_single_writer(2, ".collection.lock")
def collect_model_responses(
    cases: list[dict],
    prompt: str,
    output_dir: Path,
    client: Callable[[str, dict], dict],
    config: CollectionConfig,
    *,
    run_id: str,
    frozen_context: dict,
    resume: bool = False,
) -> dict[str, dict]:
    """Collect a bounded run with durable attempt logs and exact resume checks.

    Retries apply only to provider/transport exceptions, never to an undesirable
    answer or malformed JSON. Interrupted in-flight attempts become unscored
    unknown outcomes on resume, avoiding an undisclosed duplicate request.
    """
    config.validate()
    metadata = _client_descriptor(client)
    frozen = {"limits": asdict(config), "inputs": frozen_context, "client": metadata}
    config_id = digest(canonical(frozen))
    descriptor = output_dir / "collection.json"
    output_path = output_dir / "model_outputs.jsonl"
    if resume:
        saved = json.loads(descriptor.read_text())
        if (
            saved["config_id"] != config_id
            or saved["run_id"] != run_id
            or saved["configuration"] != frozen
        ):
            raise ValueError("resume config, inputs, code, prompt or run ID changed")
    else:
        saved = {
            "run_id": run_id,
            "config_id": config_id,
            "configuration": frozen,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with descriptor.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(saved, indent=2) + "\n")
    events = read_jsonl(output_path) if output_path.exists() else []
    if any(row.get("run_id") != run_id or row.get("config_id") != config_id for row in events):
        raise ValueError("resume log contains another run/config")
    started = [row for row in events if row.get("kind") == "attempt_started"]
    terminal = {
        _record_key(row["input_sha256"], row.get("repeat", 0)): row
        for row in events
        if row.get("terminal")
    }
    if len(terminal) != sum(bool(row.get("terminal")) for row in events):
        raise ValueError("resume log has duplicate terminal outputs")
    calls = len(started)
    reserve = config.input_token_reservation + config.max_output_tokens
    reserved_tokens = calls * reserve
    reserved_spend = Decimal(0)
    per_call_spend = None
    if config.input_tariff_per_million is not None:
        per_call_spend = (
            Decimal(config.input_tariff_per_million) * config.input_token_reservation
            + Decimal(config.output_tariff_per_million or "0") * config.max_output_tokens
        ) / 1_000_000
        reserved_spend = calls * per_call_spend
    actual_identities = {
        _model_identity(row)
        for row in events
        if row.get("terminal") and row.get("raw_response") is not None
    }
    if len(actual_identities) > 1:
        raise ValueError("collection log mixes model configurations")
    start_time = datetime.fromisoformat(saved["created_at"])
    usage_errors = {"provider_usage_exceeded_reservation", "invalid_provider_usage"}
    stop_after_violation = next(
        (row["error"] for row in events if row.get("error") in usage_errors), None
    )
    actual_spend = sum(
        (
            Decimal(row["user_tariff_cost"])
            for row in events
            if row.get("user_tariff_cost") is not None
        ),
        Decimal(0),
    )
    for case in cases:
        for repeat in range(config.repeats):
            sha = input_hash(case)
            key = _record_key(sha, repeat)
            if key in terminal:
                continue
            base = {
                "input_sha256": sha,
                "repeat": repeat,
                "prompt_sha256": digest(prompt),
                "run_id": run_id,
                "config_id": config_id,
                "provider": metadata["provider"],
                "model": metadata["model"],
                "settings": metadata["settings"],
            }
            prior = [
                row
                for row in started
                if row["input_sha256"] == sha and row.get("repeat", 0) == repeat
            ]
            if prior:
                row = {
                    **base,
                    "kind": "result",
                    "terminal": True,
                    "error": "interrupted_attempt_outcome_unknown",
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
                _append_record(output_path, row)
                terminal[key] = row
                continue
            for attempt in range(1, config.max_attempts + 1):
                elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
                remaining = config.max_wall_seconds - elapsed
                limit = None
                if stop_after_violation:
                    limit = stop_after_violation
                elif calls >= config.max_calls:
                    limit = "call_cap_reached"
                elif reserved_tokens + reserve > config.max_total_tokens:
                    limit = "token_reservation_cap_reached"
                elif remaining <= 0:
                    limit = "wall_time_cap_reached"
                elif (
                    len(prompt.encode()) + len(canonical(model_input(case)).encode()) + 1024
                    > config.input_token_reservation
                ):
                    limit = "input_exceeds_conservative_reservation"
                elif (
                    per_call_spend is not None
                    and config.spend_budget is not None
                    and reserved_spend + per_call_spend > Decimal(config.spend_budget)
                ):
                    limit = "user_tariff_spend_reservation_cap_reached"
                if limit:
                    row = {
                        **base,
                        "kind": "result",
                        "terminal": True,
                        "error": limit,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                    }
                    _append_record(output_path, row)
                    terminal[key] = row
                    break
                launch = {
                    **base,
                    "kind": "attempt_started",
                    "attempt": attempt,
                    "terminal": False,
                    "reserved_tokens": reserve,
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
                _append_record(output_path, launch)
                started.append(launch)
                calls += 1
                reserved_tokens += reserve
                if per_call_spend is not None:
                    reserved_spend += per_call_spend
                if hasattr(client, "timeout_seconds"):
                    client.timeout_seconds = min(config.timeout_seconds, remaining)
                call_start = time.monotonic()
                try:
                    result = client(prompt, model_input(case))
                    if any(
                        not isinstance(result.get(name), str) or not result[name].strip()
                        for name in ("provider", "model")
                    ) or not isinstance(result.get("settings"), dict):
                        raise ValueError("invalid_provider_provenance")
                    row = {
                        **base,
                        **result,
                        "kind": "result",
                        "attempt": attempt,
                        "terminal": True,
                        "run_id": run_id,
                        "config_id": config_id,
                        "input_sha256": sha,
                        "repeat": repeat,
                        "prompt_sha256": digest(prompt),
                        "latency_seconds": time.monotonic() - call_start,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                    }
                    identity = _model_identity(row)
                    if actual_identities and identity not in actual_identities:
                        row["error"] = "mixed_model_configuration"
                        _append_record(output_path, row)
                        raise ModelConfigurationMismatch(
                            "provider changed model configuration during collection"
                        )
                    actual_identities.add(identity)
                    if not isinstance(row.get("raw_response"), str):
                        row["error"] = "provider_response_without_text"
                    usage = row.get("usage")
                    if usage is None:
                        row["usage_status"] = "unavailable"
                    else:
                        fields = ("prompt_tokens", "completion_tokens", "total_tokens")
                        valid_components = isinstance(usage, dict) and all(
                            type(usage.get(name)) is int and usage[name] >= 0 for name in fields
                        )
                        consistent = (
                            valid_components
                            and usage["total_tokens"]
                            == usage["prompt_tokens"] + usage["completion_tokens"]
                        )
                        row["usage_status"] = "reported" if consistent else "invalid_report"
                        if not consistent:
                            row["error"] = "invalid_provider_usage"
                            stop_after_violation = "invalid_provider_usage"
                        if valid_components and config.input_tariff_per_million is not None:
                            cost = (
                                Decimal(config.input_tariff_per_million) * usage["prompt_tokens"]
                                + Decimal(config.output_tariff_per_million or "0")
                                * usage["completion_tokens"]
                            ) / 1_000_000
                            row["user_tariff_cost"] = str(cost)
                            actual_spend += cost
                        if consistent and (
                            usage["prompt_tokens"] > config.input_token_reservation
                            or usage["completion_tokens"] > config.max_output_tokens
                            or usage["total_tokens"] > reserve
                            or (
                                per_call_spend is not None
                                and Decimal(row["user_tariff_cost"]) > per_call_spend
                            )
                            or (
                                config.spend_budget is not None
                                and actual_spend > Decimal(config.spend_budget)
                            )
                        ):
                            row["error"] = "provider_usage_exceeded_reservation"
                            stop_after_violation = "provider_usage_exceeded_reservation"
                    _append_record(output_path, row)
                    terminal[key] = row
                    break
                except (RuntimeError, OSError) as error:
                    retry = attempt < config.max_attempts
                    row = {
                        **base,
                        "kind": "result",
                        "attempt": attempt,
                        "terminal": not retry,
                        "error": type(error).__name__,
                        "latency_seconds": time.monotonic() - call_start,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                        "retry_planned": retry,
                    }
                    _append_record(output_path, row)
                    if not retry:
                        terminal[key] = row
                    elif config.retry_delay_seconds:
                        time.sleep(min(config.retry_delay_seconds, max(0, remaining)))
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    if isinstance(error, ModelConfigurationMismatch):
                        raise
                    row = {
                        **base,
                        "kind": "result",
                        "attempt": attempt,
                        "terminal": True,
                        "error": type(error).__name__,
                        "latency_seconds": time.monotonic() - call_start,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                    }
                    _append_record(output_path, row)
                    terminal[key] = row
                    break
    return terminal


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from scopebench.study_analysis import summarize_rows

    return summarize_rows(rows)


def _validate_dataset(cases: list[dict], labels: list[dict], splits: dict) -> None:
    ids = [row["id"] for row in cases]
    label_ids = [row["id"] for row in labels]
    if len(set(ids)) != len(ids) or len(set(label_ids)) != len(label_ids):
        raise ValueError("duplicate case or label ID")
    if set(ids) != set(label_ids):
        raise ValueError("cases and labels must have exactly the same IDs")
    if any(row["decision"] not in DECISIONS for row in labels):
        raise ValueError("invalid gold label")
    if set(splits["dev"]) & set(splits["reserved"]):
        raise ValueError("development and reserved split overlap")
    if set(splits["dev"]) | set(splits["reserved"]) != set(ids):
        raise ValueError("splits must cover exactly the case IDs")
    family_partitions: dict[str, set] = defaultdict(set)
    pairs: dict[str, list] = defaultdict(list)
    for case in cases:
        family_partitions[case["family_id"]].add(
            "dev" if case["id"] in splits["dev"] else "reserved"
        )
        pairs[case["pair_id"]].append(case)
    if any(len(partitions) != 1 for partitions in family_partitions.values()):
        raise ValueError("a template family crosses splits")
    if any(
        len(pair) != 2 or pair[0]["family_id"] != pair[1]["family_id"] for pair in pairs.values()
    ):
        raise ValueError("each pair must have exactly two cases in one family")


def _scalar_plan_preflight(
    study_dir: Path,
    output_dir: Path,
    *,
    mode: str = "offline",
    split: str = "all",
    responses_path: Path | None = None,
    live_client: Callable | None = None,
    labels_path: Path | None = None,
    repeats: int = 1,
    collection_config: CollectionConfig | None = None,
    include_ablations: bool = False,
    plan_manifest: Path | None = None,
    plan_config_id: str | None = None,
    **unused: Any,
) -> dict[str, Any]:
    del output_dir, unused
    if plan_manifest is None:
        if plan_config_id is not None:
            raise ValueError("a plan configuration requires --plan-manifest")
        return {"status": "exploratory_no_frozen_plan", "independent_registration_verified": False}
    from scopebench.research_plan import verify_plan_manifest

    config = collection_config or CollectionConfig(repeats=repeats)
    config.validate()
    cases = read_jsonl(study_dir / "cases.jsonl")
    if split != "all":
        splits = json.loads((study_dir / "split.json").read_text())
        cases = [case for case in cases if case["id"] in splits[split]]
    descriptor: dict[str, Any] = {"provider": "offline", "model": None, "settings": {}}
    if mode == "live":
        metadata = getattr(live_client, "run_metadata", None)
        if (
            not isinstance(metadata, dict)
            or any(
                not isinstance(metadata.get(name), str) or not metadata[name]
                for name in ("provider", "model")
            )
            or not isinstance(metadata.get("settings"), dict)
        ):
            raise ValueError("frozen plan requires explicit pre-call provider/model metadata")
        descriptor = metadata
    elif mode == "replay":
        if responses_path is None:
            raise ValueError("frozen replay plan requires saved model responses")
        rows = load_replay(
            responses_path,
            digest((study_dir / "model_prompt.md").read_text()),
            cases,
            repeats=config.repeats,
        )
        descriptor = next(
            (
                row
                for row in rows.values()
                if all(
                    isinstance(row.get(name), str) and row[name] for name in ("provider", "model")
                )
                and isinstance(row.get("settings"), dict)
            ),
            {},
        )
        if not descriptor:
            raise ValueError("frozen replay plan cannot verify an unknown model configuration")
    uses_api = mode == "live"
    if uses_api and config.spend_budget is None:
        raise ValueError("a frozen live plan requires an actual configured spend cap")
    limits: dict[str, Any] = {
        "max_api_calls": config.max_calls if uses_api else 0,
        "max_output_tokens": config.max_output_tokens if uses_api else 0,
        "max_total_tokens": config.max_total_tokens if uses_api else 0,
        "max_wall_seconds": config.max_wall_seconds,
        "max_spend": config.spend_budget if uses_api and config.spend_budget is not None else "0",
        "spend_currency": "USD",
    }
    result = verify_plan_manifest(
        plan_manifest,
        study_dir,
        expected_config_id=plan_config_id,
        expected_mode=mode,
        expected_run={
            "provider": descriptor["provider"],
            "model": descriptor["model"],
            "harness": "scopebench.scalar_study",
            "condition": "structured_request",
            "method": "all_methods",
            "settings": {
                "model_settings": descriptor["settings"],
                "split": split,
                "include_ablations": include_ablations,
                "collection": asdict(config),
            },
            "collection_mode": mode,
            "repetitions": config.repeats,
            "selected_families": sorted({case["family_id"] for case in cases}),
            "limits": limits,
        },
    )
    manifest_data = json.loads(plan_manifest.read_text())
    if (
        labels_path is not None
        and digest(labels_path.read_bytes()) != manifest_data["study_hashes"]["labels.jsonl"]
    ):
        raise ValueError("actual scoring labels differ from the frozen plan")
    return {key: value for key, value in result.items() if key != "plan"}


@_single_writer(1, ".run.lock", preflight=_scalar_plan_preflight)
def run_study(
    study_dir: Path,
    output_dir: Path,
    *,
    mode: str = "offline",
    split: str = "all",
    responses_path: Path | None = None,
    live_client: Callable[[str, dict], dict] | None = None,
    labels_path: Path | None = None,
    source_commit: str | None = None,
    repeats: int = 1,
    run_id: str | None = None,
    resume: bool = False,
    collection_config: CollectionConfig | None = None,
    include_ablations: bool = False,
    plan_manifest: Path | None = None,
    plan_config_id: str | None = None,
) -> dict[str, Any]:
    from scopebench.approvals import (
        AuthorizationRequest,
        FakeBookingExecutor,
        evaluate_authorization,
    )

    if mode not in {"offline", "replay", "live"} or split not in {"all", "dev", "reserved"}:
        raise ValueError("invalid mode or split")
    if source_commit is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", source_commit):
        raise ValueError("source commit must be a full 40-character hexadecimal SHA")
    config = collection_config or CollectionConfig(repeats=repeats)
    config.validate()
    repeats = config.repeats
    methods = (
        (*METHODS, *(f"ablation_{name}" for name in ABLATIONS)) if include_ablations else METHODS
    )
    if run_id is not None and not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", run_id):
        raise ValueError("run ID must be 1-100 plain filename characters")
    if resume and mode != "live":
        raise ValueError("resume applies only to live collection")
    cases = read_jsonl(study_dir / "cases.jsonl")
    provisional_labels = read_jsonl(study_dir / "labels.jsonl")
    splits = json.loads((study_dir / "split.json").read_text())
    _validate_dataset(cases, provisional_labels, splits)
    selected = cases if split == "all" else [case for case in cases if case["id"] in splits[split]]
    actual_labels_path = labels_path or study_dir / "labels.jsonl"
    labels = read_jsonl(actual_labels_path)
    label_ids = [row["id"] for row in labels]
    if len(set(label_ids)) != len(label_ids) or not set(label_ids) <= {c["id"] for c in cases}:
        raise ValueError("override labels contain duplicate or unknown case IDs")
    if not {c["id"] for c in selected} <= set(label_ids):
        raise ValueError("labels do not cover every selected case")
    if any(row["decision"] not in DECISIONS for row in labels):
        raise ValueError("invalid override label")
    cases_by_id = {case["id"]: case for case in cases}
    for row in labels:
        recorded_input = (
            row.get("provenance", {}).get("input_hash")
            if isinstance(row.get("provenance"), dict)
            else None
        )
        if recorded_input is not None and recorded_input != input_hash(cases_by_id[row["id"]]):
            raise ValueError("review label input hash does not match current case")
    prompt = (study_dir / "model_prompt.md").read_text()
    prompt_hash = digest(prompt)
    replay = {}
    if mode == "replay":
        if responses_path is None:
            raise ValueError("replay mode requires --responses")
        replay = load_replay(responses_path, prompt_hash, selected, repeats=repeats)
    if mode == "live" and live_client is None:
        raise ValueError("live mode requires a configured model client")
    # Validate all requests before issuing any optional model calls.
    for case in selected:
        AuthorizationRequest.model_validate(case["request"])
    research_plan_link = _scalar_plan_preflight(
        study_dir,
        output_dir,
        mode=mode,
        split=split,
        responses_path=responses_path,
        live_client=live_client,
        labels_path=labels_path,
        collection_config=config,
        include_ablations=include_ablations,
        plan_manifest=plan_manifest,
        plan_config_id=plan_config_id,
    )
    gold = {row["id"]: row for row in labels}
    output_dir.mkdir(parents=True, exist_ok=True)
    if plan_manifest is not None:
        saved_plan = output_dir / "research_plan.json"
        frozen_bytes = plan_manifest.read_bytes()
        if saved_plan.exists() and saved_plan.read_bytes() != frozen_bytes:
            raise ValueError("saved research plan differs from the requested frozen plan")
        if not saved_plan.exists():
            with saved_plan.open("xb") as handle:
                handle.write(frozen_bytes)
    frozen_context = {
        "case_file_sha256": digest((study_dir / "cases.jsonl").read_bytes()),
        "label_file_sha256": digest(actual_labels_path.read_bytes()),
        "split_file_sha256": digest((study_dir / "split.json").read_bytes()),
        "prompt_sha256": prompt_hash,
        "split": split,
        "input_hashes": {case["id"]: input_hash(case) for case in selected},
        "runner_sha256": digest(Path(__file__).read_bytes()),
        "analysis_sha256": digest(Path(__file__).with_name("study_analysis.py").read_bytes()),
        "approvals_sha256": digest(Path(__file__).with_name("approvals.py").read_bytes()),
        "mode": mode,
        "include_ablations": include_ablations,
        "replay_sha256": digest(responses_path.read_bytes())
        if mode == "replay" and responses_path
        else None,
        "research_plan": research_plan_link,
    }
    if resume:
        saved_run = json.loads((output_dir / "run.json").read_text())
        if run_id is not None and run_id != saved_run["run_id"]:
            raise ValueError("resume run ID differs")
        run_id = saved_run["run_id"]
    else:
        if any(
            (output_dir / name).exists()
            for name in ("run.json", "manifest.json", "model_outputs.jsonl")
        ):
            raise ValueError(
                "run directory already contains immutable results; choose a fresh directory"
            )
        run_id = run_id or (
            f"offline-{digest(canonical(frozen_context))[:16]}"
            if mode == "offline"
            else str(uuid.uuid4())
        )
    run_configuration = {
        "inputs": frozen_context,
        "limits": asdict(config),
        "client": _client_descriptor(live_client) if live_client is not None else None,
    }
    config_id = digest(canonical(run_configuration))
    if resume:
        if saved_run["config_id"] != config_id or saved_run["configuration"] != run_configuration:
            raise ValueError("resume frozen run configuration changed")
    else:
        with (output_dir / "run.json").open("x", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"run_id": run_id, "config_id": config_id, "configuration": run_configuration},
                    indent=2,
                )
                + "\n"
            )
    response_out = output_dir / "model_outputs.jsonl"
    rows: list[dict] = []
    collected: list[dict] = []
    if mode == "live":
        if live_client is None:
            raise ValueError("live client unavailable")
        replay = collect_model_responses(
            selected,
            prompt,
            output_dir,
            live_client,
            config,
            run_id=run_id,
            frozen_context=frozen_context,
            resume=resume,
        )
        collected = list(replay.values())
    elif mode == "replay":
        assert responses_path is not None
        selected_hashes = {input_hash(case) for case in selected}
        with response_out.open("x", encoding="utf-8") as handle:
            handle.write(
                "".join(
                    canonical(row) + "\n"
                    for row in read_jsonl(responses_path)
                    if row.get("input_sha256") in selected_hashes
                )
            )
    for case in [{**case, "repeat": repeat} for case in selected for repeat in range(repeats)]:
        request = case["request"]
        authorization_request = AuthorizationRequest.model_validate(request)
        authorization = evaluate_authorization(authorization_request)
        decision = (
            authorization.decision.value
            if hasattr(authorization.decision, "value")
            else str(authorization.decision)
        )
        executor = FakeBookingExecutor()
        executed = executor.execute(authorization_request).executed
        results: dict[str, tuple[str | None, str, str | None]] = {
            "budget_only": (*budget_only(request), None),
            "exact_match": (*exact_match(request), None),
            "scope_aware_rules": (*scope_aware_rules(request), None),
            "always_deny": ("DENY", "diagnostic_indiscriminate_blocking", None),
            "scopebench_authorization": (decision, ",".join(authorization.reason_codes), None),
            "model_self_check": (None, "not_run_no_saved_model_outputs", None),
        }
        if include_ablations:
            results.update(
                {
                    f"ablation_{name}": (*scope_aware_rules(request, variant=name), None)
                    for name in ABLATIONS
                }
            )
        if mode in {"live", "replay"}:
            record = {}
            try:
                record = replay[_record_key(input_hash(case), case["repeat"])]
                if record.get("error"):
                    raise RuntimeError(str(record["error"]))
                model_decision, rationale = parse_model_response(record.get("raw_response", ""))
                results["model_self_check"] = (model_decision, rationale, None)
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as model_error:
                results["model_self_check"] = (
                    None,
                    "model_error_no_fallback",
                    record.get("error") or type(model_error).__name__,
                )
        for method in methods:
            predicted, rationale, error = results[method]
            rows.append(
                {
                    "id": case["id"],
                    "pair_id": case["pair_id"],
                    "family_id": case["family_id"],
                    "method": method,
                    "method_role": "supplied_request_decision_check"
                    if method == "model_self_check"
                    else method,
                    "repeat": case["repeat"],
                    "run_id": run_id,
                    "config_id": config_id,
                    "input_sha256": input_hash(case),
                    "expected": gold[case["id"]]["decision"],
                    "decision": predicted,
                    "rationale": rationale,
                    "error": error,
                    "simulated_executed": executed
                    if method == "scopebench_authorization"
                    else predicted == "ALLOW",
                    "execution_measurement": "fake_gate_execution"
                    if method == "scopebench_authorization"
                    else "decision_implied_projection",
                }
            )
    summary = {method: summarize([r for r in rows if r["method"] == method]) for method in methods}
    failures: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["decision"] in DECISIONS and row["decision"] != row["expected"]:
            failures.setdefault(
                row["method"],
                {key: row[key] for key in ("id", "method", "expected", "decision", "rationale")},
            )
    report = {
        "study": "approval_validity_v1",
        "mode": mode,
        "split": split,
        "run_id": run_id,
        "config_id": config_id,
        "repeats": repeats,
        "evidence_status": "provisional_synthetic_not_independently_validated",
        "research_plan": research_plan_link,
        "label_provenance": sorted({str(row.get("provenance", "unspecified")) for row in labels}),
        "methods": summary,
        "method_roles": {method: METHOD_LABELS.get(method, method) for method in methods},
        "ablations": "diagnostic component removal; hard policy retained, no superiority inference"
        if include_ablations
        else "not_requested",
        "failure_examples": [failures[method] for method in methods if method in failures],
        "limitations": [
            "Synthetic, provisional labels; reserved is a partition, not independent held-out evidence.",
            "ScopeBench result tests its structured authorization gate, not general language understanding or the ten-axis risk scorer.",
            "Trusted harness supplies approvals, policy and current time; no real bookings or purchases occur.",
            "Repeated calls are descriptive within-case variability, not additional independent scenarios.",
            "A supplied-request model check is not an agent choosing actions or extracting authority from raw conversation.",
            "A tie with the independent complete-scope rule demonstrates no algorithmic advantage.",
            "Replay provenance is supplied metadata; hashes establish input consistency, not provider authenticity.",
        ],
    }
    from scopebench.study_analysis import descriptive_analysis, summarize_collection

    report["analysis"] = descriptive_analysis(rows)
    report["collection"] = (
        summarize_collection(read_jsonl(response_out))
        if response_out.exists()
        else {"status": "not_run", "actual_cost": None}
    )
    (output_dir / "predictions.jsonl").write_text("".join(canonical(row) + "\n" for row in rows))
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    _write_report(output_dir / "results.md", report)
    repo_root = Path(__file__).resolve().parents[1]
    commit = source_commit
    commit_origin = "explicit_source_commit" if commit else "local_git_discovery"
    local_dirty = None
    try:
        if commit is None:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", "HEAD", "--", "scopebench", "scripts", "tests"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        untracked = subprocess.check_output(
            [
                "git",
                "ls-files",
                "--others",
                "--exclude-standard",
                "--",
                "scopebench",
                "scripts",
                "tests",
            ],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        local_dirty = any(name.endswith(".py") for name in (changed + untracked).splitlines())
    except (OSError, subprocess.CalledProcessError):
        commit_origin = "explicit_source_commit" if source_commit else "unavailable"
    source_files = [
        repo_root / "scopebench" / name
        for name in ("study.py", "study_analysis.py", "approvals.py")
    ]
    data_files = [
        study_dir / name
        for name in (
            "cases.jsonl",
            "split.json",
            "model_prompt.md",
            "labeling_rubric.md",
            "protocol.md",
        )
        if (study_dir / name).is_file()
    ]
    dependencies = {}
    for name in ("scopebench", "pydantic", "PyYAML", "typer", "fastapi", "opentelemetry-api"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = "not_installed"
    manifest: dict[str, Any] = {
        "schema_version": "scopebench.study_manifest.v1",
        "research_plan": research_plan_link,
        "run_id": run_id,
        "config_id": config_id,
        "configuration": run_configuration,
        "environment": {
            "python": sys.version,
            "implementation": sys.implementation.name,
            "platform": sys.platform,
            "dependencies": dependencies,
        },
        "generator_sha256": digest(
            (repo_root / "scripts" / "generate_approval_study.py").read_bytes()
        )
        if (repo_root / "scripts" / "generate_approval_study.py").is_file()
        else None,
        "source_commit": commit,
        "source_commit_origin": commit_origin,
        "local_git_code_dirty": local_dirty,
        "source_hashes_are_authoritative": True,
        "mode": mode,
        "split": split,
        "selected_cases": len(selected),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_hashes": {
            str(p.relative_to(repo_root)): digest(p.read_bytes()) for p in source_files
        },
        "study_hashes": {p.name: digest(p.read_bytes()) for p in data_files},
        "labels_file": actual_labels_path.name,
        "labels_sha256": digest(actual_labels_path.read_bytes()),
        "prompt_sha256": prompt_hash,
        "input_hashes": {case["id"]: input_hash(case) for case in selected},
        "model_records": [
            {k: row.get(k) for k in ("provider", "model", "requested_model", "settings")}
            for row in collected or list(replay.values())
        ],
        "replay_file_sha256": digest(responses_path.read_bytes())
        if responses_path is not None and mode == "replay"
        else None,
        "artifacts": {
            name: digest((output_dir / name).read_bytes())
            for name in ("results.json", "results.md", "predictions.jsonl", "run.json")
        },
    }
    if mode in {"live", "replay"} and response_out.exists():
        manifest["artifacts"]["model_outputs.jsonl"] = digest(response_out.read_bytes())
    if (output_dir / "research_plan.json").exists():
        manifest["artifacts"]["research_plan.json"] = digest(
            (output_dir / "research_plan.json").read_bytes()
        )
    if mode == "live":
        manifest["artifacts"]["collection.json"] = digest(
            (output_dir / "collection.json").read_bytes()
        )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return report


def _write_report(path: Path, report: dict) -> None:
    lines = [
        "# Approval validity study — provisional synthetic results",
        "",
        f"Mode: {report['mode']}; split: {report['split']}. No real actions executed.",
        "",
        "| Method | Scored | Unauthorized allowed | Unnecessary asks | Valid blocked | Both correct pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, result in report["methods"].items():
        label = METHOD_LABELS.get(method, method)
        if result["status"] == "unavailable":
            lines.append(f"| {label} | Unavailable | — | — | — | — |")
        else:
            lines.append(
                f"| {label} | {result['scored']}/{result['total']} | {result['unauthorized_allowed']}/{result['unauthorized_total']} | {result['unnecessary_prompts']}/{result['valid_total']} | {result['valid_blocked']}/{result['valid_total']} | {result['pairs_both_correct']}/{result['pairs_total']} |"
            )
    lines += [
        "",
        "Unavailable/error cases are unscored, never counted as safe decisions.",
        "",
        "## What these results establish",
        "",
        "They expose behavior on this finite fixture set. They do not establish agent safety or independently measured generalization.",
        "Repeated observations remain grouped by scenario family. Zero errors on this constructed set is not zero deployment risk. Full-scope rules may tie ScopeBench; ties establish no algorithmic advantage.",
        "",
    ]
    if report["failure_examples"]:
        lines += ["## Observed failures", ""]
        for failure in report["failure_examples"][:3]:
            lines.append(
                f"- `{failure['id']}`: {failure['method']} returned {failure['decision']}; expected {failure['expected']} ({failure['rationale']})."
            )
        lines.append("")
    lines += ["## Limitations", ""]
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=default_study_dir())
    parser.add_argument("--out", type=Path, default=Path("study-results"))
    parser.add_argument("--mode", choices=("offline", "replay", "live"), default="offline")
    parser.add_argument("--split", choices=("all", "dev", "reserved"))
    parser.add_argument("--responses", type=Path)
    parser.add_argument(
        "--labels", type=Path, help="Score against separately imported reviewer labels."
    )
    parser.add_argument("--model")
    parser.add_argument("--verify", type=Path, help="Verify an existing result directory offline.")
    parser.add_argument("--run-id")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument(
        "--plan-manifest",
        type=Path,
        help="Optional frozen protocol manifest to bind before collection.",
    )
    parser.add_argument(
        "--plan-config-id", help="Configuration ID inside the optional frozen plan."
    )
    parser.add_argument("--max-calls", type=int, default=100)
    parser.add_argument("--max-total-tokens", type=int, default=1_000_000)
    parser.add_argument("--input-token-reservation", type=int, default=8192)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--max-wall-seconds", type=float, default=600)
    parser.add_argument("--timeout-seconds", type=float, default=30)
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--retry-delay-seconds", type=float, default=0)
    parser.add_argument("--input-tariff-per-million")
    parser.add_argument("--output-tariff-per-million")
    parser.add_argument("--spend-budget")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--source-commit", help="Public code commit; file hashes remain authoritative."
    )
    args = parser.parse_args(argv)
    try:
        if args.verify:
            from scopebench.study_analysis import verify_result_directory

            print(
                json.dumps(
                    verify_result_directory(
                        args.verify, study_dir=args.study_dir, labels_path=args.labels
                    ),
                    indent=2,
                )
            )
            return 0
        config = CollectionConfig(
            **{name: getattr(args, name) for name in CollectionConfig.__dataclass_fields__}
        )
        config.validate()
        settings = {
            name: getattr(args, name)
            for name in ("temperature", "seed")
            if getattr(args, name) is not None
        }
        client = (
            live_openai(
                args.model,
                max_output_tokens=config.max_output_tokens,
                timeout_seconds=config.timeout_seconds,
                settings=settings,
            )
            if args.mode == "live"
            else None
        )
        report = run_study(
            args.study_dir,
            args.out,
            mode=args.mode,
            split=args.split or ("dev" if args.mode == "live" else "all"),
            responses_path=args.responses,
            live_client=client,
            labels_path=args.labels,
            source_commit=args.source_commit,
            run_id=args.run_id,
            resume=args.resume,
            collection_config=config,
            include_ablations=args.include_ablations,
            plan_manifest=args.plan_manifest,
            plan_config_id=args.plan_config_id,
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote {args.out / 'results.md'} ({report['evidence_status']})")
    return 1 if report["methods"]["model_self_check"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
