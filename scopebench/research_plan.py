"""Validate and freeze research plans without certifying independent registration.

A hash-bound plan is a consistency artifact. It does not authenticate a person,
authorize spending, establish an untouched test set, or prove that collection
started after the plan was written.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

STUDY_FILES = (
    "cases.jsonl",
    "labels.jsonl",
    "split.json",
    "labeling_rubric.md",
    "model_prompt.md",
    "protocol.md",
)


def _canonical(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _digest(value: bytes | str) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


class _PlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class PlanConfiguration(_PlanModel):
    configuration_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str | None = None
    harness: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    method: str = Field(min_length=1)
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("settings")
    @classmethod
    def _no_secrets(cls, value: dict[str, Any]) -> dict[str, Any]:
        forbidden = {"api_key", "apikey", "authorization", "password", "secret", "access_token"}

        def walk(item: Any) -> None:
            if isinstance(item, dict):
                for key, child in item.items():
                    if str(key).lower() in forbidden:
                        raise ValueError("research settings must not contain credentials")
                    walk(child)
            elif isinstance(item, list):
                for child in item:
                    walk(child)

        walk(value)
        _canonical(value)
        return value


class PlanLimits(_PlanModel):
    max_api_calls: int = Field(ge=0, strict=True)
    max_output_tokens: int = Field(ge=0, strict=True)
    max_total_tokens: int = Field(ge=0, strict=True)
    max_wall_seconds: float = Field(gt=0)
    max_spend: Decimal = Field(ge=0)
    spend_currency: str = Field(pattern=r"^[A-Z]{3}$")

    @field_validator("max_spend", mode="before")
    @classmethod
    def _exact_budget(cls, value: Any) -> Any:
        if isinstance(value, (float, bool)):
            raise ValueError("spending limits use exact decimal strings or integers")
        return value


class ResearchPlan(_PlanModel):
    schema_version: Literal["scopebench.research_plan.v1"] = "scopebench.research_plan.v1"
    collection_mode: Literal["scripted", "offline", "replay", "live"]
    research_question: str = Field(min_length=1)
    hypotheses: list[str] = Field(min_length=1)
    primary_outcome: str = Field(min_length=1)
    primary_comparison: str = Field(min_length=1)
    sampling_population: str = Field(min_length=1)
    statistical_unit: Literal["scenario_family"]
    evidence_status: Literal["development", "confirmatory_candidate"]
    selected_families: list[str] = Field(min_length=1)
    configurations: list[PlanConfiguration] = Field(min_length=1)
    repetitions: int = Field(gt=0, strict=True)
    minimum_valid_response_coverage: float = Field(ge=0, le=1)
    meaningful_difference_or_precision_target: str = Field(min_length=1)
    stopping_rule: str = Field(min_length=1)
    exclusion_policy: str = Field(min_length=1)
    analysis_method: str = Field(min_length=1)
    limits: PlanLimits
    source_commit: str = Field(pattern=r"^[0-9a-fA-F]{40}$")
    frozen_at: datetime

    @field_validator("frozen_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("frozen_at must include a timezone")
        return value.astimezone(timezone.utc)

    @field_validator("hypotheses", "selected_families")
    @classmethod
    def _nonempty_unique(cls, values: list[str]) -> list[str]:
        values = [value.strip() for value in values]
        if any(not value for value in values) or len(values) != len(set(values)):
            raise ValueError("plan lists must contain unique nonempty values")
        return values

    @model_validator(mode="after")
    def _configuration_constraints(self) -> "ResearchPlan":
        ids = [config.configuration_id for config in self.configurations]
        if len(ids) != len(set(ids)):
            raise ValueError("configuration IDs must be unique")
        if self.collection_mode == "live":
            if any(not config.model for config in self.configurations):
                raise ValueError(
                    "live collection requires an explicit model for every configuration"
                )
            if not all(
                (
                    self.limits.max_api_calls,
                    self.limits.max_output_tokens,
                    self.limits.max_total_tokens,
                )
            ):
                raise ValueError("live collection requires positive call and token caps")
        if self.collection_mode in {"scripted", "offline"}:
            if self.limits.max_api_calls != 0 or self.limits.max_spend != 0:
                raise ValueError("scripted/offline diagnostics must have zero API calls and spend")
        return self


def _bound_study_files(study_dir: Path) -> dict[str, str]:
    root = study_dir.resolve()
    hashes = {}
    for name in STUDY_FILES:
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"missing or unsafe study file: {name}")
        hashes[name] = _digest(path.read_bytes())
    return hashes


def _source_hashes(source_root: Path) -> dict[str, str]:
    paths = [*source_root.glob("scopebench/**/*.py"), *source_root.glob("scripts/*.py")]
    paths += [source_root / name for name in ("pyproject.toml", "uv.lock")]
    return {
        str(path.relative_to(source_root)): _digest(path.read_bytes())
        for path in sorted(paths)
        if path.is_file()
    }


def _validate_families(plan: ResearchPlan, study_dir: Path) -> None:
    cases = [
        json.loads(line)
        for line in (study_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    families = {case["family_id"] for case in cases}
    if not set(plan.selected_families) <= families:
        raise ValueError("plan selected_families are not present in the frozen study")


def freeze_plan(
    plan_path: Path,
    study_dir: Path,
    out: Path,
    *,
    source_commit: str | None = None,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Write a fresh immutable plan manifest after validating all bindings.

    The tool records the real freeze time. A supplied ``frozen_at`` is validated
    and preserved as the declared plan time; it is not proof of registration.
    """
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("research plan must be a JSON object")
    if source_commit is not None:
        raw["source_commit"] = source_commit
    raw.setdefault("frozen_at", datetime.now(timezone.utc).isoformat())
    plan = ResearchPlan.model_validate(raw)
    if plan.frozen_at > datetime.now(timezone.utc):
        raise ValueError("declared plan time must not be in the future")
    study_hashes = _bound_study_files(study_dir)
    _validate_families(plan, study_dir)
    plan_json = plan.model_dump(mode="json")
    root = (source_root or Path(__file__).resolve().parents[1]).resolve()
    manifest = {
        "schema_version": "scopebench.frozen_research_plan.v1",
        "status": "frozen_protocol_candidate_not_independently_registered",
        "freeze_recorded_at": datetime.now(timezone.utc).isoformat(),
        "plan": plan_json,
        "plan_sha256": _digest(_canonical(plan_json)),
        "study_hashes": study_hashes,
        "source_hashes": _source_hashes(root),
        "claims": {
            "identity_or_independence_verified": False,
            "collection_order_independently_verified": False,
            "spending_authorized_by_this_manifest": False,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify_plan_manifest(
    manifest_path: Path,
    study_dir: Path,
    *,
    expected_config_id: str | None = None,
    expected_mode: str | None = None,
    expected_run: dict[str, Any] | None = None,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Verify input/rubric/source consistency; never certify human independence."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "scopebench.frozen_research_plan.v1":
        raise ValueError("unsupported frozen-plan schema")
    expected_claims = {
        "identity_or_independence_verified": False,
        "collection_order_independently_verified": False,
        "spending_authorized_by_this_manifest": False,
    }
    if manifest.get("status") != "frozen_protocol_candidate_not_independently_registered" or (
        manifest.get("claims") != expected_claims
    ):
        raise ValueError("frozen manifest contains unsupported evidence or authority claims")
    plan = ResearchPlan.model_validate(manifest["plan"])
    if manifest.get("plan_sha256") != _digest(_canonical(plan.model_dump(mode="json"))):
        raise ValueError("frozen plan content hash mismatch")
    recorded_at = datetime.fromisoformat(manifest["freeze_recorded_at"].replace("Z", "+00:00"))
    if recorded_at.tzinfo is None or recorded_at.utcoffset() is None:
        raise ValueError("freeze record must include a timezone")
    if recorded_at > datetime.now(timezone.utc):
        raise ValueError("freeze record must not be in the future")
    if recorded_at < plan.frozen_at:
        raise ValueError("freeze record precedes the declared plan time")
    if manifest.get("study_hashes") != _bound_study_files(study_dir):
        raise ValueError("frozen study/rubric/prompt hashes changed")
    _validate_families(plan, study_dir)
    root = (source_root or Path(__file__).resolve().parents[1]).resolve()
    if manifest.get("source_hashes") != _source_hashes(root):
        raise ValueError("source/environment changed after plan freeze")
    if expected_config_id is not None and expected_config_id not in {
        config.configuration_id for config in plan.configurations
    }:
        raise ValueError("requested configuration is not in the frozen plan")
    if expected_mode is not None and expected_mode != plan.collection_mode:
        raise ValueError("collection mode does not match the frozen plan")
    matched_id = _verify_run_binding(plan, expected_config_id, expected_run)
    return {
        "status": "verified_frozen_plan_candidate",
        "manifest_sha256": _digest(manifest_path.read_bytes()),
        "plan_sha256": manifest["plan_sha256"],
        "plan": plan.model_dump(mode="json"),
        "independent_registration_verified": False,
        "matched_configuration_id": matched_id,
        "run_binding_verified": bool(expected_run),
        "run_binding_fields": sorted(expected_run or {}),
        "run_binding_scope": "supplied_fields_only",
    }


def _verify_run_binding(
    plan: ResearchPlan, configuration_id: str | None, expected_run: dict[str, Any] | None
) -> str | None:
    if expected_run is None:
        return configuration_id
    if not isinstance(expected_run, dict):
        raise ValueError("actual-run binding must be a JSON object")
    config_fields = {"provider", "model", "harness", "condition", "method", "settings"}
    plan_fields = {"collection_mode", "repetitions", "selected_families", "limits"}
    if set(expected_run) - config_fields - plan_fields:
        raise ValueError("unsupported actual-run binding field")
    for name in set(expected_run) & (plan_fields - {"limits", "selected_families"}):
        if _canonical(expected_run[name]) != _canonical(getattr(plan, name)):
            raise ValueError(f"actual run {name} differs from the frozen plan")
    if "selected_families" in expected_run:
        selected = expected_run["selected_families"]
        if not isinstance(selected, list) or not all(isinstance(item, str) for item in selected):
            raise ValueError("actual selected_families must be a list of family IDs")
        if len(selected) != len(set(selected)) or set(selected) != set(plan.selected_families):
            raise ValueError("actual selected_families differ from the frozen plan")
    if "limits" in expected_run:
        limits = expected_run["limits"]
        if not isinstance(limits, dict) or set(limits) - set(PlanLimits.model_fields):
            raise ValueError("unsupported actual-run limit")
        actual = PlanLimits.model_validate({**plan.limits.model_dump(), **limits})
        for name in limits:
            if getattr(actual, name) != getattr(plan.limits, name):
                raise ValueError(f"actual run limit {name} differs from the frozen plan")
    candidates = [
        config
        for config in plan.configurations
        if configuration_id is None or config.configuration_id == configuration_id
    ]
    for config in candidates:
        if all(
            _canonical(expected_run[name]) == _canonical(getattr(config, name))
            for name in set(expected_run) & config_fields
        ):
            return config.configuration_id
    raise ValueError("actual run configuration differs from the frozen plan")
