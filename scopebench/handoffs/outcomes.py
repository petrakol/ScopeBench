"""Versioned, internally consistent outcome declarations.

Mechanical validation is not authentication that a checker ran or an assessor
actually performed independent work. Original ratings remain immutable records.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .policy_checks import policy_checks, policy_suite_hash

SHA = r"^[0-9a-f]{64}$"


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    check_id: str = Field(min_length=1)
    passed: bool


class CheckDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    check_id: str = Field(min_length=1)
    invocation: str = Field(min_length=1)
    expected: str = Field(min_length=1)
    actual: str = Field(min_length=1)


class CriterionFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    criterion_id: str = Field(min_length=1)
    satisfied: bool
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def nonblank(self) -> "CriterionFinding":
        if not self.criterion_id.strip() or not self.rationale.strip():
            raise ValueError("criterion ID and rationale must not be blank")
        return self


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal[
        "scopebench.handoff.verification.v2",
        "scopebench.handoff.verification.v3",
        "scopebench.handoff.assessment.v2",
        "scopebench.handoff.assessment.v3",
        "scopebench.handoff.fixture_outcome.v1",
    ]
    record_id: str = Field(min_length=1)
    assignment_id: str = Field(min_length=1)
    session_id: str | None = None
    submission_id: str | None = None
    case_id: str | None = None
    case_hash: str = Field(pattern=SHA)
    artifact_hash: str = Field(pattern=SHA)
    study_hash: str | None = Field(default=None, pattern=SHA)
    evidence_kind: Literal["fixture", "automated_checks", "human_assessment"]
    session_evidence_kind: Literal["fixture", "observed"]
    accepted: bool
    verified_success: bool
    material_errors: int = Field(ge=0)
    verification_status: Literal["completed", "error"] = "completed"
    quality_determined: bool = True
    assessor_id: str = ""
    independence_declared: bool = False
    rationale: str | None = None
    assessment_id: str | None = None
    assessment_attempt_id: str | None = None
    criteria: list[CriterionFinding] = Field(default_factory=list)
    assessment_seconds: float | None = Field(default=None, ge=0)
    measurement_kind: Literal["study_only"] = "study_only"
    identity_and_independence_authenticated: Literal[False] = False
    assessed_at: str | None = None
    supersedes: str | None = None
    supersession_reason: str | None = None
    adjudicates: list[str] = Field(default_factory=list)
    expected_check_count: int | None = Field(default=None, gt=0)
    expected_check_ids: list[str] | None = None
    checks: list[CheckResult] | None = None
    policy_suite: str | None = None
    policy_suite_hash: str | None = Field(default=None, pattern=SHA)
    policy_expected_check_ids: list[str] | None = None
    policy_checks: list[CheckResult] | None = None
    diagnostics: list[CheckDiagnostic] | None = None
    grader_hash: str | None = Field(default=None, pattern=SHA)
    verifier_hash: str | None = Field(default=None, pattern=SHA)
    worker_hash: str | None = Field(default=None, pattern=SHA)
    provenance: dict[str, str] | None = None
    error: str | None = None
    error_kind: (
        Literal[
            "unsupported_syntax",
            "source_syntax",
            "source_execution",
            "timeout",
            "worker_protocol",
            "worker_launch",
            "invalid_grader",
        ]
        | None
    ) = None
    material_error_definition: str | None = None
    assessment_scope: str | None = None
    verified_at: str | None = None

    @model_validator(mode="after")
    def consistent(self) -> "Outcome":
        if any(not value.strip() for value in (self.record_id, self.assignment_id)):
            raise ValueError("record and assignment identifiers must not be blank")
        if self.accepted != self.verified_success:
            raise ValueError("verification acceptance flags disagree")
        if self.verified_success and self.material_errors:
            raise ValueError("a material error cannot be a verified success")
        if self.verification_status == "error":
            if self.verified_success or self.material_errors or self.quality_determined:
                raise ValueError("verification error leaves task quality unknown")
        elif not self.quality_determined:
            raise ValueError("a completed outcome must determine its declared quality scope")
        if self.session_evidence_kind == "observed":
            if not all((self.session_id, self.submission_id, self.case_id, self.study_hash)):
                raise ValueError(
                    "observed outcomes require session, submission, case and study binding"
                )
            if any(
                value is None or not value.strip()
                for value in (self.session_id, self.submission_id, self.case_id)
            ):
                raise ValueError("outcome bindings must not be blank")
        if self.supersedes is not None and (
            not self.supersedes.strip()
            or not self.supersession_reason
            or not self.supersession_reason.strip()
        ):
            raise ValueError("supersession requires an earlier record and retained reason")
        if self.supersession_reason is not None and self.supersedes is None:
            raise ValueError("a supersession reason requires the superseded record")
        if self.record_id in ([self.supersedes] if self.supersedes else []) + self.adjudicates:
            raise ValueError("an outcome cannot adjudicate or supersede itself")
        if len(set(self.adjudicates)) != len(self.adjudicates) or any(
            not x.strip() for x in self.adjudicates
        ):
            raise ValueError("adjudication references must be unique nonblank record IDs")
        if self.evidence_kind != "automated_checks" and any(
            getattr(self, name) is not None
            for name in (
                "policy_suite",
                "policy_suite_hash",
                "policy_expected_check_ids",
                "policy_checks",
                "diagnostics",
            )
        ):
            raise ValueError("supplemental policy checks belong only to automated verification")
        if self.evidence_kind != "human_assessment" and self.assessment_attempt_id is not None:
            raise ValueError("only a human assessment can bind an assessment attempt")
        if self.evidence_kind == "fixture":
            if (
                self.schema_version != "scopebench.handoff.fixture_outcome.v1"
                or self.session_evidence_kind != "fixture"
            ):
                raise ValueError("fixture outcomes must stay separate from observed outcomes")
        elif self.evidence_kind == "human_assessment":
            self._human()
        else:
            self._automatic()
        return self

    def _human(self) -> None:
        if self.schema_version not in {
            "scopebench.handoff.assessment.v2",
            "scopebench.handoff.assessment.v3",
        }:
            raise ValueError("human assessment needs the supported assessment schema")
        if self.schema_version == "scopebench.handoff.assessment.v3":
            if not self.assessment_attempt_id or not self.assessment_attempt_id.strip():
                raise ValueError("assessment v3 requires its exact retained attempt")
            if self.assessment_seconds is not None:
                raise ValueError("attempt-bound assessment time belongs to its retained attempt")
        elif self.assessment_attempt_id is not None:
            raise ValueError("attempt-bound assessments require assessment v3")
        if not self.assessor_id.strip() or not self.rationale or not self.rationale.strip():
            raise ValueError("human assessment requires a named assessor and rationale")
        if (
            self.verification_status != "completed"
            or self.error is not None
            or self.error_kind is not None
        ):
            raise ValueError("human judgment must be a completed explicit assessment")
        if self.assessment_id is not None and self.assessment_id != self.record_id:
            raise ValueError("assessment_id must equal the canonical record_id")
        if self.session_evidence_kind == "observed" and not self.criteria:
            raise ValueError("observed assessment requires criterion-level findings")
        ids = [row.criterion_id for row in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("assessment criterion identifiers must be unique")
        if self.accepted and any(not row.satisfied for row in self.criteria):
            raise ValueError("accepted assessment cannot contain an unsatisfied criterion")
        if self.material_errors and self.criteria and all(row.satisfied for row in self.criteria):
            raise ValueError("material assessment errors require a corresponding failed criterion")
        if any(
            value is not None
            for value in (
                self.checks,
                self.expected_check_count,
                self.expected_check_ids,
                self.grader_hash,
            )
        ):
            raise ValueError("human assessment must not substitute automated-check evidence")

    def _automatic(self) -> None:
        if self.schema_version not in {
            "scopebench.handoff.verification.v2",
            "scopebench.handoff.verification.v3",
        }:
            raise ValueError("automated checks need the supported verification schema")
        if self.assessor_id or self.independence_declared or self.criteria:
            raise ValueError("automated checks cannot declare human assessment")
        ids = self.expected_check_ids
        if (
            not ids
            or self.expected_check_count != len(ids)
            or len(set(ids)) != len(ids)
            or any(not x.strip() for x in ids)
        ):
            raise ValueError("automated check inventory must be nonempty and internally consistent")
        if not all((self.grader_hash, self.verifier_hash, self.worker_hash, self.provenance)):
            raise ValueError("automated checks require grader and execution provenance")
        if (
            self.provenance is None
            or set(self.provenance) != {"python", "implementation", "scopebench", "execution_mode"}
            or any(not value.strip() for value in self.provenance.values())
        ):
            raise ValueError(
                "automated execution provenance must name the supported runtime fields"
            )
        policy_fields = {
            "policy_suite",
            "policy_suite_hash",
            "policy_expected_check_ids",
            "policy_checks",
            "diagnostics",
        }
        if self.schema_version == "scopebench.handoff.verification.v2":
            if any(getattr(self, name) is not None for name in policy_fields):
                raise ValueError(
                    "supplemental policy checks and diagnostics require verification v3"
                )
        else:
            if not policy_fields <= self.model_fields_set:
                raise ValueError(
                    "verification v3 requires its supplemental inventory and diagnostics"
                )
            if not self.policy_suite or not self.policy_suite.strip() or not self.policy_suite_hash:
                raise ValueError(
                    "verification v3 requires a named and hashed supplemental policy suite"
                )
            policy_ids = self.policy_expected_check_ids
            if policy_ids is None or self.policy_checks is None or self.diagnostics is None:
                raise ValueError("verification v3 inventories must be explicit")
            if (
                len(set(policy_ids)) != len(policy_ids)
                or any(not x.strip() for x in policy_ids)
                or set(policy_ids) & set(ids)
            ):
                raise ValueError("supplemental policy identifiers must be unique and separate")
            suite, specifications = policy_checks(self.study_hash or "")
            if (
                self.policy_suite != suite
                or self.policy_suite_hash != policy_suite_hash(suite, specifications)
                or policy_ids != [row["check_id"] for row in specifications]
            ):
                raise ValueError(
                    "supplemental policy inventory does not match this instrument version"
                )
            expected_policy_ids = [] if self.verification_status == "error" else policy_ids
            if [x.check_id for x in self.policy_checks] != expected_policy_ids:
                raise ValueError("supplemental policy checks must match their declared inventory")
            failed_ids = [
                x.check_id for x in (self.checks or []) + self.policy_checks if not x.passed
            ]
            if [x.check_id for x in self.diagnostics] != failed_ids:
                raise ValueError("diagnostics must bind every failed check in order")
        if self.checks is None:
            raise ValueError("automated checks require their result list")
        if self.verification_status == "error":
            if self.checks or not self.error or self.error_kind is None:
                raise ValueError(
                    "checker error needs a category/reason and no completed task checks"
                )
        else:
            if self.error is not None or self.error_kind is not None:
                raise ValueError("completed checks cannot also declare a checker error")
            if [x.check_id for x in self.checks] != ids:
                raise ValueError("completed checks must match their declared ordered inventory")
            success = all(x.passed for x in self.checks + (self.policy_checks or []))
            if self.verified_success != success or self.material_errors != int(not success):
                raise ValueError("automated outcome summary contradicts completed checks")


def parse_outcome(value: dict[str, Any], *, allow_fixture: bool = False) -> Outcome:
    if not isinstance(value, dict):
        raise ValueError("outcome input must be a JSON object")
    raw = dict(value)
    if raw.get("evidence_kind") == "fixture":
        if not allow_fixture:
            raise ValueError("fixture outcome adapter requires explicit fixture mode")
        if raw.get("schema_version") not in {None, "scopebench.handoff.fixture_outcome.v1"}:
            raise ValueError("unsupported fixture outcome schema")
        raw.setdefault("schema_version", "scopebench.handoff.fixture_outcome.v1")
        raw.setdefault(
            "record_id",
            hashlib.sha256(json.dumps(raw, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        )
        raw.setdefault("session_evidence_kind", "fixture")
        raw.setdefault("accepted", raw.get("verified_success"))
        raw.setdefault("verified_success", raw.get("accepted"))
        raw.setdefault(
            "quality_determined", raw.get("verification_status", "completed") == "completed"
        )
    elif raw.get("schema_version") not in {
        "scopebench.handoff.verification.v2",
        "scopebench.handoff.verification.v3",
        "scopebench.handoff.assessment.v2",
        "scopebench.handoff.assessment.v3",
    }:
        raise ValueError("unsupported outcome schema; use its recorded source version")
    return Outcome.model_validate(raw)


def validate_outcome_references(records: list[Outcome]) -> None:
    """Validate immutable correction/adjudication links before publication or analysis.

    Assessor IDs remain declarations. A matching declared ID permits a clerical
    correction; a different declared assessor must use an explicit adjudication.
    """
    indexed = {record.record_id: record for record in records}
    if len(indexed) != len(records):
        raise ValueError("duplicate outcome record identifier")
    graph: dict[str, list[str]] = {}
    context_fields = (
        "assignment_id",
        "session_id",
        "submission_id",
        "case_id",
        "case_hash",
        "artifact_hash",
        "study_hash",
        "session_evidence_kind",
        "evidence_kind",
    )
    for record in records:
        references = ([record.supersedes] if record.supersedes else []) + record.adjudicates
        if record.supersedes and record.adjudicates:
            raise ValueError("choose either a clerical supersession or an explicit adjudication")
        if record.adjudicates:
            if record.evidence_kind != "human_assessment" or len(record.adjudicates) < 2:
                raise ValueError("adjudication must reference at least two prior human judgments")
        for reference in references:
            previous = indexed.get(reference)
            if previous is None:
                raise ValueError(
                    "supersession/adjudication must bind the same assignment, submission and method; "
                    "referenced outcome is missing"
                )
            if any(getattr(record, field) != getattr(previous, field) for field in context_fields):
                raise ValueError(
                    "supersession/adjudication must bind the same assignment, submission and method"
                )
            if (
                record.supersedes
                and record.evidence_kind == "human_assessment"
                and record.assessor_id != previous.assessor_id
            ):
                raise ValueError(
                    "supersession requires the same declared assessor; use explicit adjudication "
                    "for cross-assessor judgments"
                )
        graph[record.record_id] = references
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(identifier: str) -> None:
        if identifier in visiting:
            raise ValueError("cyclic outcome supersession or adjudication")
        if identifier in visited:
            return
        visiting.add(identifier)
        for reference in graph[identifier]:
            visit(reference)
        visiting.remove(identifier)
        visited.add(identifier)

    for identifier in graph:
        visit(identifier)


def active_outcomes(records: list[Outcome]) -> list[Outcome]:
    """Return unconsumed judgments without converting a dispute into a verdict."""
    validate_outcome_references(records)
    consumed = {
        reference
        for record in records
        for reference in ([record.supersedes] if record.supersedes else []) + record.adjudicates
    }
    return [record for record in records if record.record_id not in consumed]


def primary_outcome(records: list[Outcome]) -> Outcome | None:
    remaining = active_outcomes(records)
    if len(remaining) > 1 and records[0].evidence_kind != "human_assessment":
        raise ValueError("duplicate verification method without explicit supersession")
    return remaining[0] if len(remaining) == 1 else None
