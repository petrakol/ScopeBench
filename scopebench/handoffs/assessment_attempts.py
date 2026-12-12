"""Versioned receipts for study-only audit work, including unfinished work.

Each receipt is one timed segment of an exact assessment attempt. Resuming adds
another segment; it never charges the gap between processes. Completed receipts
and judgments publish together. Drafts are local recovery state, not verdicts.
"""

from __future__ import annotations

from typing import Any, Literal
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

SHA = r"^[0-9a-f]{64}$"


class AttemptFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    criterion_id: str = Field(min_length=1)
    satisfied: bool | None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def nonblank(self) -> "AttemptFinding":
        if not self.criterion_id.strip() or not self.rationale.strip():
            raise ValueError("attempt findings need a criterion and supporting reason")
        return self


class AssessmentAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal[
        "scopebench.handoff.assessment_attempt.v1", "scopebench.handoff.assessment_attempt.v2"
    ]
    record_id: str = Field(min_length=1)
    attempt_id: str = Field(min_length=1)
    segment_index: int = Field(ge=1)
    assignment_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    submission_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    case_hash: str = Field(pattern=SHA)
    study_hash: str = Field(pattern=SHA)
    artifact_hash: str = Field(pattern=SHA)
    assessor_id: str = Field(min_length=1)
    independence_declared: bool
    session_evidence_kind: Literal["fixture", "observed"]
    status: Literal["interrupted", "incomplete", "cancelled", "stale", "completed"]
    criteria: list[AttemptFinding]
    assessment_seconds_lower_bound: float | None = Field(default=None, ge=0)
    time_unknown: bool
    timing_source: Literal["attempt_elapsed"]
    judgment_record_id: str | None = None
    recorded_at: str = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> "AssessmentAttempt":
        for name in (
            "record_id",
            "attempt_id",
            "assignment_id",
            "session_id",
            "submission_id",
            "case_id",
            "assessor_id",
            "recorded_at",
        ):
            if not getattr(self, name).strip():
                raise ValueError("assessment attempt identifiers must not be blank")
        if len({c.criterion_id for c in self.criteria}) != len(self.criteria):
            raise ValueError("assessment attempt criterion identifiers must be unique")
        if self.assessment_seconds_lower_bound is None and not self.time_unknown:
            raise ValueError("missing assessment time must remain unknown")
        if self.status == "completed":
            if not self.judgment_record_id or any(c.satisfied is None for c in self.criteria):
                raise ValueError("a completed attempt needs its explicit judgment and findings")
        elif self.judgment_record_id is not None:
            raise ValueError("an unfinished attempt cannot supply a judgment")
        return self


class TimedAssessmentAttempt(AssessmentAttempt):
    """New receipts retain UTC enclosure bounds for scheduling checks.

    The elapsed duration still uses the recording clock. The enclosure can
    include disconnected time and is used only to detect competing work.
    """

    schema_version: Literal["scopebench.handoff.assessment_attempt.v2"]
    interval_ended_at: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_enclosure(self) -> "TimedAssessmentAttempt":
        start, end = [
            datetime.fromisoformat(value) for value in (self.recorded_at, self.interval_ended_at)
        ]
        offsets = [value.utcoffset() for value in (start, end)]
        if any(offset is None or offset.total_seconds() != 0 for offset in offsets):
            raise ValueError("assessment scheduling bounds must be explicit UTC timestamps")
        if end < start:
            raise ValueError(
                "assessment scheduling clock moved backwards; preserve the draft and repair the clock"
            )
        # ISO timestamps retain microsecond precision. A duration cannot exceed
        # its UTC enclosure beyond that representation precision.
        if (
            self.assessment_seconds_lower_bound is not None
            and self.assessment_seconds_lower_bound > (end - start).total_seconds() + 0.000001
        ):
            raise ValueError(
                "assessment elapsed time exceeds its scheduling enclosure; preserve the draft and review the clock"
            )
        return self


def parse_assessment_attempt(value: Any) -> AssessmentAttempt:
    if not isinstance(value, dict):
        raise ValueError("assessment attempt input must be an object")
    if value.get("schema_version") == "scopebench.handoff.assessment_attempt.v2":
        return TimedAssessmentAttempt.model_validate(value)
    if value.get("schema_version") == "scopebench.handoff.assessment_attempt.v1":
        return AssessmentAttempt.model_validate(value)
    raise ValueError("unsupported assessment attempt schema; use its recorded source version")


class DraftBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    assignment_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    submission_id: str = Field(min_length=1)
    artifact_hash: str = Field(pattern=SHA)


class ActiveSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    record_id: str = Field(min_length=1)
    segment_index: int = Field(ge=1)
    seconds_lower_bound: float = Field(ge=0)
    recorded_at: str = Field(min_length=1)
    checkpoint_at: str | None = None


class AssessmentDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal["scopebench.handoff.assessment_draft.v1"]
    attempt_id: str = Field(min_length=1)
    binding: DraftBinding
    assessor_id: str = Field(min_length=1)
    independence_declared: bool
    supersedes: str | None
    supersession_reason: str | None
    findings: dict[str, AttemptFinding]
    finding_files: dict[str, str]
    packet_hash: str = Field(pattern=SHA)
    segments: list[str]
    active_segment: ActiveSegment | None
    status: Literal["active", "paused", "completed"]
    accepted: bool | None
    material_errors: int | None = Field(ge=0)
    rationale: str | None
    revisit: str | None

    @model_validator(mode="after")
    def consistent(self) -> "AssessmentDraft":
        if set(self.finding_files) != set(self.findings) or any(
            key != finding.criterion_id for key, finding in self.findings.items()
        ):
            raise ValueError("draft findings and recovery files disagree")
        if len(set(self.segments)) != len(self.segments) or any(
            not row.strip() for row in self.segments
        ):
            raise ValueError("draft segments must be unique nonblank identifiers")
        if (self.status == "active") != (self.active_segment is not None):
            raise ValueError("draft active segment and status disagree")
        if self.active_segment is not None and (
            self.active_segment.segment_index != len(self.segments) + 1
            or self.active_segment.record_id in self.segments
        ):
            raise ValueError("draft active segment must follow the retained segments")
        if self.accepted and self.material_errors:
            raise ValueError("accepted draft cannot contain material errors")
        if self.rationale is not None and not self.rationale.strip():
            raise ValueError("draft judgment rationale must not be blank")
        return self
