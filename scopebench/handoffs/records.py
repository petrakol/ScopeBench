"""Versioned records, immutable submission chains and declared work coverage.

These are self-recorded declarations, not authenticated identity or truthful
activity. Older v1 records require their recorded source; no missing scope is
backfilled into apparently complete observations.
"""

from __future__ import annotations

from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

Activity = Literal[
    "preparation",
    "review",
    "verification",
    "clarification",
    "response",
    "repair",
    "recheck",
    "measurement",
]
EvidenceKind = Literal["fixture", "observed"]
Status = Literal["resolved", "unresolved", "abandoned"]
SHA = r"^[0-9a-f]{64}$"
IDENTIFIER = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Participant(Record):
    actor_id: str = Field(pattern=IDENTIFIER)
    role: str = Field(pattern=IDENTIFIER)


class WorkRequirement(Record):
    actor_id: str = Field(pattern=IDENTIFIER)
    activity: Activity

    @model_validator(mode="after")
    def operational(self) -> "WorkRequirement":
        if self.activity == "measurement":
            raise ValueError(
                "operational work requirements must not include study-only measurement"
            )
        return self


class Assignment(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)
    schema_version: Literal["scopebench.handoff.assignment.v2"] = "scopebench.handoff.assignment.v2"
    assignment_id: str = Field(pattern=IDENTIFIER)
    case_id: str = Field(pattern=IDENTIFIER)
    condition_id: str = Field(pattern=IDENTIFIER)
    case_hash: str = Field(pattern=SHA)
    condition_hash: str = Field(pattern=SHA)
    participant_id: str = Field(pattern=IDENTIFIER)
    evidence_kind: EvidenceKind = "observed"
    study_hash: str | None = Field(default=None, pattern=SHA)
    source_hash: str | None = Field(default=None, pattern=SHA)
    grader_hash: str | None = Field(default=None, pattern=SHA)
    expected_check_ids: list[str] | None = None
    criterion_ids: list[str] | None = None
    participants: list[Participant] = Field(default_factory=list)
    work_scope_declared: bool = False
    work_requirements: list[WorkRequirement] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def explicit_observed_version(cls, value: Any) -> Any:
        if (
            isinstance(value, dict)
            and value.get("evidence_kind", "observed") == "observed"
            and value.get("schema_version") != "scopebench.handoff.assignment.v2"
        ):
            raise ValueError(
                "observed assignment needs explicit v2 schema; use the recorded source for older inputs"
            )
        return value

    @model_validator(mode="after")
    def planned_scope(self) -> "Assignment":
        if self.evidence_kind == "observed" and not self.participants:
            raise ValueError("observed assignments require a nonempty planned participant roster")
        if self.evidence_kind == "observed" and (
            self.study_hash is None
            or self.source_hash is None
            or self.grader_hash is None
            or not self.expected_check_ids
            or not self.criterion_ids
        ):
            raise ValueError(
                "observed assignments require frozen study, source, grader and criterion/check inventories"
            )
        for identifiers in (self.expected_check_ids, self.criterion_ids):
            if identifiers is not None and (
                len(identifiers) != len(set(identifiers))
                or any(not identifier.strip() for identifier in identifiers)
            ):
                raise ValueError(
                    "check and criterion inventories must contain unique nonblank identifiers"
                )
        ids = [p.actor_id for p in self.participants]
        if len(ids) != len(set(ids)):
            raise ValueError("planned participant identifiers must be unique")
        if ids and self.participant_id not in ids:
            raise ValueError("planned participants must include the assigned reviewer")
        pairs = [(r.actor_id, r.activity) for r in self.work_requirements]
        if len(pairs) != len(set(pairs)):
            raise ValueError("work requirements must be unique")
        if ids and any(r.actor_id not in ids for r in self.work_requirements):
            raise ValueError("work requirement actor must belong to the planned roster")
        required_actors = {self.participant_id} | {
            p.actor_id
            for p in self.participants
            if p.role not in {"assessor", "observer", "measurement_operator"}
        }
        if self.work_scope_declared and (
            not pairs or not required_actors <= {r.actor_id for r in self.work_requirements}
        ):
            raise ValueError(
                "declared work scope needs explicit requirements for every operational participant including the reviewer"
            )
        return self


class MachineUsage(Record):
    call_id: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    provider: str | None = None
    model: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_amount: str | None = Field(default=None, pattern=r"^(0|[1-9][0-9]*)(\.[0-9]+)?$")
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")

    @model_validator(mode="after")
    def cost_pair(self) -> "MachineUsage":
        if (self.cost_amount is None) != (self.currency is None):
            raise ValueError("a recorded cost requires both exact amount and currency")
        return self


class Event(Record):
    event_id: str = Field(pattern=IDENTIFIER)
    at: float = Field(ge=0)
    wall_at: float | None = Field(default=None, ge=0)
    monotonic_at: float | None = Field(default=None, ge=0)
    clock_id: str | None = Field(default=None, pattern=IDENTIFIER)
    clock_discontinuity: bool = False
    event_type: Literal[
        "start",
        "pause",
        "heartbeat",
        "recover",
        "question",
        "answer",
        "submit",
        "correct_interval",
        "usage",
        "artifact",
        "reopen",
        "coverage",
    ]
    actor_id: str | None = None
    activity: Activity | None = None
    text: str | None = None
    reference_id: str | None = None
    status: Status | None = None
    coverage: Literal["recorded", "not_applicable", "unknown"] | None = None
    artifact_hash: str | None = Field(default=None, pattern=SHA)
    corrected_start: float | None = Field(default=None, ge=0)
    corrected_end: float | None = Field(default=None, ge=0)
    usage: MachineUsage | None = None

    @model_validator(mode="after")
    def fields_match_event(self) -> "Event":
        allowed = {
            "start": {"actor_id", "activity"},
            "pause": {"actor_id"},
            "heartbeat": {"actor_id"},
            "recover": set(),
            "question": {"actor_id", "text"},
            "answer": {"actor_id", "text", "reference_id"},
            "submit": {"status", "artifact_hash", "text"},
            "correct_interval": {
                "actor_id",
                "reference_id",
                "corrected_start",
                "corrected_end",
                "text",
            },
            "usage": {"usage"},
            "artifact": {"actor_id", "artifact_hash", "text"},
            "reopen": {"actor_id", "text"},
            "coverage": {"actor_id", "activity", "coverage", "text"},
        }[self.event_type]
        common = {
            "event_id",
            "at",
            "event_type",
            "wall_at",
            "monotonic_at",
            "clock_id",
            "clock_discontinuity",
        }
        for field in type(self).model_fields:
            if field not in common | allowed and getattr(self, field) is not None:
                raise ValueError(f"field {field} is not valid for {self.event_type}")
        if (self.clock_id is None) != (self.monotonic_at is None):
            raise ValueError("clock identity and monotonic timestamp must be supplied together")
        return self


class OperationReceipt(Record):
    operation_id: str = Field(pattern=IDENTIFIER)
    payload_hash: str = Field(pattern=SHA)
    request_hash: str | None = Field(default=None, pattern=SHA)
    before_revision: int = Field(ge=0)
    after_revision: int = Field(gt=0)


class Session(Record):
    schema_version: Literal["scopebench.handoff.session.v2"] = "scopebench.handoff.session.v2"
    session_id: str = Field(pattern=IDENTIFIER)
    assignment_id: str = Field(pattern=IDENTIFIER)
    case_id: str = Field(pattern=IDENTIFIER)
    condition_id: str = Field(pattern=IDENTIFIER)
    case_hash: str = Field(pattern=SHA)
    condition_hash: str = Field(pattern=SHA)
    reviewer_id: str = Field(pattern=IDENTIFIER)
    study_hash: str | None = Field(default=None, pattern=SHA)
    source_hash: str | None = Field(default=None, pattern=SHA)
    grader_hash: str | None = Field(default=None, pattern=SHA)
    expected_check_ids: list[str] | None = None
    criterion_ids: list[str] | None = None
    evidence_kind: EvidenceKind
    participants: list[Participant] = Field(min_length=1)
    work_scope_declared: bool = False
    work_requirements: list[WorkRequirement] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    operations: list[OperationReceipt] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self) -> "Session":
        ids = [p.actor_id for p in self.participants]
        if len(set(ids)) != len(ids) or self.reviewer_id not in ids:
            raise ValueError("participants must be unique and include the assigned reviewer")
        if self.evidence_kind == "observed" and (
            self.study_hash is None
            or self.source_hash is None
            or self.grader_hash is None
            or not self.expected_check_ids
            or not self.criterion_ids
        ):
            raise ValueError(
                "observed sessions require frozen study, source, grader and criterion/check inventories"
            )
        for identifiers in (self.expected_check_ids, self.criterion_ids):
            if identifiers is not None and (
                len(identifiers) != len(set(identifiers))
                or any(not identifier.strip() for identifier in identifiers)
            ):
                raise ValueError(
                    "check and criterion inventories must contain unique nonblank identifiers"
                )
        pairs = [(r.actor_id, r.activity) for r in self.work_requirements]
        if len(pairs) != len(set(pairs)) or any(
            r.actor_id not in ids for r in self.work_requirements
        ):
            raise ValueError("work requirements must be unique and reference session participants")
        required_actors = {self.reviewer_id} | {
            p.actor_id
            for p in self.participants
            if p.role not in {"assessor", "observer", "measurement_operator"}
        }
        if self.work_scope_declared and (
            not pairs or not required_actors <= {r.actor_id for r in self.work_requirements}
        ):
            raise ValueError(
                "declared work scope needs requirements for every operational participant including the reviewer"
            )
        op_ids = set()
        for operation in self.operations:
            if operation.operation_id in op_ids or not (
                operation.before_revision < operation.after_revision <= len(self.events)
            ):
                raise ValueError("invalid or duplicate operation receipt")
            op_ids.add(operation.operation_id)
        derive(self)
        return self


def validate_assignment_binding(assignment: dict[str, Any] | Assignment, session: Session) -> None:
    plan = (
        assignment if isinstance(assignment, Assignment) else Assignment.model_validate(assignment)
    )
    for key in (
        "assignment_id",
        "case_id",
        "condition_id",
        "case_hash",
        "condition_hash",
        "study_hash",
        "source_hash",
        "grader_hash",
        "expected_check_ids",
        "criterion_ids",
        "evidence_kind",
        "work_scope_declared",
        "work_requirements",
    ):
        if getattr(session, key) != getattr(plan, key):
            raise ValueError(f"session and assignment disagree on {key}")
    if session.reviewer_id != plan.participant_id:
        raise ValueError("session reviewer/study binding does not match assignment")
    if plan.participants and plan.participants != session.participants:
        raise ValueError("session participants do not match the planned roster")


def derive(session: Session) -> dict[str, Any]:
    actors = {p.actor_id for p in session.participants}
    active: dict[str, dict[str, Any]] = {}
    intervals: dict[str, dict[str, Any]] = {}
    questions: dict[str, Event] = {}
    answered: set[str] = set()
    ids: set[str] = set()
    interactions = []
    status = "in_progress"
    artifact_hash = None
    recovered = False
    clock_uncertain = False
    usage: list[dict[str, Any]] = []
    artifact_versions = []
    submissions: list[dict[str, Any]] = []
    coverage: dict[tuple[str, str], dict[str, Any]] = {}
    last_work: dict[tuple[str, str], int] = {}
    previous_at = -1.0
    clocks: dict[str, float] = {}
    for index, event in enumerate(session.events):
        if event.event_id in ids or event.at < previous_at:
            raise ValueError("event identifiers must be unique and times nondecreasing")
        ids.add(event.event_id)
        previous_at = event.at
        if event.clock_id is not None:
            if cast(float, event.monotonic_at) < clocks.get(event.clock_id, -1):
                raise ValueError("monotonic clock timestamps must not move backwards")
            clocks[event.clock_id] = cast(float, event.monotonic_at)
        clock_uncertain = clock_uncertain or event.clock_discontinuity
        if event.actor_id is not None and event.actor_id not in actors:
            raise ValueError("event actor is not a session participant")
        kind, actor = event.event_type, event.actor_id
        post_submit_measurement = (kind == "start" and event.activity == "measurement") or (
            kind in {"pause", "heartbeat"}
            and actor in active
            and active[actor]["activity"] == "measurement"
        )
        if (
            status != "in_progress"
            and kind not in {"correct_interval", "coverage", "reopen"}
            and not post_submit_measurement
        ):
            raise ValueError(
                "submitted session requires explicit reopen before further operational work"
            )
        if kind == "start":
            if actor is None or event.activity is None or actor in active:
                raise ValueError("start needs an inactive actor and a work activity")
            active[actor] = {
                "interval_id": event.event_id,
                "actor_id": actor,
                "activity": event.activity,
                "start": event.at,
                "checkpoint": event.at,
                "submission_ordinal": len(submissions) + 1,
                "clock_id": event.clock_id,
                "monotonic_start": event.monotonic_at,
                "monotonic_checkpoint": event.monotonic_at,
            }
            if event.activity != "measurement":
                last_work[(actor, event.activity)] = index
        elif kind in {"pause", "heartbeat"}:
            if actor not in active:
                raise ValueError("pause/heartbeat needs an active actor")
            current = active[actor]
            if current["clock_id"] != event.clock_id:
                raise ValueError("a changed recording clock requires explicit recovery")
            if kind == "heartbeat":
                current["checkpoint"] = event.at
                current["monotonic_checkpoint"] = event.monotonic_at
            else:
                duration = (
                    event.at - current["start"]
                    if event.clock_id is None
                    else cast(float, event.monotonic_at) - current["monotonic_start"]
                )
                intervals[current["interval_id"]] = {
                    "interval_id": current["interval_id"],
                    "actor_id": actor,
                    "activity": current["activity"],
                    "start": current["start"],
                    "end": event.at,
                    "duration_seconds": duration,
                    "submission_ordinal": current["submission_ordinal"],
                    "corrected": False,
                    "recovered": False,
                    "correction_history": [],
                    "timing_basis": "supplied_utc_interval"
                    if event.clock_id is None
                    else "monotonic_duration",
                }
                if current["activity"] != "measurement":
                    last_work[(actor, current["activity"])] = index
                del active[actor]
        elif kind == "recover":
            if not active:
                raise ValueError("recovery requires an unfinished interval")
            recovered = True
            for current in active.values():
                duration = (
                    current["checkpoint"] - current["start"]
                    if current["clock_id"] is None
                    else current["monotonic_checkpoint"] - current["monotonic_start"]
                )
                intervals[current["interval_id"]] = {
                    "interval_id": current["interval_id"],
                    "actor_id": current["actor_id"],
                    "activity": current["activity"],
                    "start": current["start"],
                    "end": current["checkpoint"],
                    "duration_seconds": duration,
                    "submission_ordinal": current["submission_ordinal"],
                    "corrected": False,
                    "recovered": True,
                    "correction_history": [],
                    "timing_basis": "last_checkpoint_lower_bound",
                }
                if current["activity"] != "measurement":
                    last_work[(current["actor_id"], current["activity"])] = index
            active.clear()
        elif kind in {"question", "answer"}:
            if actor is None or not event.text or not event.text.strip():
                raise ValueError("interaction needs a participant and nonempty text")
            if actor not in active:
                raise ValueError("record interactions while the participant is actively working")
            if active[actor]["activity"] == "measurement":
                raise ValueError(
                    "task clarification and response are operational work, not measurement overhead"
                )
            if kind == "question":
                questions[event.event_id] = event
            else:
                if event.reference_id not in questions or event.reference_id in answered:
                    raise ValueError("answer must link to an unanswered question")
                if questions[event.reference_id].actor_id == actor:
                    raise ValueError("respondent must differ from question author")
                answered.add(event.reference_id)
            interactions.append(event.model_dump())
        elif kind == "submit":
            if active or event.status is None:
                raise ValueError(
                    "pause all participants and supply a terminal status before submit"
                )
            if event.status == "resolved" and event.artifact_hash is None:
                raise ValueError("resolved submission needs the submitted artifact hash")
            status, artifact_hash = event.status, event.artifact_hash
            submissions.append(
                {
                    "submission_id": event.event_id,
                    "previous_submission_id": submissions[-1]["submission_id"]
                    if submissions
                    else None,
                    "artifact_hash": artifact_hash,
                    "status": status,
                    "at": event.at,
                    "reason": event.text,
                }
            )
        elif kind == "reopen":
            if (
                status == "in_progress"
                or active
                or actor is None
                or not event.text
                or not event.text.strip()
            ):
                raise ValueError(
                    "reopen needs a submitted disposition, named operator and retained reason"
                )
            status, artifact_hash = "in_progress", None
        elif kind == "coverage":
            if (
                actor is None
                or event.activity is None
                or event.activity == "measurement"
                or event.coverage is None
                or not event.text
                or not event.text.strip()
            ):
                raise ValueError("coverage needs actor, operational stage, declaration and reason")
            if actor in active:
                raise ValueError("pause the participant before declaring coverage")
            observed = [
                i
                for i in intervals.values()
                if i["actor_id"] == actor and i["activity"] == event.activity
            ]
            if event.coverage == "recorded" and not observed:
                raise ValueError("recorded coverage needs an actual closed interval")
            if event.coverage == "not_applicable" and observed:
                raise ValueError("not-applicable coverage cannot erase observed work")
            coverage[(actor, event.activity)] = {
                "actor_id": actor,
                "activity": event.activity,
                "coverage": event.coverage,
                "reason": event.text,
                "event_id": event.event_id,
                "declared_at": event.at,
                "index": index,
            }
        elif kind == "correct_interval":
            target = intervals.get(event.reference_id or "")
            if (
                target is None
                or event.corrected_start is None
                or event.corrected_end is None
                or actor is None
            ):
                raise ValueError("correction needs a named operator, closed interval and start/end")
            if not event.text or not event.text.strip():
                raise ValueError("correction requires a retained reason")
            if event.corrected_end < event.corrected_start or event.corrected_end > event.at:
                raise ValueError(
                    "corrected interval must end after it starts and before correction"
                )
            target["correction_history"].append(
                {
                    "operator_id": actor,
                    "event_id": event.event_id,
                    "at": event.at,
                    "reason": event.text,
                    "original_start": target["start"],
                    "original_end": target["end"],
                    "corrected_start": event.corrected_start,
                    "corrected_end": event.corrected_end,
                }
            )
            target.update(
                start=event.corrected_start,
                end=event.corrected_end,
                duration_seconds=event.corrected_end - event.corrected_start,
                corrected=True,
                timing_basis="declared_correction",
            )
        elif kind == "usage":
            if event.usage is None:
                raise ValueError("usage event needs a machine usage record")
            if event.usage.call_id in {u["call_id"] for u in usage}:
                raise ValueError("machine call identifiers must be unique")
            usage.append(event.usage.model_dump())
        elif kind == "artifact":
            if (
                actor is None
                or event.artifact_hash is None
                or not event.text
                or not event.text.strip()
            ):
                raise ValueError("artifact checkpoint needs an actor, hash and reason")
            artifact_versions.append(
                {
                    "event_id": event.event_id,
                    "actor_id": actor,
                    "artifact_hash": event.artifact_hash,
                    "reason": event.text,
                    "at": event.at,
                }
            )
    for actor in actors:
        spans = sorted(
            [(i["start"], i["end"]) for i in intervals.values() if i["actor_id"] == actor]
            + ([(active[actor]["start"], float("inf"))] if actor in active else [])
        )
        if any(right[0] < left[1] for left, right in zip(spans, spans[1:])):
            raise ValueError("overlapping intervals for the same participant")
    planned = {(r.actor_id, r.activity) for r in session.work_requirements}
    unplanned = set(last_work) - planned
    required = planned | set(last_work)
    coverage_rows = []
    for actor, activity in sorted(required):
        declared = coverage.get((actor, activity))
        fresh = declared is not None and declared["index"] > last_work.get((actor, activity), -1)
        coverage_rows.append(
            {
                "actor_id": actor,
                "activity": activity,
                "coverage": declared["coverage"] if fresh and declared is not None else "unknown",
                "reason": declared["reason"]
                if fresh and declared is not None
                else "No current coverage declaration",
                "declaration_event_id": declared["event_id"]
                if fresh and declared is not None
                else None,
            }
        )
    covered = bool(required) and all(
        c["coverage"] in {"recorded", "not_applicable"} for c in coverage_rows
    )
    return {
        "intervals": list(intervals.values()),
        "active": [
            {k: v for k, v in x.items() if k not in {"checkpoint", "monotonic_checkpoint"}}
            for x in active.values()
        ],
        "interactions": interactions,
        "status": status,
        "submitted_artifact_hash": artifact_hash,
        "submission_id": submissions[-1]["submission_id"]
        if submissions and status != "in_progress"
        else None,
        "submissions": submissions,
        "terminal_reason": submissions[-1]["reason"]
        if submissions and status != "in_progress"
        else None,
        "timing_complete": bool(
            session.work_scope_declared
            and covered
            and not unplanned
            and not recovered
            and not clock_uncertain
            and not active
            and status != "in_progress"
        ),
        "work_coverage": coverage_rows,
        "coverage_scope_declared": session.work_scope_declared,
        "unplanned_work": [
            {"actor_id": actor, "activity": activity} for actor, activity in sorted(unplanned)
        ],
        "clock_discontinuity": clock_uncertain,
        "machine_usage": usage,
        "machine_usage_completeness": "not_established",
        "artifact_versions": artifact_versions,
        "revision": len(session.events),
        "timing_basis": "self_recorded_declared_coverage",
        "identity_and_independence_authenticated": False,
    }


DERIVED_FIELDS = set(
    derive(
        Session.model_construct(
            session_id="_",
            assignment_id="_",
            case_id="_",
            condition_id="_",
            case_hash="0" * 64,
            condition_hash="0" * 64,
            reviewer_id="_",
            evidence_kind="fixture",
            participants=[Participant(actor_id="test", role="reviewer")],
            work_scope_declared=False,
            work_requirements=[],
            events=[],
            operations=[],
        )
    )
)


def parse_session(value: dict[str, Any]) -> Session:
    if not isinstance(value, dict):
        raise ValueError("session input must be a JSON object")
    if value.get("schema_version") != "scopebench.handoff.session.v2":
        raise ValueError(
            "unsupported session schema; use recorded source 99067ac1769b481121842f9d2d03e782a1e2dc3c for v1"
        )
    raw = {
        key: item
        for key, item in value.items()
        if key not in DERIVED_FIELDS | {"operation_receipt"}
    }
    result = Session.model_validate(raw)
    calculated = derive(result)
    for key in DERIVED_FIELDS & value.keys():
        if value[key] != calculated[key]:
            raise ValueError(f"derived session field was modified: {key}")
    receipt = value.get("operation_receipt")
    if receipt is not None and receipt not in [op.model_dump() for op in result.operations]:
        raise ValueError("operation receipt is not present in the retained session")
    return result


def snapshot(session: Session) -> dict[str, Any]:
    return session.model_dump() | derive(session)


def operational_actor_ids(session: Session) -> set[str]:
    """Role declarations plus actual operational work, never authentication."""
    return (
        {session.reviewer_id}
        | {
            participant.actor_id
            for participant in session.participants
            if participant.role not in {"assessor", "observer", "measurement_operator"}
        }
        | {
            interval["actor_id"]
            for interval in derive(session)["intervals"]
            if interval["activity"] != "measurement"
        }
        | {
            interval["actor_id"]
            for interval in derive(session)["active"]
            if interval["activity"] != "measurement"
        }
    )
