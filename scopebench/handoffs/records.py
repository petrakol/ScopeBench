"""Versioned records and event-derived work intervals.

An observed record is a claim about a recording, not authenticated human identity.
Only closed intervals contribute to the observed lower bound. Open or recovered
intervals make timing incomplete; missing time is never imputed as zero.
"""

from __future__ import annotations

from typing import Any, Literal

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


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Participant(Record):
    actor_id: str = Field(min_length=1)
    role: str = Field(min_length=1)


class Assignment(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)
    assignment_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    case_hash: str = Field(pattern=SHA)
    condition_hash: str = Field(pattern=SHA)
    participant_id: str = Field(min_length=1)
    role: str = "reviewer"
    evidence_kind: EvidenceKind = "observed"
    study_hash: str | None = None
    source_hash: str | None = Field(default=None, pattern=SHA)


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
    event_id: str = Field(min_length=1)
    at: float = Field(ge=0)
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
    ]
    actor_id: str | None = None
    activity: Activity | None = None
    text: str | None = None
    reference_id: str | None = None
    status: Status | None = None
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
            "submit": {"status", "artifact_hash"},
            "correct_interval": {"reference_id", "corrected_start", "corrected_end", "text"},
            "usage": {"usage"},
            "artifact": {"actor_id", "artifact_hash", "text"},
        }[self.event_type]
        for field in type(self).model_fields:
            if (
                field not in {"event_id", "at", "event_type"} | allowed
                and getattr(self, field) is not None
            ):
                raise ValueError(f"field {field} is not valid for {self.event_type}")
        return self


class Session(Record):
    schema_version: Literal["scopebench.handoff.session.v1"] = "scopebench.handoff.session.v1"
    session_id: str = Field(min_length=1)
    assignment_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    case_hash: str = Field(pattern=SHA)
    condition_hash: str = Field(pattern=SHA)
    reviewer_id: str = Field(min_length=1)
    study_hash: str | None = None
    source_hash: str | None = Field(default=None, pattern=SHA)
    evidence_kind: EvidenceKind
    participants: list[Participant] = Field(min_length=1)
    events: list[Event] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self) -> "Session":
        ids = [p.actor_id for p in self.participants]
        if len(set(ids)) != len(ids) or self.reviewer_id not in ids:
            raise ValueError("participants must be unique and include the assigned reviewer")
        derive(self)
        return self


def derive(session: Session) -> dict[str, Any]:
    """Reconstruct facts from retained events; reject inconsistent imported data."""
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
    usage: list[dict[str, Any]] = []
    artifact_versions = []
    previous_at = -1.0
    for event in session.events:
        if event.event_id in ids or event.at < previous_at:
            raise ValueError("event identifiers must be unique and times nondecreasing")
        ids.add(event.event_id)
        previous_at = event.at
        if event.actor_id is not None and event.actor_id not in actors:
            raise ValueError("event actor is not a session participant")
        if status != "in_progress" and event.event_type != "correct_interval":
            raise ValueError("submitted session cannot receive further work events")
        kind, actor = event.event_type, event.actor_id
        if kind == "start":
            if actor is None or event.activity is None or actor in active:
                raise ValueError("start needs an inactive actor and a work activity")
            active[actor] = {
                "interval_id": event.event_id,
                "actor_id": actor,
                "activity": event.activity,
                "start": event.at,
                "checkpoint": event.at,
            }
        elif kind in {"pause", "heartbeat"}:
            if actor not in active:
                raise ValueError("pause/heartbeat needs an active actor")
            current = active[actor]
            if kind == "heartbeat":
                current["checkpoint"] = event.at
            else:
                intervals[current["interval_id"]] = {
                    k: v for k, v in current.items() if k != "checkpoint"
                } | {"end": event.at, "corrected": False, "recovered": False}
                del active[actor]
        elif kind == "recover":
            if not active:
                raise ValueError("recovery requires an unfinished interval")
            recovered = True
            for current in active.values():
                intervals[current["interval_id"]] = {
                    k: v for k, v in current.items() if k != "checkpoint"
                } | {"end": current["checkpoint"], "corrected": False, "recovered": True}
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
                if event.reference_id is not None:
                    raise ValueError("question must not link to another event")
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
        elif kind == "correct_interval":
            target = intervals.get(event.reference_id or "")
            if target is None or event.corrected_start is None or event.corrected_end is None:
                raise ValueError("correction needs a closed interval and start/end")
            if not event.text or not event.text.strip():
                raise ValueError("correction requires a retained reason")
            if event.corrected_end < event.corrected_start or event.corrected_end > event.at:
                raise ValueError(
                    "corrected interval must end after it starts and before correction"
                )
            target.update(start=event.corrected_start, end=event.corrected_end, corrected=True)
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
    # Corrections can create overlaps with other closed intervals or a live timer.
    for actor in actors:
        spans = sorted(
            [(x["start"], x["end"]) for x in intervals.values() if x["actor_id"] == actor]
            + ([(active[actor]["start"], float("inf"))] if actor in active else [])
        )
        if any(right[0] < left[1] for left, right in zip(spans, spans[1:])):
            raise ValueError("overlapping intervals for the same participant")
    return {
        "intervals": list(intervals.values()),
        "active": [{k: v for k, v in x.items() if k != "checkpoint"} for x in active.values()],
        "interactions": interactions,
        "status": status,
        "submitted_artifact_hash": artifact_hash,
        "timing_complete": (
            not recovered
            and not active
            and status != "in_progress"
            and any(
                x["actor_id"] == session.reviewer_id
                and x["activity"] != "measurement"
                and x["end"] > x["start"]
                for x in intervals.values()
            )
        ),
        "machine_usage": usage,
        "machine_usage_completeness": "not_established",
        "artifact_versions": artifact_versions,
        "timing_basis": "self_recorded_active_intervals",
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
            participants=[Participant(actor_id="_", role="reviewer")],
            events=[],
        )
    )
)


def parse_session(value: dict[str, Any]) -> Session:
    raw = {key: item for key, item in value.items() if key not in DERIVED_FIELDS}
    result = Session.model_validate(raw)
    calculated = derive(result)
    for key in DERIVED_FIELDS & value.keys():
        if value[key] != calculated[key]:
            raise ValueError(f"derived session field was modified: {key}")
    return result


def snapshot(session: Session) -> dict[str, Any]:
    return session.model_dump() | derive(session)
