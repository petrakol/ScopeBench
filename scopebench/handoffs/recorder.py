"""Atomic local recording with an append-only event/correction history."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from scopebench.handoffs.records import (
    Assignment,
    Event,
    Participant,
    Session,
    parse_session,
    snapshot,
)
from scopebench.handoffs.study import read_json


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Use an OS lock that is released if a recorder process crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        if os.name == "nt":  # pragma: no cover - native Windows alternative
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # type: ignore[attr-defined]
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write(path: Path, value: Session) -> None:
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".handoff-",
            delete=False,
        ) as handle:
            name = handle.name
            json.dump(value.model_dump(), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


class Recorder:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._load()

    @classmethod
    def create(
        cls,
        path: Path | str,
        assignment: dict[str, Any],
        participants: list[dict[str, Any]],
        evidence_kind: str = "observed",
    ) -> "Recorder":
        target = Path(path)
        plan = Assignment.model_validate(assignment)
        if evidence_kind != plan.evidence_kind:
            raise ValueError("recording evidence kind must match its assignment")
        session = Session(
            session_id=uuid.uuid4().hex,
            assignment_id=plan.assignment_id,
            case_id=plan.case_id,
            condition_id=plan.condition_id,
            case_hash=plan.case_hash,
            condition_hash=plan.condition_hash,
            reviewer_id=plan.participant_id,
            study_hash=plan.study_hash,
            source_hash=plan.source_hash,
            evidence_kind=evidence_kind,
            participants=[Participant.model_validate(p) for p in participants],
        )
        with _locked(target):
            if target.exists():
                raise FileExistsError(f"session already exists: {target}")
            _write(target, session)
        return cls(target)

    def _load(self) -> Session:
        value = read_json(self.path)
        if not isinstance(value, dict):
            raise ValueError("session input must be a JSON object")
        return parse_session(value)

    def snapshot(self) -> dict[str, Any]:
        return snapshot(self._load())

    def _append(self, event_type: str, at: float | None = None, **fields: Any) -> dict[str, Any]:
        with _locked(self.path):
            session = self._load()
            event = Event.model_validate(
                {
                    "event_id": uuid.uuid4().hex,
                    "event_type": event_type,
                    "at": time.time() if at is None else at,
                    **fields,
                }
            )
            updated = Session.model_validate(
                session.model_dump() | {"events": [*session.events, event]}
            )
            _write(self.path, updated)
            return snapshot(updated)

    def start(self, actor_id: str, activity: str, at: float | None = None) -> dict[str, Any]:
        return self._append("start", at, actor_id=actor_id, activity=activity)

    def pause(self, actor_id: str, at: float | None = None) -> dict[str, Any]:
        return self._append("pause", at, actor_id=actor_id)

    def heartbeat(self, actor_id: str, at: float | None = None) -> dict[str, Any]:
        return self._append("heartbeat", at, actor_id=actor_id)

    def recover(self, at: float | None = None) -> dict[str, Any]:
        """Close crashed timers at their last checkpoint and flag missing timing."""
        return self._append("recover", at)

    def question(self, actor_id: str, text: str, at: float | None = None) -> dict[str, Any]:
        return self._append("question", at, actor_id=actor_id, text=text)

    def answer(
        self,
        actor_id: str,
        question_id: str,
        text: str,
        at: float | None = None,
    ) -> dict[str, Any]:
        return self._append("answer", at, actor_id=actor_id, reference_id=question_id, text=text)

    def submit(
        self,
        status: str,
        artifact_hash: str | None = None,
        at: float | None = None,
    ) -> dict[str, Any]:
        return self._append("submit", at, status=status, artifact_hash=artifact_hash)

    def correct_interval(
        self,
        interval_id: str,
        start: float,
        end: float,
        reason: str,
        at: float | None = None,
    ) -> dict[str, Any]:
        return self._append(
            "correct_interval",
            at,
            reference_id=interval_id,
            corrected_start=start,
            corrected_end=end,
            text=reason,
        )

    def usage(self, usage: dict[str, Any], at: float | None = None) -> dict[str, Any]:
        """Record supplied usage; absence of a record never means zero cost."""
        return self._append("usage", at, usage=usage)

    def artifact(
        self,
        actor_id: str,
        artifact_hash: str,
        reason: str,
        at: float | None = None,
    ) -> dict[str, Any]:
        """Retain intermediate repair versions without storing source content."""
        return self._append(
            "artifact", at, actor_id=actor_id, artifact_hash=artifact_hash, text=reason
        )
