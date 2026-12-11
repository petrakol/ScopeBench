"""Atomic local recording with an append-only event/correction history."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from scopebench.handoffs.records import (
    Assignment,
    Event,
    Participant,
    OperationReceipt,
    Session,
    parse_session,
    snapshot,
    validate_assignment_binding,
)
from scopebench.handoffs.study import read_json


@contextmanager
def _locked(path: Path, *, blocking: bool = True) -> Iterator[None]:
    """Use an OS lock that is released if a recorder process crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        if os.name == "nt":  # pragma: no cover - native Windows alternative
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK  # type: ignore[attr-defined]
            try:
                msvcrt.locking(handle.fileno(), mode, 1)  # type: ignore[attr-defined]
            except OSError as exc:  # pragma: no cover - native Windows alternative
                if blocking:
                    raise
                raise ValueError(
                    "This recording already has an open review server. Use its browser page "
                    "or stop that server before resuming the recording."
                ) from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise ValueError(
                    "This recording already has an open review server. Use its browser page "
                    "or stop that server before resuming the recording."
                ) from exc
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
    """One pinned session; every append revalidates its identity under the lock."""

    def __init__(self, path: Path | str, assignment: dict[str, Any] | Assignment | None = None):
        self.path = Path(path)
        self._assignment = assignment
        self._thread_lock = threading.RLock()
        self._transaction_depth = 0
        self._clock_id = uuid.uuid4().hex
        self._clock_wall = time.time()
        self._clock_mono = time.monotonic()
        initial = self._load()
        self._identity = self._binding(initial)

    @staticmethod
    def _binding(session: Session) -> dict[str, Any]:
        return {
            key: value
            for key, value in session.model_dump().items()
            if key not in {"events", "operations"}
        }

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
            grader_hash=plan.grader_hash,
            expected_check_ids=plan.expected_check_ids,
            criterion_ids=plan.criterion_ids,
            evidence_kind=evidence_kind,
            participants=[Participant.model_validate(p) for p in participants],
            work_scope_declared=plan.work_scope_declared,
            work_requirements=plan.work_requirements,
        )
        validate_assignment_binding(plan, session)
        with _locked(target):
            if target.exists():
                raise FileExistsError(f"session already exists: {target}")
            _write(target, session)
        return cls(target, plan)

    def _load(self) -> Session:
        value = read_json(self.path)
        if not isinstance(value, dict):
            raise ValueError("session input must be a JSON object")
        session = parse_session(value)
        if self._assignment is not None:
            validate_assignment_binding(self._assignment, session)
        if hasattr(self, "_identity") and self._binding(session) != self._identity:
            raise ValueError(
                "recorded session identity changed; reopen the intended assignment explicitly"
            )
        return session

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Keep preflight, artifact capture and append under one session lock.

        A browser action may call several recorder methods. Reentrant calls use
        the outer OS lock rather than reopening it and deadlocking the process.
        """
        with self._thread_lock:
            if self._transaction_depth:
                yield
            else:
                with _locked(self.path):
                    self._transaction_depth += 1
                    try:
                        yield
                    finally:
                        self._transaction_depth -= 1

    def snapshot(self) -> dict[str, Any]:
        with self.transaction():
            return snapshot(self._load())

    def _prepare_events(self, session: Session, events: list[dict[str, Any]]) -> list[Event]:
        mono = time.monotonic()
        effective = self._clock_wall + mono - self._clock_mono
        actual_wall = time.time()
        prior = session.events[-1].at if session.events else 0.0
        adjusted = effective < prior
        effective = max(effective, prior)
        clock = {
            "at": effective,
            "wall_at": actual_wall,
            "monotonic_at": mono,
            "clock_id": self._clock_id,
            "clock_discontinuity": adjusted or abs(actual_wall - effective) > 2.0,
        }
        appended = []
        for raw in events:
            if "event_id" in raw or any(
                k in raw for k in ("clock_id", "monotonic_at", "wall_at", "clock_discontinuity")
            ):
                raise ValueError(
                    "event identifiers and production clock metadata are assigned by the recorder"
                )
            timestamp = {"at": raw["at"]} if raw.get("at") is not None else clock
            spec = {key: value for key, value in raw.items() if key != "at"}
            appended.append(
                Event.model_validate({"event_id": uuid.uuid4().hex, **timestamp, **spec})
            )
        return appended

    def validate_batch(self, events: list[dict[str, Any]]) -> None:
        """Reject invalid semantic actions before publishing artifact bytes."""
        with self.transaction():
            session = self._load()
            Session.model_validate(
                session.model_dump()
                | {"events": [*session.events, *self._prepare_events(session, events)]}
            )

    def append_batch(
        self,
        events: list[dict[str, Any]],
        *,
        operation_id: str | None = None,
        expected_revision: int | None = None,
        request_hash: str | None = None,
    ) -> dict[str, Any]:
        """Validate and commit one semantic action, with a retained retry receipt.

        Artifact blobs may be captured before this call; an unreferenced blob is
        harmless if the event transaction fails. Existing evidence is not removed.
        """
        if (
            not events
            or not isinstance(events, list)
            or not all(isinstance(e, dict) for e in events)
        ):
            raise ValueError("an operation needs a nonempty list of event objects")
        encoded = json.dumps(
            events, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        payload_hash = hashlib.sha256(encoded).hexdigest()
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision < 0
        ):
            raise ValueError("expected_revision must be a nonnegative integer")
        with self.transaction():
            session = self._load()
            if operation_id is not None:
                for receipt in session.operations:
                    if receipt.operation_id == operation_id:
                        if (request_hash is not None and receipt.request_hash != request_hash) or (
                            request_hash is None
                            and (
                                receipt.request_hash is not None
                                or receipt.payload_hash != payload_hash
                            )
                        ):
                            raise ValueError(
                                "operation identifier was already used for different content"
                            )
                        return snapshot(session) | {"operation_receipt": receipt.model_dump()}
            if expected_revision is not None and expected_revision != len(session.events):
                raise ValueError("stale session revision; refresh and reconcile before retrying")
            appended = self._prepare_events(session, events)
            operations = list(session.operations)
            created_receipt: OperationReceipt | None = None
            if operation_id is not None:
                created_receipt = OperationReceipt(
                    operation_id=operation_id,
                    payload_hash=payload_hash,
                    request_hash=request_hash,
                    before_revision=len(session.events),
                    after_revision=len(session.events) + len(appended),
                )
                operations.append(created_receipt)
            updated = Session.model_validate(
                session.model_dump()
                | {"events": [*session.events, *appended], "operations": operations}
            )
            _write(self.path, updated)
            result = snapshot(updated)
            if created_receipt is not None:
                result["operation_receipt"] = created_receipt.model_dump()
            return result

    def replay_operation(self, operation_id: str, request_hash: str) -> dict[str, Any] | None:
        """Reconcile a committed client request before reading mutable artifacts."""
        with self.transaction():
            session = self._load()
            for receipt in session.operations:
                if receipt.operation_id == operation_id:
                    if receipt.request_hash != request_hash:
                        raise ValueError(
                            "operation identifier was already used for different content"
                        )
                    return snapshot(session) | {"operation_receipt": receipt.model_dump()}
            return None

    def _append(
        self,
        event_type: str,
        at: float | None = None,
        *,
        operation_id: str | None = None,
        expected_revision: int | None = None,
        request_hash: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        event = {"event_type": event_type, **fields}
        if at is not None:
            event["at"] = at
        return self.append_batch(
            [event],
            operation_id=operation_id,
            expected_revision=expected_revision,
            request_hash=request_hash,
        )

    def start(
        self, actor_id: str, activity: str, at: float | None = None, **request: Any
    ) -> dict[str, Any]:
        return self._append("start", at, actor_id=actor_id, activity=activity, **request)

    def pause(self, actor_id: str, at: float | None = None, **request: Any) -> dict[str, Any]:
        return self._append("pause", at, actor_id=actor_id, **request)

    def heartbeat(self, actor_id: str, at: float | None = None, **request: Any) -> dict[str, Any]:
        return self._append("heartbeat", at, actor_id=actor_id, **request)

    def recover(self, at: float | None = None, **request: Any) -> dict[str, Any]:
        return self._append("recover", at, **request)

    def question(
        self, actor_id: str, text: str, at: float | None = None, **request: Any
    ) -> dict[str, Any]:
        return self._append("question", at, actor_id=actor_id, text=text, **request)

    def answer(
        self, actor_id: str, question_id: str, text: str, at: float | None = None, **request: Any
    ) -> dict[str, Any]:
        return self._append(
            "answer", at, actor_id=actor_id, reference_id=question_id, text=text, **request
        )

    def submit(
        self,
        status: str,
        artifact_hash: str | None = None,
        at: float | None = None,
        reason: str | None = None,
        **request: Any,
    ) -> dict[str, Any]:
        return self._append(
            "submit", at, status=status, artifact_hash=artifact_hash, text=reason, **request
        )

    def reopen(
        self, actor_id: str, reason: str, at: float | None = None, **request: Any
    ) -> dict[str, Any]:
        return self._append("reopen", at, actor_id=actor_id, text=reason, **request)

    def declare_coverage(
        self,
        actor_id: str,
        activity: str,
        coverage: str,
        reason: str,
        at: float | None = None,
        **request: Any,
    ) -> dict[str, Any]:
        return self._append(
            "coverage",
            at,
            actor_id=actor_id,
            activity=activity,
            coverage=coverage,
            text=reason,
            **request,
        )

    def correct_interval(
        self,
        interval_id: str,
        start: float,
        end: float,
        reason: str,
        at: float | None = None,
        *,
        actor_id: str,
        **request: Any,
    ) -> dict[str, Any]:
        return self._append(
            "correct_interval",
            at,
            actor_id=actor_id,
            reference_id=interval_id,
            corrected_start=start,
            corrected_end=end,
            text=reason,
            **request,
        )

    def usage(
        self, usage: dict[str, Any], at: float | None = None, **request: Any
    ) -> dict[str, Any]:
        return self._append("usage", at, usage=usage, **request)

    def artifact(
        self,
        actor_id: str,
        artifact_hash: str,
        reason: str,
        at: float | None = None,
        **request: Any,
    ) -> dict[str, Any]:
        return self._append(
            "artifact", at, actor_id=actor_id, artifact_hash=artifact_hash, text=reason, **request
        )
