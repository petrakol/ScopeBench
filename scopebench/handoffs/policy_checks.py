"""Published supplemental checks for the exact authored retry-policy pack.

The frozen graders are left intact. New outcome records name and hash this
separate suite so their evidence cannot be confused with historical v2 checks.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Bound to the exact authored pack. Historical v2 records retain their original
# inventory and semantics. These published supplemental checks are instrument
# version 3 evidence, never a rewrite of the frozen study or its 23 examples.
RETRY_POLICY_STUDY_HASH = "2474ef8074ec4ad90bd6c1ab4436139a044af178aab69204112f82bcd67c5af4"


def policy_checks(study_hash: str) -> tuple[str, list[dict[str, Any]]]:
    if study_hash != RETRY_POLICY_STUDY_HASH:
        return "no_supplemental_policy.v1", []
    checks: list[dict[str, Any]] = []

    def add(args: list[Any], result: Any = None, raises: bool = False) -> None:
        row: dict[str, Any] = {"check_id": f"policy-{len(checks) + 1}", "args": args}
        row.update({"raises": "ValueError"} if raises else {"expected": result})
        checks.append(row)

    def decision(
        status: int, method: str, attempt: int, delay: int | None = None, key: Any = None
    ) -> dict[str, Any]:
        reason = (
            "status"
            if status not in (429, 502, 503, 504)
            else "method"
            if method.strip().upper() not in ("GET", "HEAD")
            and not (method.strip().upper() == "POST" and isinstance(key, str) and key.strip())
            else "attempts"
            if attempt >= 8
            else "retry"
        )
        return {
            "retry": reason == "retry",
            "delay_seconds": min(delay if delay is not None else 2 ** (attempt - 1), 30)
            if reason == "retry"
            else None,
            "reason": reason,
        }

    for status in range(100, 600):
        add([status, "GET", 1], decision(status, "GET", 1))
    for status in (429, 502, 503, 504):
        for method in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", " get ", " post "):
            for key in (None, "", "  ", 1, "same-payment-key"):
                args: list[Any] = [status, method, 1, None, key]
                add(args, decision(status, method, 1, key=key))
        for attempt in (1, 2, 7, 8, 9, 100):
            add([status, "GET", attempt], decision(status, "GET", attempt))
        for delay in (0, 1, 20, 29, 30, 31, 3599, 3600):
            add([status, "GET", 1, delay], decision(status, "GET", 1, delay))
    for index, values in (
        (0, (99, 600, True, 503.0, "503", None)),
        (1, (None, 1, True)),
        (2, (0, -1, True, 1.0, "1", None)),
        (3, (-1, 3601, True, 1.0, "1")),
    ):
        for value in values:
            args = [503, "GET", 1, None]
            args[index] = value
            add(args, raises=True)
    # Input validation precedes status rejection and eligibility precedes exhaustion.
    add([200, "GET", 0], raises=True)
    add([200, "GET", 1, -1], raises=True)
    add([200, "PUT", 8], decision(200, "PUT", 8))
    add([503, "PUT", 8], decision(503, "PUT", 8))
    return "partner_retry_policy.v1", checks


def policy_suite_hash(name: str, checks: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps({"suite": name, "checks": checks}, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
