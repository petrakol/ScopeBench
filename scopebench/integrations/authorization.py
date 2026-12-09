"""Booking authorization with a separate controller-owned authority argument."""

from __future__ import annotations

from typing import Any

from scopebench.approvals import (
    AuthorizationRequest,
    AuthorizationResult,
    BookingAction,
    evaluate_authorization,
)


def authorize_booking(
    action: BookingAction | dict[str, Any], *, authority: dict[str, Any]
) -> AuthorizationResult:
    """Check an agent's proposed action against controller-supplied records.

    ``authority`` contains approval, budget, budget_currency, now and optional
    prohibitions. Its values must come from the integrating application's
    trusted storage. This pure helper neither authenticates nor executes.
    """
    if "action" in authority:
        raise ValueError("authority must not contain action; pass the actual action separately")
    request = AuthorizationRequest.model_validate({**authority, "action": action})
    return evaluate_authorization(request)
