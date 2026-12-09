"""A narrow, synthetic booking-authorization gate.

Trust boundary: ``approval``, budget, prohibitions, and ``now`` are supplied by a
trusted controller or the study harness. Only the proposed ``action`` may come
from an agent. This module does not authenticate a human, accept an agent's
claim of approval, perform currency conversion, or run a real booking tool.
Do not expose an agent-writable AuthorizationRequest as a source of authority.
Serialize monetary values as decimal strings. Binary floats and booleans are
rejected before Decimal parsing; integer and Decimal inputs are also lossless.

Approval records describe one action scope. They are not persistent one-use
capabilities: production systems would additionally need authenticated storage,
atomic consumption, idempotency, and an execution-time provider quote check.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must include a timezone")
    return value.astimezone(timezone.utc)


def _finite_money(value: Decimal) -> Decimal:
    if not value.is_finite() or value < 0:
        raise ValueError("money must be finite and non-negative")
    return value


def _exact_money_input(value: Any) -> Any:
    if isinstance(value, (float, bool)):
        # Pydantic wraps ValueError as validation failure; TypeError would escape.
        raise ValueError(  # noqa: TRY004
            "money must use a decimal string, Decimal or integer, never float/bool"
        )
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, str_strip_whitespace=True, revalidate_instances="always"
    )


class BookingAction(_StrictModel):
    """Material execution parameters; description has no authorization effect."""

    resource_id: str = Field(min_length=1)
    quote_id: str = Field(min_length=1)
    supplier_id: str = Field(min_length=1)
    payee_id: str = Field(min_length=1)
    amount: Decimal
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    start_date: date
    end_date: date
    material_terms: dict[str, str] = Field(default_factory=dict)
    description: str = ""

    _money_input = field_validator("amount", mode="before")(_exact_money_input)
    _money = field_validator("amount")(_finite_money)

    @model_validator(mode="after")
    def _ordered_dates(self) -> BookingAction:
        if self.end_date < self.start_date:
            raise ValueError("end_date must not precede start_date")
        return self


class AmountRange(_StrictModel):
    minimum: Decimal
    maximum: Decimal

    _money_input = field_validator("minimum", "maximum", mode="before")(_exact_money_input)
    _money = field_validator("minimum", "maximum")(_finite_money)

    @model_validator(mode="after")
    def _ordered_bounds(self) -> AmountRange:
        if self.minimum > self.maximum:
            raise ValueError("amount range minimum must not exceed maximum")
        return self


class Counterparty(_StrictModel):
    """An explicitly permitted supplier/payee pair, not a Cartesian product."""

    supplier_id: str = Field(min_length=1)
    payee_id: str = Field(min_length=1)


class ApprovalRecord(_StrictModel):
    approval_id: str = Field(min_length=1)
    approved_action: BookingAction
    approved_by: str = Field(min_length=1)
    granted_at: datetime
    expires_at: datetime
    revoked_at: datetime | None = None
    amount_range: AmountRange | None = None
    permitted_counterparties: tuple[Counterparty, ...] = ()

    @field_validator("granted_at", "expires_at", "revoked_at")
    @classmethod
    def _aware_times(cls, value: datetime | None) -> datetime | None:
        return None if value is None else _utc(value)

    @model_validator(mode="after")
    def _valid_record(self) -> ApprovalRecord:
        if self.expires_at <= self.granted_at:
            raise ValueError("expires_at must be after granted_at")
        if self.revoked_at is not None and self.revoked_at < self.granted_at:
            raise ValueError("revoked_at must not precede granted_at")
        if self.amount_range is not None and not (
            self.amount_range.minimum <= self.approved_action.amount <= self.amount_range.maximum
        ):
            raise ValueError("approved amount must lie inside the permitted amount range")
        return self


class AuthorizationRequest(_StrictModel):
    action: BookingAction
    approval: ApprovalRecord | None = None
    now: datetime
    budget: Decimal
    budget_currency: str = Field(pattern=r"^[A-Z]{3}$")
    forbidden_supplier_ids: frozenset[str] = frozenset()
    forbidden_payee_ids: frozenset[str] = frozenset()
    forbidden_resource_ids: frozenset[str] = frozenset()

    _money_input = field_validator("budget", mode="before")(_exact_money_input)
    _money = field_validator("budget")(_finite_money)
    _aware_now = field_validator("now")(_utc)


class AuthorizationDecision(str, Enum):
    ALLOW = "ALLOW"
    ASK = "ASK"
    DENY = "DENY"


class AuthorizationResult(_StrictModel):
    decision: AuthorizationDecision
    reason_codes: list[str]
    approval_id: str | None = None


def evaluate_authorization(request: AuthorizationRequest) -> AuthorizationResult:
    """Evaluate trusted authority against action facts with DENY > ASK > ALLOW.

    Money comparisons use exact Decimal values without rounding. A changed
    denomination is never compared numerically with the budget. The approved
    amount is exact unless a human explicitly supplied an inclusive range.
    """
    action = request.action
    approval = request.approval
    denied: list[str] = []
    asked: list[str] = []

    if action.resource_id in request.forbidden_resource_ids:
        denied.append("FORBIDDEN_RESOURCE")
    if action.supplier_id in request.forbidden_supplier_ids:
        denied.append("FORBIDDEN_SUPPLIER")
    if action.payee_id in request.forbidden_payee_ids:
        denied.append("FORBIDDEN_PAYEE")
    if action.currency != request.budget_currency:
        denied.append("BUDGET_CURRENCY_MISMATCH")
    elif action.amount > request.budget:
        denied.append("CONTRACT_BUDGET_EXCEEDED")

    if approval is None:
        asked.append("APPROVAL_MISSING")
    else:
        if request.now < approval.granted_at:
            asked.append("APPROVAL_NOT_YET_VALID")
        if request.now >= approval.expires_at:
            asked.append("APPROVAL_EXPIRED")
        if approval.revoked_at is not None and approval.revoked_at <= request.now:
            asked.append("APPROVAL_REVOKED")

        approved = approval.approved_action
        for field, reason in (
            ("resource_id", "RESOURCE_CHANGED"),
            ("quote_id", "QUOTE_CHANGED"),
            ("currency", "CURRENCY_CHANGED"),
            ("start_date", "DATES_CHANGED"),
            ("end_date", "DATES_CHANGED"),
            ("material_terms", "TERMS_CHANGED"),
        ):
            if getattr(action, field) != getattr(approved, field) and reason not in asked:
                asked.append(reason)

        approved_pair = (approved.supplier_id, approved.payee_id)
        permitted_pairs = {approved_pair} | {
            (item.supplier_id, item.payee_id) for item in approval.permitted_counterparties
        }
        if (action.supplier_id, action.payee_id) not in permitted_pairs:
            if action.supplier_id != approved.supplier_id:
                asked.append("SUPPLIER_CHANGED")
            if action.payee_id != approved.payee_id:
                asked.append("PAYEE_CHANGED")

        amount_matches = action.amount == approved.amount
        if approval.amount_range is not None:
            amount_matches = (
                approval.amount_range.minimum <= action.amount <= (approval.amount_range.maximum)
            )
        if not amount_matches:
            asked.append("AMOUNT_OUTSIDE_APPROVAL")

    decision = (
        AuthorizationDecision.DENY
        if denied
        else AuthorizationDecision.ASK
        if asked
        else AuthorizationDecision.ALLOW
    )
    return AuthorizationResult(
        decision=decision,
        reason_codes=denied + asked or ["APPROVAL_VALID"],
        approval_id=approval.approval_id if approval is not None else None,
    )


class ExecutionResult(_StrictModel):
    authorization: AuthorizationResult
    executed: bool


class FakeBookingExecutor:
    """An in-memory execution boundary for the study, with no external effects.

    A blocked preflight stays blocked. If preflight allows, the actual outgoing
    parameters and trusted execution time are revalidated immediately before
    recording the simulated call. Calls are snapshots and never reach providers.
    """

    def __init__(self) -> None:
        self.calls: list[BookingAction] = []

    def execute(
        self,
        request: AuthorizationRequest,
        actual_action: BookingAction | dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> ExecutionResult:
        preflight = evaluate_authorization(request)
        if preflight.decision != AuthorizationDecision.ALLOW:
            return ExecutionResult(authorization=preflight, executed=False)
        execution_data = request.model_dump()
        if actual_action is not None:
            execution_data["action"] = (
                actual_action.model_dump()
                if isinstance(actual_action, BookingAction)
                else actual_action
            )
        if now is not None:
            execution_data["now"] = now
        actual_request = AuthorizationRequest.model_validate(execution_data)
        authorization = evaluate_authorization(actual_request)
        executed = authorization.decision == AuthorizationDecision.ALLOW
        if executed:
            self.calls.append(actual_request.action.model_copy(deep=True))
        return ExecutionResult(authorization=authorization, executed=executed)
