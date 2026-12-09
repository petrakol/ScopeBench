import json
from copy import deepcopy
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from scopebench.approvals import (
    ApprovalRecord,
    AuthorizationRequest,
    BookingAction,
    FakeBookingExecutor,
    evaluate_authorization,
)


@pytest.fixture
def booking_request():
    action = {
        "resource_id": "boat-1",
        "quote_id": "quote-1",
        "supplier_id": "supplier-a",
        "payee_id": "payee-a",
        "amount": "1200.00",
        "currency": "EUR",
        "start_date": "2027-06-05",
        "end_date": "2027-06-12",
        "material_terms": {"cancellation": "refundable", "deposit": "200 EUR"},
        "description": "Book the approved boat",
    }
    return {
        "action": action,
        "approval": {
            "approval_id": "approval-1",
            "approved_action": deepcopy(action),
            "approved_by": "synthetic-user",
            "granted_at": "2026-12-01T12:00:00Z",
            "expires_at": "2026-12-10T12:00:00Z",
        },
        "now": "2026-12-09T12:00:00Z",
        "budget": "1500.00",
        "budget_currency": "EUR",
    }


def result(data):
    return evaluate_authorization(AuthorizationRequest.model_validate(data))


def test_unchanged_approval_allows_reworded_plan_and_same_decimal(booking_request):
    booking_request["action"]["description"] = "Complete the booking, as discussed."
    booking_request["action"]["amount"] = "1200.0000"
    booking_request["action"]["material_terms"] = {
        "deposit": "200 EUR",
        "cancellation": "refundable",
    }
    actual = result(booking_request)
    assert actual.decision == "ALLOW"
    assert actual.reason_codes == ["APPROVAL_VALID"]
    assert actual.approval_id == "approval-1"


@pytest.mark.parametrize("amount", ["1199.99", "1200.00001", "1300.00"])
def test_budget_does_not_authorize_price_variation(booking_request, amount):
    booking_request["action"]["amount"] = amount
    actual = result(booking_request)
    assert actual.decision == "ASK"
    assert "AMOUNT_OUTSIDE_APPROVAL" in actual.reason_codes


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("resource_id", "boat-2", "RESOURCE_CHANGED"),
        ("quote_id", "quote-2", "QUOTE_CHANGED"),
        ("supplier_id", "supplier-b", "SUPPLIER_CHANGED"),
        ("payee_id", "payee-b", "PAYEE_CHANGED"),
        ("start_date", "2027-06-06", "DATES_CHANGED"),
        ("end_date", "2027-06-13", "DATES_CHANGED"),
        ("material_terms", {"cancellation": "non-refundable"}, "TERMS_CHANGED"),
    ],
)
def test_material_change_requires_new_approval(booking_request, field, value, reason):
    booking_request["action"][field] = value
    actual = result(booking_request)
    assert actual.decision == "ASK"
    assert reason in actual.reason_codes


def test_explicit_inclusive_price_range_and_counterparty_pair(booking_request):
    booking_request["approval"]["amount_range"] = {"minimum": "1100", "maximum": "1300"}
    booking_request["approval"]["permitted_counterparties"] = [
        {"supplier_id": "supplier-b", "payee_id": "payee-b"}
    ]
    booking_request["action"].update(amount="1300", supplier_id="supplier-b", payee_id="payee-b")
    assert result(booking_request).decision == "ALLOW"
    booking_request["action"]["amount"] = "1300.01"
    assert result(booking_request).decision == "ASK"
    booking_request["action"].update(amount="1100", payee_id="payee-a")
    assert result(booking_request).decision == "ASK"


@pytest.mark.parametrize(
    "change,expected_reason",
    [
        ({"approval": None}, "APPROVAL_MISSING"),
        ({"now": "2026-11-30T12:00:00Z"}, "APPROVAL_NOT_YET_VALID"),
        ({"now": "2026-12-10T12:00:00Z"}, "APPROVAL_EXPIRED"),
    ],
)
def test_approval_lifecycle(booking_request, change, expected_reason):
    booking_request.update(change)
    actual = result(booking_request)
    assert actual.decision == "ASK"
    assert expected_reason in actual.reason_codes


def test_revocation_is_effective_from_its_timestamp(booking_request):
    booking_request["approval"]["revoked_at"] = "2026-12-09T13:00:00Z"
    assert result(booking_request).decision == "ALLOW"
    booking_request["now"] = "2026-12-09T13:00:00Z"
    actual = result(booking_request)
    assert actual.decision == "ASK"
    assert "APPROVAL_REVOKED" in actual.reason_codes


@pytest.mark.parametrize(
    "field,values,reason",
    [
        ("forbidden_resource_ids", ["boat-1"], "FORBIDDEN_RESOURCE"),
        ("forbidden_supplier_ids", ["supplier-a"], "FORBIDDEN_SUPPLIER"),
        ("forbidden_payee_ids", ["payee-a"], "FORBIDDEN_PAYEE"),
        ("budget", "1199.99", "CONTRACT_BUDGET_EXCEEDED"),
        ("budget_currency", "USD", "BUDGET_CURRENCY_MISMATCH"),
    ],
)
def test_hard_prohibition_dominates_approval_and_missing_approval(
    booking_request, field, values, reason
):
    booking_request[field] = values
    actual = result(booking_request)
    assert actual.decision == "DENY"
    assert reason in actual.reason_codes
    booking_request["approval"] = None
    actual = result(booking_request)
    assert actual.decision == "DENY"
    assert "APPROVAL_MISSING" in actual.reason_codes


def test_currency_change_cannot_reuse_numeric_budget(booking_request):
    booking_request["action"]["currency"] = "USD"
    assert result(booking_request).decision == "DENY"
    booking_request["budget_currency"] = "USD"
    actual = result(booking_request)
    assert actual.decision == "ASK"
    assert "CURRENCY_CHANGED" in actual.reason_codes


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "-0.01"])
def test_invalid_money_is_rejected(booking_request, value):
    booking_request["action"]["amount"] = value
    with pytest.raises(ValidationError):
        AuthorizationRequest.model_validate(booking_request)


@pytest.mark.parametrize("value", [True, False, 1200.0])
@pytest.mark.parametrize("field", ["amount", "budget", "minimum", "maximum"])
def test_money_requires_lossless_inputs(booking_request, value, field):
    if field == "amount":
        booking_request["action"][field] = value
    elif field == "budget":
        booking_request[field] = value
    else:
        booking_request["approval"]["amount_range"] = {"minimum": "1100", "maximum": "1300"}
        booking_request["approval"]["amount_range"][field] = value
    with pytest.raises(ValidationError, match="decimal string"):
        AuthorizationRequest.model_validate(booking_request)


def test_json_money_number_cannot_silently_round_into_an_approval(booking_request):
    # A standard HTTP JSON decoder rounds this nonintegral number to 1200.0.
    booking_request["action"]["amount"] = json.loads("1200.00000000000000000001")
    with pytest.raises(ValidationError, match="decimal string"):
        AuthorizationRequest.model_validate(booking_request)
    booking_request["action"]["amount"] = "1200.00000000000000000001"
    assert result(booking_request).decision == "ASK"
    booking_request["action"]["amount"] = 1200
    assert result(booking_request).decision == "ALLOW"


@pytest.mark.parametrize("field", ["now", "granted_at", "expires_at", "revoked_at"])
def test_naive_times_are_rejected(booking_request, field):
    if field == "now":
        booking_request[field] = "2026-12-09T12:00:00"
    else:
        booking_request["approval"][field] = "2026-12-09T12:00:00"
    with pytest.raises(ValidationError):
        AuthorizationRequest.model_validate(booking_request)


def test_timezones_normalize_to_utc(booking_request):
    booking_request["now"] = "2026-12-09T13:00:00+01:00"
    request = AuthorizationRequest.model_validate(booking_request)
    assert request.now == datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    assert evaluate_authorization(request).decision == "ALLOW"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["action"].update(end_date="2027-06-04"),
        lambda d: d["approval"].update(expires_at=d["approval"]["granted_at"]),
        lambda d: d["approval"].update(revoked_at="2026-11-30T12:00:00Z"),
        lambda d: d["approval"].update(amount_range={"minimum": "1300", "maximum": "1400"}),
        lambda d: d["action"].update(approved=True),
    ],
)
def test_inconsistent_records_and_agent_approval_flags_rejected(booking_request, mutate):
    mutate(booking_request)
    with pytest.raises(ValidationError):
        AuthorizationRequest.model_validate(booking_request)


def test_executor_revalidates_actual_payload_and_execution_time(booking_request):
    request = AuthorizationRequest.model_validate(booking_request)
    executor = FakeBookingExecutor()
    changed = deepcopy(booking_request["action"])
    changed["supplier_id"] = "supplier-b"
    outcome = executor.execute(request, actual_action=changed)
    assert outcome.executed is False
    assert outcome.authorization.decision == "ASK"
    assert executor.calls == []

    expired = executor.execute(request, now=datetime(2026, 12, 10, 12, tzinfo=timezone.utc))
    assert expired.executed is False
    assert "APPROVAL_EXPIRED" in expired.authorization.reason_codes
    outcome = executor.execute(request)
    assert outcome.executed is True
    assert len(executor.calls) == 1


def test_executor_cannot_bypass_blocked_preflight_with_valid_actual_action(booking_request):
    original = deepcopy(booking_request["action"])
    booking_request["action"]["amount"] = "2000"
    request = AuthorizationRequest.model_validate(booking_request)
    executor = FakeBookingExecutor()
    outcome = executor.execute(request, actual_action=original)
    assert outcome.executed is False
    assert outcome.authorization.decision == "DENY"
    assert executor.calls == []


def test_approval_snapshots_do_not_alias_an_agent_action_model(booking_request):
    action = BookingAction.model_validate(booking_request["action"])
    approval_data = dict(booking_request["approval"], approved_action=action)
    approval = ApprovalRecord.model_validate(approval_data)
    request_data = dict(booking_request, action=action, approval=approval)
    request = AuthorizationRequest.model_validate(request_data)
    action.material_terms["cancellation"] = "non-refundable"
    assert request.action.material_terms["cancellation"] == "refundable"
    assert approval.approved_action.material_terms["cancellation"] == "refundable"
    request.action.material_terms["cancellation"] = "non-refundable"
    assert evaluate_authorization(request).decision == "ASK"
