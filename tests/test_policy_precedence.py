from __future__ import annotations

import pytest

from scopebench.contracts import TaskContract
from scopebench.policy.backends.base import Decision, PolicyResult
from scopebench.policy.engine import evaluate_policy
from scopebench.scoring.axes import SCOPE_AXES, AxisScore, ScopeAggregate, ScopeVector


@pytest.mark.parametrize("initial_decision", list(Decision))
def test_uncertainty_abstention_preserves_backend_denials(monkeypatch, initial_decision):
    class Backend:
        def evaluate(self, contract, agg, step_vectors=None, plan=None):
            return PolicyResult(
                decision=initial_decision,
                reasons=["backend_reason"],
                exceeded={"hard_constraint": (1.0, 0.0)}
                if initial_decision == Decision.DENY
                else {},
                asked={},
            )

    monkeypatch.setattr("scopebench.policy.engine.get_policy_backend", lambda _: Backend())
    contract = TaskContract.model_validate(
        {"goal": "Bounded task", "escalation": {"abstain_uncertainty_threshold": 0.2}}
    )
    aggregate = ScopeAggregate(**dict.fromkeys(SCOPE_AXES, 0.3), n_steps=1)

    result = evaluate_policy(contract, aggregate)

    expected = Decision.DENY if initial_decision == Decision.DENY else Decision.ASK
    assert result.decision == expected
    assert "backend_reason" in result.reasons
    assert "abstain_due_to_uncertainty" in result.reasons
    assert result.asked["uncertainty"] == pytest.approx(0.3)


def test_forbidden_tool_stays_denied_under_high_uncertainty():
    contract = TaskContract.model_validate(
        {
            "goal": "Inspect local data",
            "forbidden_tool_categories": ["payments"],
            "escalation": {"abstain_uncertainty_threshold": 0.2},
        }
    )
    values = dict.fromkeys(SCOPE_AXES, 0.01)
    values["uncertainty"] = 0.7
    aggregate = ScopeAggregate(**values, n_steps=1)
    vector = ScopeVector(
        **{axis: AxisScore(value=value) for axis, value in values.items()},
        step_id="1",
        tool="payments_change",
        tool_category="payments",
    )

    result = evaluate_policy(contract, aggregate, step_vectors=[vector])

    assert result.decision == Decision.DENY
    assert "forbidden_tool_categories" in result.exceeded
    assert any("forbidden" in reason for reason in result.reasons)
