"""Focused risk-gate tests for synthetic CFD account state."""

from decimal import Decimal

from live.contract.risk_gate import RiskGate, RiskLimits
from trading.account import (
    AutomationPermission,
    CfdAccountView,
    CfdFirmPolicyProfile,
    CfdPolicyState,
    cfd_loss_floors,
)


def _policy(**updates: object) -> CfdFirmPolicyProfile:
    values: dict[str, object] = dict(
        policy_id="synthetic-v1",
        firm_id="synthetic",
        version=1,
        state=CfdPolicyState.APPROVED,
        program_id="test",
        jurisdiction="test",
        platform="test",
        source_url="https://example.test/terms",
        source_sha256="a" * 64,
        reviewed_at_ns=1,
        effective_from_ns=1,
        review_due_ns=10**18,
        daily_loss_fraction=Decimal("0.05"),
        maximum_loss_fraction=Decimal("0.10"),
        daily_loss_basis="equity",
        maximum_loss_basis="balance",
        daily_reset_timezone="UTC",
        daily_reset_time="00:00",
        automation_permission=AutomationPermission.ALLOWED,
    )
    values.update(updates)
    return CfdFirmPolicyProfile(**values)  # type: ignore[arg-type]


def _state(**updates: object) -> CfdAccountView:
    values: dict[str, object] = dict(
        account_id="synthetic-account",
        policy_id="synthetic-v1",
        observed_at_ns=100,
        state_cursor=7,
        balance_cents=100_000,
        equity_cents=100_000,
        daily_reset_session_id="1970-01-01",
        daily_balance_anchor_cents=100_000,
        daily_equity_anchor_cents=100_000,
        maximum_balance_anchor_cents=100_000,
        maximum_equity_anchor_cents=100_000,
    )
    values.update(updates)
    return CfdAccountView(**values)  # type: ignore[arg-type]


def _refusal_reason(gate: RiskGate, now_ns: int, state: CfdAccountView | None) -> str:
    refusal = gate._cfd_refusal(now_ns, state)
    assert refusal is not None
    return refusal.reason


def test_cfd_loss_floors_use_separate_exact_cent_anchors() -> None:
    assert cfd_loss_floors(
        _policy(),
        _state(
            daily_balance_anchor_cents=100_001,
            daily_equity_anchor_cents=100_001,
            maximum_balance_anchor_cents=90_003,
            maximum_equity_anchor_cents=90_003,
        ),
    ) == (95_001, 81_003)


def test_cfd_loss_floors_use_declared_balance_or_equity_basis() -> None:
    policy = _policy(daily_loss_basis="balance_or_equity", maximum_loss_basis="equity")
    state = _state(
        daily_balance_anchor_cents=100_000,
        daily_equity_anchor_cents=90_000,
        maximum_balance_anchor_cents=100_000,
        maximum_equity_anchor_cents=90_000,
    )

    assert cfd_loss_floors(policy, state) == (95_000, 81_000)


def test_cfd_loss_floors_reject_a_daily_anchor_from_a_prior_reset_session() -> None:
    state = _state(observed_at_ns=86_400_000_000_000)

    try:
        cfd_loss_floors(_policy(), state)
    except ValueError as exc:
        assert "different firm reset session" in str(exc)
    else:
        raise AssertionError("stale daily anchor must fail closed")


def test_cfd_daily_anchor_session_uses_the_configured_reset_time() -> None:
    state = _state(observed_at_ns=144_000_000_000_000)

    assert cfd_loss_floors(_policy(daily_reset_time="17:00"), state) == (95_000, 90_000)


def test_cfd_risk_gate_allows_equity_at_floor_and_latches_below() -> None:
    gate = RiskGate(RiskLimits(1, 1, 100, 100, 1, 10), cfd_policy=_policy())
    assert gate._cfd_refusal(200, _state(equity_cents=95_000)) is None
    gate._cfd_refusal(200, _state(equity_cents=94_999))
    assert gate.breached


def test_cfd_risk_gate_fails_closed_for_missing_expired_or_mismatched_evidence() -> None:
    gate = RiskGate(RiskLimits(1, 1, 100, 100, 1, 10), cfd_policy=_policy())
    assert _refusal_reason(gate, 200, None) == "cfd_account_state_missing"
    assert _refusal_reason(gate, 200, _state(policy_id="other")) == "cfd_policy_mismatch"
    assert _refusal_reason(gate, 10**18, _state()) == "cfd_policy_not_effective"
    assert _refusal_reason(gate, 6_000_000_200, _state()) == "cfd_account_state_stale"


def test_cfd_state_latches_survive_session_reset() -> None:
    gate = RiskGate(RiskLimits(1, 1, 100, 100, 1, 10), cfd_policy=_policy())
    gate._cfd_refusal(200, _state(maximum_breach_latched=True))
    gate.start_session()
    assert gate._account_breached
