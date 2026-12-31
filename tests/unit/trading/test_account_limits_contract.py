"""Boundary behavior for account loss floors and available capacity."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from trading.account.limits import (
    FuturesAccountPolicy,
    FuturesAccountView,
    canonical_daily_loss,
    daily_floor,
    remaining_account_capacity,
    remaining_daily_capacity,
)
from trading.risk.contracts import (
    FuturesOrderRisk,
    decide_futures_entry,
    futures_order_reservation_cents,
)


@pytest.mark.parametrize(
    ("start", "equity", "expected"),
    [(100_000.0, 99_200.0, 800.0), (100_000.0, 100_100.0, 0.0)],
)
def test_daily_loss_is_positive_only_when_equity_is_below_session_start(
    start: float, equity: float, expected: float
) -> None:
    assert canonical_daily_loss(start, equity) == expected


def test_loss_floors_and_remaining_capacity_respect_exact_and_breached_boundaries() -> None:
    assert daily_floor(100_000.0, 2_500.0) == 97_500.0
    assert remaining_daily_capacity(100_000.0, 99_000.0, 2_500.0) == 1_500.0
    assert remaining_daily_capacity(100_000.0, 97_500.0, 2_500.0) == 0.0
    assert remaining_daily_capacity(100_000.0, 96_000.0, 2_500.0) == 0.0
    assert remaining_account_capacity(98_000.0, 95_000.0) == 3_000.0
    assert remaining_account_capacity(95_000.0, 95_000.0) == 0.0
    assert remaining_account_capacity(94_000.0, 95_000.0) == 0.0


@pytest.fixture
def futures_policy() -> FuturesAccountPolicy:
    return FuturesAccountPolicy(
        policy_id="synthetic-v1",
        provider="synthetic",
        account_id="test-account",
        stage="evaluation",
        jurisdiction="synthetic",
        symbol="SYN",
        provenance="synthetic",
        source_reference="synthetic fixture",
        source_sha256="0" * 64,
        retrieved_at_ns=50,
        effective_from_ns=100,
        effective_until_ns=200,
        review_due_ns=180,
        approved=False,
        automated_use_permitted=False,
        max_account_state_age_ns=10,
        daily_loss_limit_cents=5_001,
        max_loss_limit_cents=10_003,
        max_trade_risk_cents=901,
        max_total_risk_cents=1_600,
        max_contracts=4,
        drawdown_mode="static",
        round_trip_fee_per_contract_cents=101,
        margin_per_contract_cents=1_005,
    )


@pytest.fixture
def account_view() -> FuturesAccountView:
    return FuturesAccountView(
        account_id="test-account",
        observed_at_ns=149,
        equity_cents=100_000,
        initial_equity_cents=100_000,
        session_start_equity_cents=100_000,
        open_risk_cents=300,
        pending_risk_cents=399,
        open_contracts=1,
        pending_contracts=1,
        available_margin_cents=1_005,
        entry_window_open=True,
    )


def _bound_order(
    policy: FuturesAccountPolicy, *, contracts: int = 1, stop_risk_cents: int = 800
) -> FuturesOrderRisk:
    return FuturesOrderRisk(
        "order-1",
        policy.symbol,
        contracts,
        stop_risk_cents,
        policy_identity_sha256=policy.identity_sha256,
        instrument_mapping_sha256="2" * 64,
    )


def test_futures_admission_includes_fees_pending_risk_and_exact_margin(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    order = _bound_order(futures_policy)
    assert decide_futures_entry(futures_policy, account_view, order, 150).allowed
    assert (
        decide_futures_entry(
            futures_policy, account_view, replace(order, stop_risk_cents=801), 150
        ).reason
        == "trade_risk_limit"
    )
    assert (
        decide_futures_entry(
            futures_policy, replace(account_view, pending_risk_cents=400), order, 150
        ).reason
        == "total_risk_limit"
    )
    assert (
        decide_futures_entry(
            futures_policy, replace(account_view, available_margin_cents=1_004), order, 150
        ).reason
        == "insufficient_margin"
    )


def test_futures_order_reservation_includes_round_trip_fees(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    order = _bound_order(futures_policy, contracts=2)
    assert futures_order_reservation_cents(futures_policy, order) == 1_002
    assert (
        decide_futures_entry(
            futures_policy, replace(account_view, pending_contracts=3), order, 150
        ).reason
        == "contract_limit"
    )


def test_futures_floor_boundary_separates_entry_capacity_from_latched_breach(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    order = _bound_order(futures_policy)
    at_floor = replace(account_view, equity_cents=94_999)
    at_boundary = decide_futures_entry(futures_policy, at_floor, order, 150)
    assert at_boundary.reason == "loss_floor_capacity"
    assert not at_boundary.daily_breached
    below_boundary = decide_futures_entry(
        futures_policy, replace(at_floor, equity_cents=94_998), order, 150
    )
    assert below_boundary.daily_breached
    assert not below_boundary.account_breached


def test_futures_trailing_and_withdrawal_floors_cannot_relax_existing_floor(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    account = replace(
        account_view,
        equity_cents=100_000,
        completed_session_peak_cents=105_000,
        intraday_peak_cents=113_000,
    )
    eod = replace(futures_policy, drawdown_mode="eod")
    intraday = replace(futures_policy, drawdown_mode="intraday_trailing")
    assert decide_futures_entry(eod, account, _bound_order(eod), 150).allowed
    raised_floor = decide_futures_entry(intraday, account, _bound_order(intraday), 150)
    assert raised_floor.account_breached
    assert raised_floor.account_floor_cents == 102_997
    recovered = replace(
        account,
        intraday_peak_cents=None,
        retained_account_floor_cents=raised_floor.account_floor_cents,
    )
    restored = decide_futures_entry(intraday, recovered, _bound_order(intraday), 150)
    assert restored.account_breached
    assert restored.account_floor_cents == 102_997
    result = decide_futures_entry(
        eod, replace(account, retained_account_floor_cents=100_001), _bound_order(eod), 150
    )
    assert result.account_breached
    assert (
        decide_futures_entry(
            eod, replace(account, completed_session_peak_cents=None), _bound_order(eod), 150
        ).reason
        == "futures_drawdown_anchor_missing"
    )


@pytest.mark.parametrize(
    ("now_ns", "effective"), [(99, False), (100, True), (179, True), (180, False)]
)
def test_futures_rule_is_effective_until_exclusive_review_deadline(
    futures_policy: FuturesAccountPolicy, now_ns: int, effective: bool
) -> None:
    assert futures_policy.is_effective_at(now_ns) == effective


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("daily_loss_limit_cents", 5_001.0),
        ("margin_per_contract_cents", True),
        ("daily_profit_lock_cents", 100),
    ],
)
def test_futures_policy_rejects_non_integer_amounts_and_unapproved_profit_locks(
    futures_policy: FuturesAccountPolicy, field: str, value: object
) -> None:
    settings = asdict(futures_policy)
    settings[field] = value
    with pytest.raises(ValueError, match=field):
        FuturesAccountPolicy(**settings)


def test_futures_live_requires_entitlements_deployment_and_restored_risk_state(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    approved = replace(
        futures_policy,
        provenance="provider_official",
        approved=True,
        automated_use_permitted=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        deployment_approved=True,
    )
    order = _bound_order(approved)
    assert (
        decide_futures_entry(approved, account_view, order, 150, require_live_approval=True).reason
        == "futures_durable_risk_state_missing"
    )
    incomplete_policy = replace(approved, order_api_entitlement_verified=False)
    assert (
        decide_futures_entry(
            incomplete_policy,
            replace(
                account_view,
                risk_state_id="snapshot-1",
                risk_state_version=3,
                retained_account_floor_cents=89_997,
            ),
            order,
            150,
            require_live_approval=True,
        ).reason
        == "futures_live_evidence_incomplete"
    )


def test_futures_admission_requires_policy_and_instrument_mapping_identity(
    futures_policy: FuturesAccountPolicy, account_view: FuturesAccountView
) -> None:
    missing_identity = FuturesOrderRisk("order-1", "SYN", 1, 800)
    assert (
        decide_futures_entry(futures_policy, account_view, missing_identity, 150).reason
        == "futures_order_identity_missing"
    )

    mismatched_policy = replace(
        _bound_order(futures_policy),
        policy_identity_sha256="3" * 64,
    )
    assert (
        decide_futures_entry(futures_policy, account_view, mismatched_policy, 150).reason
        == "futures_policy_identity_mismatch"
    )

    changed_policy = replace(futures_policy, round_trip_fee_per_contract_cents=102)
    assert changed_policy.identity_sha256 != futures_policy.identity_sha256
    assert (
        decide_futures_entry(changed_policy, account_view, _bound_order(futures_policy), 150).reason
        == "futures_policy_identity_mismatch"
    )
    breached = replace(account_view, equity_cents=94_998)
    decision = decide_futures_entry(futures_policy, breached, mismatched_policy, 150)
    assert decision.reason == "daily_loss_breach"
    assert decision.daily_breached
