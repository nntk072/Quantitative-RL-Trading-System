"""Contracts for execution schedules, bracket lifecycle and portfolio margin."""

import math
from typing import Any, cast

import pytest

from trading.orders.execution_algos import (
    OcoBracketState,
    iceberg_schedule,
    twap_schedule,
    vwap_schedule,
)
from trading.portfolio.allocator import (
    PositionMarginSpec,
    StrategyVolatilityProfile,
    allocate_risk_parity,
    evaluate_cross_margin,
)


def test_execution_schedules_preserve_quantity_and_release_times() -> None:
    twap = twap_schedule(10, 3, start_ns=20, interval_ns=5)
    assert [s.release_time_ns for s in twap] == [20, 25, 30]
    assert sum(s.quantity for s in twap) == 10
    vwap = vwap_schedule(12, [1, 0, 3], start_ns=20, interval_ns=5)
    assert [s.quantity for s in vwap] == [3, 0, 9]
    assert [s.index for s in vwap] == [0, 1, 2]
    iceberg = iceberg_schedule(10, 3, start_ns=7, min_slice_qty=2)
    assert [s.quantity for s in iceberg] == [3, 3, 4]
    assert [s.display_quantity for s in iceberg] == [3, 3, 3]
    assert all(s.release_time_ns == 7 for s in iceberg)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: twap_schedule(0, 1, start_ns=0, interval_ns=0), "total_qty"),
        (lambda: twap_schedule(1, 0, start_ns=0, interval_ns=0), "slices"),
        (lambda: twap_schedule(1, 1, start_ns=0, interval_ns=-1), "interval"),
        (lambda: vwap_schedule(1, [], start_ns=0, interval_ns=0), "non-empty"),
        (lambda: vwap_schedule(1, [1], start_ns=0, interval_ns=-1), "interval"),
        (lambda: vwap_schedule(1, [math.nan], start_ns=0, interval_ns=0), "entries"),
        (lambda: vwap_schedule(1, [0], start_ns=0, interval_ns=0), "positive sum"),
        (lambda: iceberg_schedule(1, 0), "display_qty"),
        (lambda: iceberg_schedule(1, 1, min_slice_qty=-1), "min_slice_qty"),
    ],
)
def test_invalid_schedule_is_rejected(call, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize(
    "trigger, status",
    [("trigger_stop", "stop_filled"), ("trigger_target", "target_filled"), ("cancel", "canceled")],
)
def test_bracket_terminal_state_cancels_both_legs(trigger: str, status: str) -> None:
    bracket = OcoBracketState(100, 90, 110, 1)
    getattr(bracket, trigger)()
    assert bracket.status == status
    assert not bracket.stop_active and not bracket.target_active
    with pytest.raises(RuntimeError, match="cannot trigger"):
        bracket.trigger_stop()
    with pytest.raises(RuntimeError, match="cannot trigger"):
        bracket.trigger_target()
    bracket.cancel()
    assert bracket.status == status


def test_bracket_validates_direction_and_price_order() -> None:
    assert OcoBracketState(100, 110, 90, -1).status == "open"
    with pytest.raises(ValueError, match="direction"):
        OcoBracketState(100, 90, 110, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="long OCO"):
        OcoBracketState(100, 110, 90, 1)
    with pytest.raises(ValueError, match="short OCO"):
        OcoBracketState(100, 90, 110, -1)


def test_risk_allocation_penalizes_correlated_sleeve_and_respects_caps() -> None:
    profiles = [
        StrategyVolatilityProfile("a", "A", 0.1, max_weight=0.4),
        StrategyVolatilityProfile("b", "B", 0.2),
        StrategyVolatilityProfile("c", "C", 0.2),
    ]
    weights = allocate_risk_parity(profiles, correlation_matrix={("a", "b"): 0.8})
    assert weights["a"] == pytest.approx(0.4)
    assert weights["b"] < weights["c"]
    assert sum(weights.values()) <= 1
    with pytest.raises(ValueError, match="invalid correlation"):
        allocate_risk_parity(profiles, correlation_matrix={("a", "b"): 1.1})
    with pytest.raises(ValueError, match="unique"):
        allocate_risk_parity([profiles[0], profiles[0]])
    with pytest.raises(ValueError, match="non-empty"):
        allocate_risk_parity([])


def test_cross_margin_financing_can_trigger_liquidation() -> None:
    position = PositionMarginSpec("A", 1000, 0.1, 0.05, 0.01)
    report = evaluate_cross_margin(65, [position], overnight_days=2)
    assert report.equity_usd == 45
    assert report.free_margin_usd == -55
    assert report.financing_cost_usd == 20
    assert report.margin_ratio == pytest.approx(0.9)
    assert report.liquidation_triggered
    assert math.isinf(evaluate_cross_margin(100, []).margin_ratio)
    with pytest.raises(ValueError, match="overnight_days"):
        evaluate_cross_margin(100, [], overnight_days=-1)


@pytest.mark.parametrize(
    "args, message",
    [
        (("", "A", 0.1), "strategy_id"),
        (("a", "", 0.1), "symbol"),
        (("a", "A", 0), "annualized_vol"),
        (("a", "A", 0.1, 0), "target_risk_budget"),
        (("a", "A", 0.1, 1, 0), "max_weight"),
    ],
)
def test_strategy_profile_rejects_invalid_risk_inputs(args: tuple[Any, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StrategyVolatilityProfile(*args)


def test_futures_lot_mapping_rejects_incomplete_evidence() -> None:
    from dataclasses import replace

    from trading.risk import FuturesLotMapping

    mapping = FuturesLotMapping(
        mapping_id="map",
        revision="1",
        source_reference="fixture",
        source_sha256="a" * 64,
        instrument_master_sha256="b" * 64,
        instrument_id="SYN",
        effective_from_ns=10,
        effective_until_ns=20,
        policy_id="policy",
        contracts_per_lot_num=1,
        contracts_per_lot_den=1,
        adverse_execution_ticks=0,
    )
    for changes, message in [
        ({"mapping_id": ""}, "mapping_id"),
        ({"source_sha256": "INVALID"}, "SHA-256"),
        ({"effective_from_ns": -1}, "nonnegative"),
        ({"effective_until_ns": 10}, "after"),
        ({"contracts_per_lot_den": 0}, "positive"),
        ({"adverse_execution_ticks": -1}, "nonnegative"),
    ]:
        with pytest.raises(ValueError, match=message):
            replace(mapping, **cast(Any, changes))
