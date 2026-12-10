"""Fixed-action tape: the native sized entry matches the Python reference, equity by equity.

The Python side computes its own lots with the pure Python sizing and the reference's own equity
and next-bar quote. It then runs the reference with those explicit lots. The native environment
runs the same tape with ``enter_sized``. Each step's equity, breach and reward must agree.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

qrl_native = pytest.importorskip("qrl_native")

from tests.unit.native_environment.env_differential_cases import build_cases  # noqa: E402
from tests.unit.native_environment.reference_env_oracle import ReferenceEnvironment  # noqa: E402
from tests.unit.native_environment.test_native_binding_differential import _make  # noqa: E402
from trading.risk.execution_reserve import modeled_execution_reserve_usd  # noqa: E402
from trading.risk.sizing import compute_lots_with_execution_reserve  # noqa: E402

CASE = next(case for case in build_cases() if case["name"] == "eod_ratchet_floor")
EXECUTION = CASE["spec"]["execution"]
TICK = float(CASE["spec"]["tick_size_price"])
POINT_VALUE = (EXECUTION["cents_per_tick_per_lot"] / 10_000.0) / TICK
COMMISSION = EXECUTION["commission_cents_per_lot"] / 10_000.0
SLIPPAGE = EXECUTION["protective_slippage_ticks"] * TICK
RISK_FRAC = 0.1
STOP = 79_603
TARGET = 80_403


def _python_lots(reference: ReferenceEnvironment) -> float:
    """Python sizing of the entry the reference would take now, at its next-bar ask."""
    nxt = reference.current + 1
    bar = CASE["bars"][nxt]
    spread = bar.get("spread_ticks")
    spread = EXECUTION["default_spread_ticks"] if spread is None else spread
    entry = (int(bar["open"]) + int(spread)) * TICK
    stop_price = STOP * TICK
    equity_dollars = reference.equity / 10_000.0
    budget = min(max(0.0, equity_dollars * RISK_FRAC), 1e9, 1e9)
    reserve = modeled_execution_reserve_usd(
        lots=1.0,
        slippage_points=SLIPPAGE,
        commission_per_lot=COMMISSION,
        contract_size=1.0,
        point_value=POINT_VALUE,
    )
    return compute_lots_with_execution_reserve(
        total_risk_budget_usd=budget,
        equity=equity_dollars,
        risk_frac=RISK_FRAC,
        entry_price=entry,
        sl_price=stop_price,
        contract_size=1.0,
        execution_reserve_per_lot=reserve,
        min_lot=float(EXECUTION["lot_rule"]["min_lots"]),
        max_lot=float(EXECUTION["lot_rule"]["max_lots"]),
        point_value=POINT_VALUE,
        lot_step=float(EXECUTION["lot_rule"]["step_lots"]),
    )


def test_sized_entry_tape_matches_the_python_reference_step_by_step() -> None:
    tape: list[dict[str, Any]] = [
        {
            "kind": "enter_sized",
            "side": "buy",
            "risk_input": RISK_FRAC,
            "stop_ticks": STOP,
            "target_ticks": TARGET,
        }
    ]
    tape += [{"kind": "hold"}] * 14

    reference = ReferenceEnvironment(CASE)
    reference.observation()
    native = _make(CASE)
    native.reset(CASE["seed"])
    native.set_risk_policy(
        {
            "mode": "dynamic",
            "fixed_risk_usd": 0.0,
            "risk_band_max_usd": 0.0,
            "risk_frac_low": 0.0,
            "risk_frac_high": 1.0,
            "max_loss_per_trade_usd": 1e9,
            "guardrail_per_trade_limit_usd": 1e9,
        }
    )
    compared = 0
    equities: list[int] = []
    for action in tape:
        explicit = action
        if action["kind"] == "enter_sized":
            lots = _python_lots(reference)
            assert lots >= 1.0, lots
            explicit = {
                "kind": "enter",
                "side": "buy",
                "lots": int(lots),
                "stop_ticks": STOP,
                "target_ticks": TARGET,
            }
        want = reference.step(explicit)
        got = native.step(action)
        assert got["equity_cents"] == want["equity_cents"], (
            compared,
            got["equity_cents"],
            want["equity_cents"],
        )
        assert (got["breach"] or None) == (want["breach"] or None), compared
        assert math.isclose(got["reward"], want["reward"], rel_tol=1e-9, abs_tol=1e-12), compared
        equities.append(got["equity_cents"])
        compared += 1
    assert compared == len(tape)
    # The tape must trade: equity moves after the sized entry, so the check is not vacuous.
    assert len(set(equities)) > 1
