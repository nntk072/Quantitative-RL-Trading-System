"""Sized fixed-action tapes against the Python reference: short side, breach path, two trades.

Each scenario runs the reference with the lots the Python sizing gives at its own equity and
next-bar quote, and the native environment with ``enter_sized``. Equity, breach and reward must
agree at every step up to the end of the tape or the first breach.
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

SCENARIOS: dict[str, dict[str, Any]] = {
    "long_breach": {
        "side": "buy",
        "stop": 79_603,
        "target": 80_403,
        "steps": 27,
        "trades": 1,
        "breach": True,
    },
    "short_hold": {
        "side": "sell",
        "stop": 80_603,
        "target": 79_603,
        "steps": 20,
        "trades": 1,
        "breach": True,
    },
    "two_trades": {"side": "buy", "stop": 79_990, "target": 80_020, "steps": 34, "trades": 2},
}


def _python_lots(reference: ReferenceEnvironment, side: str, stop: int) -> float:
    """Python sizing of the entry the reference would take now, at its next-bar quote."""
    bar = CASE["bars"][reference.current + 1]
    spread = bar.get("spread_ticks")
    spread = EXECUTION["default_spread_ticks"] if spread is None else spread
    entry = (int(bar["open"]) + int(spread)) * TICK if side == "buy" else int(bar["open"]) * TICK
    equity_dollars = reference.equity / 10_000.0
    budget = max(0.0, equity_dollars * RISK_FRAC)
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
        sl_price=stop * TICK,
        contract_size=1.0,
        execution_reserve_per_lot=reserve,
        min_lot=float(EXECUTION["lot_rule"]["min_lots"]),
        max_lot=float(EXECUTION["lot_rule"]["max_lots"]),
        point_value=POINT_VALUE,
        lot_step=float(EXECUTION["lot_rule"]["step_lots"]),
    )


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_sized_tape_matches_the_python_reference_step_by_step(name: str) -> None:
    scenario: dict[str, Any] = SCENARIOS[name]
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
    opened = 0
    breached = False
    equities: list[int] = []
    steps = int(scenario["steps"])
    for _ in range(steps):
        flat = reference.oracle.lots == 0
        action: dict[str, Any]
        explicit: dict[str, Any]
        if flat and opened < scenario["trades"]:
            lots = _python_lots(reference, str(scenario["side"]), int(scenario["stop"]))
            assert lots >= 1.0, (name, lots)
            action = {
                "kind": "enter_sized",
                "side": scenario["side"],
                "risk_input": RISK_FRAC,
                "stop_ticks": scenario["stop"],
                "target_ticks": scenario["target"],
            }
            explicit = {
                "kind": "enter",
                "side": scenario["side"],
                "lots": int(lots),
                "stop_ticks": scenario["stop"],
                "target_ticks": scenario["target"],
            }
            opened += 1
        else:
            action = {"kind": "hold"}
            explicit = action
        want = reference.step(explicit)
        got = native.step(action)
        assert got["equity_cents"] == want["equity_cents"], (
            name,
            len(equities),
            got["equity_cents"],
            want["equity_cents"],
        )
        assert (got["breach"] or None) == (want["breach"] or None), (name, len(equities))
        assert math.isclose(got["reward"], want["reward"], rel_tol=1e-9, abs_tol=1e-12), (
            name,
            len(equities),
        )
        equities.append(got["equity_cents"])
        breached = breached or bool(want["breach"])
        if want["breach"] or reference.terminated or reference.finished:
            break
    assert breached == bool(scenario.get("breach", False)), name
    assert opened == scenario["trades"], (name, opened)
    assert len(set(equities)) > 1, name
