"""Sized entry through the native environment step: lots come from the policy at the next quote.

The expected lots are the policy sizing function applied to the next bar's executable ask (for a
long) at the configured tick and cost units. An entry the policy cannot afford is refused and
changes nothing.
"""

from __future__ import annotations

import math

import pytest

qrl_native = pytest.importorskip("qrl_native")

from tests.unit.native_environment.env_differential_cases import build_cases  # noqa: E402
from tests.unit.native_environment.test_native_binding_differential import _make  # noqa: E402

CASE = next(case for case in build_cases() if case["name"] == "eod_ratchet_floor")
EXECUTION = CASE["spec"]["execution"]
TICK = float(CASE["spec"]["tick_size_price"])
STARTING_DOLLARS = EXECUTION["starting_cash_cents"] / 10_000.0


def _policy(mode: str, fixed: float = 1_000.0) -> dict[str, float | str]:
    return {
        "mode": mode,
        "fixed_risk_usd": fixed,
        "risk_band_max_usd": 0.0,
        "risk_frac_low": 0.0,
        "risk_frac_high": 1.0,
        "max_loss_per_trade_usd": 1e9,
        "guardrail_per_trade_limit_usd": 1e9,
    }


def _next_ask_ticks(side: str) -> int:
    bar = CASE["bars"][1]
    spread = bar.get("spread_ticks")
    spread = EXECUTION["default_spread_ticks"] if spread is None else spread
    return int(bar["open"]) + (int(spread) if side == "buy" else 0)


@pytest.mark.parametrize(
    ("mode", "risk_input"), [("dynamic", 0.05), ("dynamic", 0.1), ("dynamic", 0.2), ("fixed", 0.0)]
)
def test_sized_entry_lots_match_the_policy_sizing_at_the_next_quote(
    mode: str, risk_input: float
) -> None:
    stop = 79_603
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.set_risk_policy(_policy(mode))
    transition = env.step(
        {
            "kind": "enter_sized",
            "side": "buy",
            "risk_input": risk_input,
            "stop_ticks": stop,
            "target_ticks": 80_403,
        }
    )
    accepted = [entry for entry in transition["ledger_delta"] if entry["kind"] == "accepted"]
    assert len(accepted) == 1
    got = accepted[0]["lots"]

    cents_per_tick = EXECUTION["cents_per_tick_per_lot"]
    point_value = (cents_per_tick / 10_000.0) / TICK
    expected = qrl_native.size_entry_for_policy(
        mode,
        risk_input,
        STARTING_DOLLARS,
        1_000.0,
        0.0,
        0.0,
        1.0,
        1e9,
        1e9,
        _next_ask_ticks("buy") * TICK,
        stop * TICK,
        1.0,
        EXECUTION["protective_slippage_ticks"] * TICK,
        EXECUTION["commission_cents_per_lot"] / 10_000.0,
        point_value,
        float(EXECUTION["lot_rule"]["min_lots"]),
        float(EXECUTION["lot_rule"]["max_lots"]),
        float(EXECUTION["lot_rule"]["step_lots"]),
    )
    assert math.isclose(got, expected, rel_tol=0.0, abs_tol=0.0), (mode, risk_input, got, expected)
    assert got >= 1


def test_an_entry_the_policy_cannot_afford_enters_nothing_and_changes_nothing() -> None:
    # Zero lots: production refuses the entry (`risk_capacity`) with no order, so the bar is held.
    env = _make(CASE)
    env.reset(CASE["seed"])
    env.set_risk_policy(_policy("dynamic"))
    before = env.step({"kind": "hold"})["equity_cents"]
    env.step(
        {
            "kind": "enter_sized",
            "side": "buy",
            "risk_input": 1e-6,
            "stop_ticks": 79_603,
            "target_ticks": 80_403,
        }
    )
    after = env.step({"kind": "hold"})["equity_cents"]
    assert after == before
    assert env.position_lots == 0


def test_a_sized_entry_without_a_policy_is_refused() -> None:
    env = _make(CASE)
    env.reset(CASE["seed"])
    with pytest.raises(ValueError, match="needs a risk policy"):
        env.step(
            {
                "kind": "enter_sized",
                "side": "buy",
                "risk_input": 0.1,
                "stop_ticks": 79_603,
                "target_ticks": 80_403,
            }
        )
