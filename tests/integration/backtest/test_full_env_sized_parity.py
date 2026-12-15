"""Full TradingEnv against the native sized entry, on the same bars, costs and lot rule.

The Python side is the full ``TradingEnv`` (trade-setup action, its own sizing, bar fills). The
native side is ``enter_sized`` on identical bars. On flat bars the equity paths must agree. A
price drift exposes a one-bar mark-timing difference between the two environments; that case is a
strict expected failure, recorded as a finding.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from decisioning.trade_setup import build_trade_setup_action_schema, trade_setup_candidate_id
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from simulation.environment.env import TradingEnv
from tests.integration.backtest.test_market_entry_fill_event_parity import (
    _market_action,
    _SwingGeometryStrategy,
)
from trading.execution import CostModel

qrl_native = pytest.importorskip("qrl_native")

from tests.unit.native_environment.env_differential_cases import _bars, _case, _spec  # noqa: E402
from tests.unit.native_environment.test_native_binding_differential import _make  # noqa: E402

BARS = 8
RISK_RAW = 0.0  # risk coordinate 0 maps to the midpoint of the risk range
RISK_FRAC = 0.005 + 0.5 * (RISK_RAW + 1.0) * (0.02 - 0.005)
SL_PRICE = 19_990.0
TARGET_PRICE = 20_020.0


def _python_env(
    drift: float, stop: float = SL_PRICE, atr: float = 1.0
) -> tuple[TradingEnv, Any, np.ndarray[Any, Any]]:
    index = pd.date_range("2025-01-06 14:30", periods=BARS, freq="1min", tz="UTC")
    close = 20_000.0 + drift * np.arange(BARS)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "spread": 0.0,
            "session_id": 0,
            "session": "ny",
        },
        index=index,
    )
    features = pd.DataFrame(
        0.0, index=index, columns=[name for _, name in trade_setup_candidate_feature_columns()]
    )
    features["atr_5"] = atr
    features["last_swing_low"] = stop
    features["last_swing_high"] = 20_010.0
    features.loc[index[1:], "entry_idea_fvg_retest_M1_long"] = 1.0
    features.loc[index[1:], "fvg_bull_active"] = 1.0
    features.loc[index[1:], "fvg_bull_retest_confirmed_at_time_ns"] = index[1].value
    features.loc[index[1:], "fvg_bull_retest_origin_time_ns"] = index[0].value
    schema = build_trade_setup_action_schema(has_sl_mode=True, has_entry_execution=True)
    action = _market_action(schema, trade_setup_candidate_id("fvg_retest", "M1", 1))
    action[schema.indices["risk"]] = RISK_RAW
    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        cost_model=CostModel(spread_points=0.0, point_size=0.25, commission_per_lot=3.5),
        tick_execution_required=False,
        randomized_fill_latency_ms=0.0,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS - 1,
        strategy=_SwingGeometryStrategy(),
        risk_frac_range=(0.005, 0.02),
        max_loss_per_trade_usd=1e9,
        min_lot=1.0,
        max_lot=10.0,
        lot_step=1.0,
    )
    env.reset(seed=7)
    env.step_idx = 1
    env._ny_pos = int(np.searchsorted(env._ny_indices, env.step_idx))
    return env, schema, action


def _native_env(drift: float) -> Any:
    spec = _spec(
        window=1,
        width=4,
        default_spread_ticks=0,
        protective_slippage_ticks=0,
        market_slippage_ticks=0,
    )
    base = _bars(1, BARS, 80_000)
    bars = []
    for index, bar in enumerate(base):
        close = int(80_000 + round(drift / 0.25) * index)
        bars.append(
            {
                **bar,
                "open": close,
                "high": close + 8,
                "low": close - 8,
                "close": close,
                "spread_ticks": 0,
            }
        )
    case = _case("full_env_probe", spec, bars, [], seed=7)
    env = _make(case)
    env.reset(7)
    env.set_risk_policy(
        {
            "mode": "dynamic",
            "fixed_risk_usd": 0.0,
            "risk_band_max_usd": 0.0,
            "risk_frac_low": 0.005,
            "risk_frac_high": 0.02,
            "max_loss_per_trade_usd": 1e9,
            "guardrail_per_trade_limit_usd": 1e9,
        }
    )
    return env


def _equity_paths(drift: float) -> tuple[list[float], list[float], float | None, float | None]:
    env, schema, action = _python_env(drift)
    py_path = []
    env.step(action)
    py_path.append(float(env.account.equity))
    py_lots = float(env.position.size) if env.position is not None else None
    for _ in range(BARS - 2):
        env.step(np.zeros(schema.width, dtype=np.float32))
        py_path.append(float(env.account.equity))

    native = _native_env(drift)
    out = native.step(
        {
            "kind": "enter_sized",
            "side": "buy",
            "risk_input": RISK_FRAC,
            "stop_ticks": int(round(SL_PRICE / 0.25)),
            "target_ticks": int(round(TARGET_PRICE / 0.25)),
        }
    )
    accepted = [entry for entry in out["ledger_delta"] if entry["kind"] == "accepted"]
    native_lots = float(accepted[0]["lots"]) if accepted else None
    nat_path = [out["equity_cents"] / 10_000.0]
    for _ in range(BARS - 2):
        out = native.step({"kind": "hold"})
        nat_path.append(out["equity_cents"] / 10_000.0)
    return py_path, nat_path, py_lots, native_lots


def test_full_env_and_native_sized_entry_agree_on_flat_bars() -> None:
    py_path, nat_path, py_lots, native_lots = _equity_paths(drift=0.0)
    assert py_lots is not None, "the full environment must accept the entry on this tape"
    assert py_lots == native_lots
    assert py_path == nat_path


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Documented difference (decision D8): under a falling price the full environment marks its equity "
        "one bar later than the native engine. The native convention is kept, because it is the one validated "
        "against the reference oracle; the TradingEnv lag is recorded, not adopted."
    ),
)
def test_full_env_and_native_agree_on_marks_under_a_falling_price() -> None:
    py_path, nat_path, py_lots, native_lots = _equity_paths(drift=-1.0)
    assert py_lots is not None
    assert py_lots == native_lots
    assert py_path == nat_path


def _refusal_diagnostics(stop: float, atr: float) -> tuple[dict[str, int], bool]:
    """Step the full environment once with a given stop and ATR; return its rejection counters."""
    env, schema, action = _python_env(drift=0.0, stop=stop, atr=atr)
    env.step(action)
    counters = {key: int(value) for key, value in env._entry_diag.items() if value}
    return counters, env.position is not None


def test_a_wide_stop_refusal_is_a_geometry_check_not_a_broker_check() -> None:
    """The full environment refuses a 50-point stop at its target: no structure target is valid.

    The counter ``rejected_rr`` maps to ``no_valid_tp``. The refusal is raised by the candidate
    geometry (``trading/orders/entries.py``), before any margin or broker check runs.
    """
    counters, opened = _refusal_diagnostics(stop=19_950.0, atr=100.0)
    assert opened is False
    assert counters.get("rejected_rr", 0) >= 1
    assert "rejected_margin" not in counters
