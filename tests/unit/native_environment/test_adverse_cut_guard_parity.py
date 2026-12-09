"""Adverse-cut guard parity: production ``TradingEnv`` against ``qrl_native.TradingEnvironment`` (NATIVE-ENVIRONMENT).

One lot, zero spread, a $3 cut with the planned-risk floor off, on a one-minute tape that drifts down against a long.
Production (``eod_max_loss``) and native (``adverse_cut``) must agree on the entry fill, on the bar where the cut is
requested, and on the exit: production books the guard's close on the trigger bar at the next bar's quote (its fill
is labelled with the next bar), and native books it on the same bar at the same price (D-67). The native spec sets
market slippage to zero, the production no-tick setting used by this tape.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

qrl_native = pytest.importorskip("qrl_native")

from simulation.environment.env import TradingEnv  # noqa: E402
from tests.unit.native_environment.env_differential_cases import _spec  # noqa: E402
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (  # noqa: E402
    _make_features,
)

BARS = 40
DECISION_BAR = 10  # production decides on the 10th bar (observation window) and fills on the next
NS_PER_MINUTE = 60_000_000_000


def _tape() -> tuple[pd.DatetimeIndex, np.ndarray[Any, Any]]:
    index = pd.date_range("2025-01-06 22:30", periods=BARS, freq="1min", tz="Etc/GMT-3")
    rng = np.random.default_rng(11)
    ticks = 80_000 - np.cumsum(rng.integers(0, 4, BARS))
    return index, ticks


def _python_run() -> dict[str, Any]:
    index, ticks = _tape()
    close = ticks * 0.25
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "tickvol": 50,
            "volume": 2000,
            "vol": 0,
            "spread": 0.0,
            "gap_flag": False,
            "session_id": (
                pd.Series(index).dt.floor("D").astype(np.int64) // 86400000000000
            ).values,
        },
        index=index,
    )
    bars.index.name = "datetime"
    env = TradingEnv(
        bars=bars,
        features=_make_features(bars),
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        min_lot=1.0,
        max_lot=1.0,
        lot_step=1.0,
        eod_risk={
            "max_age_hours": 8.0,
            "max_loss_usd": 3.0,
            "respect_planned_risk": False,
            "stale_bars": 10**9,
        },
    )
    env.reset(seed=42)
    entry: dict[str, Any] = {}
    for step in range(BARS - 2):
        action = 1 if step == 0 else 0  # discrete action 1: a long entry; 0: hold
        before = len(env.trade_log)
        _, _, done, truncated, _ = env.step(action)
        for record in env.trade_log[before:]:
            if record.get("type") == "open":
                entry = {
                    "fill_ns": pd.Timestamp(record["fill_time"]).value,
                    "price": float(record["price"]),
                }
            if record.get("type") == "eod_close":
                return {
                    **entry,
                    "trigger_ns": pd.Timestamp(record["time"]).value,
                    "exit_fill_ns": pd.Timestamp(record["fill_time"]).value,
                    "exit_price": float(record["price"]),
                    "reason": record["reason"],
                }
        if done or truncated:
            break
    raise AssertionError("the Python environment did not close the position within the tape")


def _native_run() -> dict[str, Any]:
    index, ticks = _tape()
    index, ticks = index[DECISION_BAR:], ticks[DECISION_BAR:]
    bars = [
        {
            "time_ns": int(t),
            "seq": 0,
            "close_time_ns": int(t) + NS_PER_MINUTE,
            "open": int(p),
            "high": int(p) + 2,
            "low": int(p) - 2,
            "close": int(p),
            "spread_ticks": 0,
        }
        for t, p in zip(index.values.astype(np.int64), ticks, strict=True)
    ]
    spec = _spec(window=4, width=2, default_spread_ticks=0, market_slippage_ticks=0)
    env = qrl_native.TradingEnvironment(spec, bars, [[0.0, 0.0] for _ in bars], None, "full", None)
    env.set_exit_layer(
        {
            "adverse_cut": {
                "max_loss_usd": 3.0,
                "respect_planned_risk": False,
                "planned_risk_mult": 1.1,
            }
        }
    )
    env.reset(42)
    env.step(
        {
            "kind": "enter",
            "side": "buy",
            "lots": 1,
            "stop_ticks": int(ticks[0]) - 400,
            "target_ticks": int(ticks[0]) + 400,
        }
    )
    for _ in range(len(bars) - 2):
        env.step({"kind": "hold"})
    fills = {r["reason"]: r for r in env.ledger() if r["kind"] == "fill"}
    entry, exit_ = fills["entry_fill"], fills["manual_close"]
    return {
        "fill_ns": entry["time_ns"],
        "price": entry["price_ticks"] * 0.25,
        "exit_fill_ns": exit_["time_ns"],
        "exit_price": exit_["price_ticks"] * 0.25,
        "reason": "manual_close",
    }


def test_both_environments_agree_on_the_entry_and_the_exit_fill() -> None:
    python = _python_run()
    native = _native_run()
    assert python["reason"] == "eod_max_loss"
    assert native["reason"] == "manual_close"
    assert native["fill_ns"] == python["fill_ns"]
    assert native["price"] == python["price"]
    # Booked on the trigger bar in both (D-67); the price is the next bar's quote in both.
    assert native["exit_fill_ns"] == python["trigger_ns"]
    assert native["exit_price"] == python["exit_price"]


def test_the_cut_is_booked_on_the_trigger_bar_at_the_next_bar_quote() -> None:
    # Production's fill label is one bar after the trigger; its price is the next bar's quote, which native uses too.
    python = _python_run()
    assert python["exit_fill_ns"] - python["trigger_ns"] == NS_PER_MINUTE
    native = _native_run()
    assert native["exit_fill_ns"] == python["trigger_ns"]
    assert native["exit_price"] == python["exit_price"]


def _equity_by_bar() -> tuple[dict[int, float], dict[int, float]]:
    """Equity after each bar's step, from production and from native, with commission zero on both sides.

    Both maps are keyed by tape bar, the decision bar of each step: production's step ``s`` decides on bar ``10 + s``
    and marks that bar's close before the next bar's fills; native's step ``s`` decides on the same bar and reports
    the same mark (the native entry is decided on the first bar and filled on the next).
    """
    index, ticks = _tape()
    close = ticks * 0.25
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "tickvol": 50,
            "volume": 2000,
            "vol": 0,
            "spread": 0.0,
            "gap_flag": False,
            "session_id": (
                pd.Series(index).dt.floor("D").astype(np.int64) // 86400000000000
            ).values,
        },
        index=index,
    )
    bars.index.name = "datetime"
    env = TradingEnv(
        bars=bars,
        features=_make_features(bars),
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        min_lot=1.0,
        max_lot=1.0,
        lot_step=1.0,
        eod_risk={
            "max_age_hours": 8.0,
            "max_loss_usd": 3.0,
            "respect_planned_risk": False,
            "stale_bars": 10**9,
        },
    )
    env.reset(seed=42)
    production: dict[int, float] = {}
    for step in range(BARS - 2):
        env.step(1 if step == 0 else 0)  # discrete action 1: a long entry; 0: hold
        production[DECISION_BAR + step] = float(env.account.equity)
        if env.position is None and step > 0:
            break
    index, ticks = index[DECISION_BAR:], ticks[DECISION_BAR:]
    bars_native = [
        {
            "time_ns": int(t),
            "seq": 0,
            "close_time_ns": int(t) + NS_PER_MINUTE,
            "open": int(p),
            "high": int(p) + 2,
            "low": int(p) - 2,
            "close": int(p),
            "spread_ticks": 0,
        }
        for t, p in zip(index.values.astype(np.int64), ticks, strict=True)
    ]
    spec = _spec(window=4, width=2, market_slippage_ticks=0, default_spread_ticks=0)
    spec["execution"]["commission_cents_per_lot"] = 0
    env_native = qrl_native.TradingEnvironment(
        spec, bars_native, [[0.0, 0.0] for _ in bars_native], None, "full", None
    )
    env_native.set_exit_layer(
        {
            "adverse_cut": {
                "max_loss_usd": 3.0,
                "respect_planned_risk": False,
                "planned_risk_mult": 1.1,
            }
        }
    )
    env_native.reset(42)
    enter = {
        "kind": "enter",
        "side": "buy",
        "lots": 1,
        "stop_ticks": int(ticks[0]) - 400,
        "target_ticks": int(ticks[0]) + 400,
    }
    native: dict[int, float] = {}
    for step in range(len(bars_native) - 2):
        transition = env_native.step(enter if step == 0 else {"kind": "hold"})
        native[DECISION_BAR + step] = (
            transition["equity_cents"] / 10_000.0
        )  # money units to dollars
    return production, native


def test_the_equity_timeline_matches_production_through_the_cut() -> None:
    # Production books the cut on the trigger bar (bar 17) at the next bar's open, so its equity after bar 17 is the
    # closed balance. Native books the same close on the same bar, so the two equity series agree bar by bar.
    production, native = _equity_by_bar()
    trigger_bar = DECISION_BAR + 7
    for bar_index in range(DECISION_BAR + 1, trigger_bar + 1):
        assert native[bar_index] == production[bar_index], f"bar {bar_index}"
    assert production[trigger_bar] == 99_996.75
