"""Session-end guard parity: production ``TradingEnv`` against ``qrl_native.TradingEnvironment`` (NATIVE-ENVIRONMENT).

The tape starts at 14:40 in the session's exchange clock (America/Chicago) and runs past the 15:00 close. Production
treats the 15:00 bar as the last eligible bar of the session (inclusive end) and closes an open position on it. The
native kernel closes on the bar where its session id changes, so the native session ids are derived from the same
eligibility: the 21 eligible bars share one id and the bars after them get the next id. Both environments must close
on the same bar. Timing and reason are compared, not price, because the spread models differ.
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
ELIGIBLE_BARS = 21  # 23:40 through 00:00 (+03), the 15:00 Chicago bar included
NS_PER_MINUTE = 60_000_000_000


def _tape() -> tuple[pd.DatetimeIndex, np.ndarray[Any, Any]]:
    index = pd.date_range("2025-01-06 23:40", periods=BARS, freq="1min", tz="Etc/GMT-3")
    rng = np.random.default_rng(7)
    ticks = 80_000 + np.cumsum(rng.integers(-2, 3, BARS))
    return index, ticks


def _python_close() -> dict[str, Any]:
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
            "spread": 0.5,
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
        eod_risk={"max_age_hours": 8.0, "max_loss_usd": 1e9, "stale_bars": 10**9},
    )
    env.reset(seed=42)
    for step in range(BARS - 2):
        action = 1 if step == 0 else 0  # discrete action 1: a long entry; 0: hold
        before = len(env.trade_log)
        _, _, done, truncated, _ = env.step(action)
        for record in env.trade_log[before:]:
            if record.get("type") == "eod_close":
                # Booked on ``time`` (the last session bar) at that bar's close quote; ``fill_time`` is labelled
                # with the next bar, so the price, not the label, is the fill (D-65).
                return {
                    "close_ns": pd.Timestamp(record["time"]).value,
                    "price": float(record["price"]),
                    "reason": record["reason"],
                }
        if done or truncated:
            break
    raise AssertionError("the Python environment did not close the position within the tape")


def _native_close() -> dict[str, Any]:
    index, ticks = _tape()
    times = index.values.astype(np.int64)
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
        for t, p in zip(times, ticks, strict=True)
    ]
    features = [[0.0, 0.0] for _ in range(BARS)]
    sessions = [0] * ELIGIBLE_BARS + [1] * (BARS - ELIGIBLE_BARS)
    env = qrl_native.TradingEnvironment(
        _spec(window=4, width=2, market_slippage_ticks=0, default_spread_ticks=0),
        bars,
        features,
        sessions,
        "full",
        None,
    )
    env.set_exit_layer({"session_end": True})
    env.reset(42)
    enter = {
        "kind": "enter",
        "side": "buy",
        "lots": 1,
        "stop_ticks": int(ticks[0]) - 400,
        "target_ticks": int(ticks[0]) + 400,
    }
    for step in range(BARS - 2):
        env.step(enter if step == 0 else {"kind": "hold"})
        if env.position_lots == 0 and step > 0:
            break
    closes = [r for r in env.ledger() if r["kind"] == "fill" and r["reason"] == "forced_exit"]
    if not closes:
        return {"close_ns": None, "price": None, "reason": None}
    return {
        "close_ns": closes[0]["time_ns"],
        "price": closes[0]["price_ticks"] * 0.25,
        "reason": "forced_exit",
    }


def test_both_environments_close_on_the_session_end_bar_at_its_close_quote() -> None:
    python = _python_close()
    native = _native_close()
    assert python["reason"] == "session_end"
    assert native["close_ns"] is not None
    # The 15:00 Chicago bar (00:00 in the tape's clock) is the last session bar, and the close is booked there.
    trigger = pd.Timestamp("2025-01-07 00:00", tz="Etc/GMT-3").value
    assert python["close_ns"] == trigger
    assert native["close_ns"] == python["close_ns"]
    assert native["price"] == python["price"]
    assert native["reason"] == "forced_exit"


def test_without_session_ids_the_native_kernel_never_closes_at_session_end() -> None:
    # Native session ends come from session ids. With none, there is no boundary, so no session-end close.
    index, ticks = _tape()
    bars = [
        {
            "time_ns": int(t),
            "seq": 0,
            "close_time_ns": int(t) + NS_PER_MINUTE,
            "open": int(p),
            "high": int(p) + 2,
            "low": int(p) - 2,
            "close": int(p),
            "spread_ticks": 2,
        }
        for t, p in zip(index.values.astype(np.int64), ticks, strict=True)
    ]
    env = qrl_native.TradingEnvironment(
        _spec(window=4, width=2), bars, [[0.0, 0.0] for _ in range(BARS)], None, "full", None
    )
    env.set_exit_layer({"session_end": True})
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
    for _ in range(BARS - 2):
        env.step({"kind": "hold"})
    # The only close is the terminal liquidation at the end of the data, not a session-end close.
    reasons = [
        r["reason"] for r in env.ledger() if r["kind"] == "fill" and r["reason"] != "entry_fill"
    ]
    assert reasons == ["terminal_close"]
