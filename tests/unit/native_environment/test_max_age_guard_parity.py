"""Max-age guard parity: production ``TradingEnv`` against ``qrl_native.TradingEnvironment`` (NATIVE-ENVIRONMENT).

The same synthetic one-minute tape is run through both environments with a long entry and then holds. The
guard must close the position on the same bar in both: the first bar whose time is strictly more than
``max_age_hours`` after the fill. The comparison is of timing and close reason, not price: the two spread
models differ, so fill prices are not comparable here.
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
NS_PER_HOUR = 3_600_000_000_000
# Limits in minutes: the boundary (3 min, exactly equal to an age) and values between bars.
MAX_AGE_MINUTES = [0.5, 3.0, 4.5, 6.0]


def _tape() -> tuple[pd.DatetimeIndex, np.ndarray[Any, Any]]:
    index = pd.date_range("2025-01-06 16:30", periods=BARS, freq="1min", tz="Etc/GMT-3")
    rng = np.random.default_rng(7)
    ticks = 80_000 + np.cumsum(rng.integers(-2, 3, BARS))
    return index, ticks


def _python_close(max_age_hours: float) -> dict[str, Any]:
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
        eod_risk={"max_age_hours": max_age_hours, "max_loss_usd": 1e9, "stale_bars": 10**9},
    )
    env.reset(seed=42)
    fill_ns: int | None = None
    for step in range(BARS - 2):
        action = 1 if step == 0 else 0  # discrete action 1: a long entry; 0: hold
        before = len(env.trade_log)
        _, _, done, truncated, _ = env.step(action)
        for record in env.trade_log[before:]:
            if record.get("type") == "open":
                fill_ns = pd.Timestamp(record["fill_time"]).value
            if record.get("type") == "eod_close":
                # The guard fires on ``time`` and the exit fills at the next bar (``fill_time``).
                return {
                    "fill_ns": fill_ns,
                    "trigger_ns": pd.Timestamp(record["time"]).value,
                    "close_ns": pd.Timestamp(record["fill_time"]).value,
                    "price": float(record["price"]),
                    "reason": record["reason"],
                }
        if done or truncated:
            break
    raise AssertionError("the Python environment did not close the position within the tape")


def _native_close(max_age_hours: float | None) -> dict[str, Any]:
    # Start at production's decision bar, so native bar 1 is production's fill bar (same tape, same prices).
    index, ticks = _tape()
    index, ticks = index[DECISION_BAR:], ticks[DECISION_BAR:]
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
    features = [[0.0, 0.0] for _ in bars]
    env = qrl_native.TradingEnvironment(
        _spec(window=4, width=2, market_slippage_ticks=0, default_spread_ticks=0),
        bars,
        features,
        None,
        "full",
        None,
    )
    if max_age_hours is not None:
        env.set_exit_layer({"max_age_hours": max_age_hours})
    env.reset(42)
    enter = {
        "kind": "enter",
        "side": "buy",
        "lots": 1,
        "stop_ticks": int(ticks[0]) - 400,
        "target_ticks": int(ticks[0]) + 400,
    }
    for step in range(len(bars) - 2):
        env.step(enter if step == 0 else {"kind": "hold"})
    fill = [r for r in env.ledger() if r["kind"] == "fill" and r["reason"] == "entry_fill"]
    close = [r for r in env.ledger() if r["kind"] == "fill" and r["reason"] == "manual_close"]
    assert len(fill) == 1, "the native entry must fill once"
    if not close:
        return {"fill_ns": fill[0]["time_ns"], "close_ns": None, "reason": None}
    return {
        "fill_ns": fill[0]["time_ns"],
        "close_ns": close[0]["time_ns"],
        "price": close[0]["price_ticks"] * 0.25,
        "reason": "manual_close",
    }


@pytest.mark.parametrize("minutes", MAX_AGE_MINUTES)
def test_both_environments_close_on_the_same_bar(minutes: float) -> None:
    max_age_hours = minutes / 60.0
    python = _python_close(max_age_hours)
    native = _native_close(max_age_hours)
    assert python["reason"] == "max_age"
    assert native["close_ns"] is not None
    # The exit is booked on the guard's trigger bar in both (D-67). The two tapes enter at different bars (native on
    # its first bar, production after its observation window), so compare durations.
    assert native["close_ns"] - native["fill_ns"] == python["trigger_ns"] - python["fill_ns"]
    # The exit price is the next bar's quote in both (D-63): production's guard fill and the native fill agree.
    assert native["price"] == python["price"]
    trigger_hold = python["trigger_ns"] - python["fill_ns"]
    # The trigger is the first bar whose age is strictly greater than the limit; a bar at exactly the limit stays open.
    assert trigger_hold / NS_PER_HOUR > max_age_hours
    assert (trigger_hold - NS_PER_MINUTE) / NS_PER_HOUR <= max_age_hours


def test_the_production_default_limit_never_fires_on_this_tape() -> None:
    # 8 hours is longer than the 40-minute tape. Production still closes on the last bar, but by its session
    # end, which is a separate guard (``exit_layer.session_end``) and is not part of this max-age comparison.
    assert _python_close(8.0)["reason"] == "session_end"
    assert _native_close(None)["close_ns"] is None
