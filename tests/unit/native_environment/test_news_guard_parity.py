"""News and spike guard parity: production ``TradingEnv`` against ``qrl_native.TradingEnvironment`` (NATIVE-ENVIRONMENT).

A one-minute tape carries a scheduled release at bar 20. The production news guard blocks new entries inside its
blackout window; the native kernel receives the same per-bar mask (``news_mask_from_env``, the reference query) and
must refuse the same entries. For every decision bar, a long entry is requested in both environments and the two
must agree on whether it fills. Phase G (D-56): the facade refusal of the news guard is removed only after this run
passes on a tape with blocked bars.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

qrl_native = pytest.importorskip("qrl_native")

from market_data.news.guard import NewsGuardConfig  # noqa: E402
from simulation.environment.env import TradingEnv  # noqa: E402
from simulation.environment.native_facade import news_mask_from_env  # noqa: E402
from tests.unit.native_environment.env_differential_cases import _spec  # noqa: E402
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (  # noqa: E402
    _make_features,
)

BARS = 40
OBS_WINDOW = 10  # production's first decision bar
RELEASE_BAR = 20
NS_PER_MINUTE = 60_000_000_000


def _tape() -> tuple[pd.DatetimeIndex, np.ndarray[Any, Any]]:
    index = pd.date_range("2025-01-06 16:30", periods=BARS, freq="1min", tz="Etc/GMT-3")
    rng = np.random.default_rng(7)
    ticks = 80_000 + np.cumsum(rng.integers(-2, 3, BARS))
    return index, ticks


def _calendar(tmp_path: Path, index: pd.DatetimeIndex) -> Path:
    release = index[RELEASE_BAR].tz_convert("UTC").isoformat().replace("+00:00", "Z")
    path = tmp_path / "releases.csv"
    pd.DataFrame({"utc_time": [release]}).to_csv(path, index=False)
    return path


def _guard(calendar: Path) -> NewsGuardConfig:
    return NewsGuardConfig(
        calendar_path=calendar,
        blackout_minutes_before=5,
        blackout_minutes_after=5,
        spike_window_bars=5,
        spike_atr_multiple=2.0,
        baseline_lookback_sessions=20,
        exempt_open_manipulation=False,
    )


def _production(calendar: Path) -> TradingEnv:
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
    features = _make_features(bars)
    features["atr_5"] = 1.0
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=OBS_WINDOW,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        min_lot=1.0,
        max_lot=1.0,
        lot_step=1.0,
        eod_risk={"max_age_hours": 8.0, "max_loss_usd": 1e9, "stale_bars": 10**9},
        news_guard=_guard(calendar),
    )


def _production_accepts(calendar: Path, decision_bar: int) -> bool:
    env = _production(calendar)
    env.reset(seed=42)
    for _ in range(decision_bar - OBS_WINDOW):
        env.step(0)
    before = len(env.trade_log)
    env.step(1)  # discrete action 1: a long entry
    env.step(0)  # the fill lands on the next bar
    return any(record.get("type") == "open" for record in env.trade_log[before:])


def _native_accepts(mask: list[bool], decision_bar: int) -> bool:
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
            "spread_ticks": 0,
        }
        for t, p in zip(index.values.astype(np.int64), ticks, strict=True)
    ]
    spec = _spec(window=4, width=2, market_slippage_ticks=0, default_spread_ticks=0)
    # Swing columns (high, low) at 5 points either side of the close: the decided entry's stop reference.
    features = [[float(p) * 0.25 + 5.0, float(p) * 0.25 - 5.0] for p in ticks]
    env = qrl_native.TradingEnvironment(spec, bars, features, None, "full", None)
    env.set_exit_layer({"swing_high_column": 0, "swing_low_column": 1})
    env.set_risk_policy(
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
    env.attach_news_mask(mask)
    env.reset(42)
    # The decided path runs the entry gates, the news gate among them. Index 1 is a long (decision table in
    # native/decisioning/src/discrete.rs).
    decided_long = {
        "kind": "decided",
        "index": 1,
        "stop_buffer_ticks": 0,
        "risk_frac_low": 0.01,
        "risk_frac_high": 0.02,
        "rr_low": 1.0,
        "rr_high": 2.0,
    }
    for _ in range(decision_bar):
        env.step({"kind": "hold"})
    env.step(decided_long)
    env.step({"kind": "hold"})
    return any(row["kind"] == "fill" and row["reason"] == "entry_fill" for row in env.ledger())


def test_both_environments_refuse_the_same_entries_on_the_release_blackout(tmp_path: Path) -> None:
    index, _ = _tape()
    calendar = _calendar(tmp_path, index)
    mask = news_mask_from_env(_production(calendar))
    assert any(mask), "the tape must contain blocked bars"
    assert not all(mask), "the tape must contain bars where an entry is accepted"
    decisions = range(OBS_WINDOW, BARS - 2)
    production = {bar: _production_accepts(calendar, bar) for bar in decisions}
    native = {bar: _native_accepts(mask, bar) for bar in decisions}
    assert production == native
    # The blackout is what refuses: blocked decision bars are refused, the rest are accepted.
    for bar in decisions:
        assert production[bar] == (not mask[bar]), f"bar {bar}"
