"""Behavior contract: a market entry whose tick cost exceeds the cap is not opened.

The entry cost is the spread at the fill tick (longs buy the ask) plus the adverse move of the
fill tick from the bar open. The per-fill cap is ``tick_fill_slippage_points``. A zero cap is a
zero-slippage replay and refuses nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from market_data.loading.ticks import TickBook
from simulation.environment import TradingEnv


def _env(*, bid: float, ask: float, cap: float) -> TradingEnv:
    index = pd.date_range("2026-01-05T14:30:00Z", periods=8, freq="min")
    close = np.full(len(index), 100.0)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(len(index), 1000.0),
            "spread": np.zeros(len(index)),
            "session_id": np.ones(len(index), dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "last_swing_high": np.full(len(index), 105.0),
            "last_swing_low": np.full(len(index), 95.0),
            "london_high": np.full(len(index), 99.0),
            "london_low": np.full(len(index), 90.0),
            "asian_high": np.full(len(index), 99.0),
            "asian_low": np.full(len(index), 90.0),
            "volume_spike": np.full(len(index), 2.0),
        },
        index=index,
    )
    tick_times = index + pd.Timedelta(milliseconds=100)
    book = TickBook(
        tick_times.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        np.full(len(index), bid),
        np.full(len(index), ask),
    )
    env = TradingEnv(
        bars,
        features,
        obs_window=1,
        episodic=False,
        reward_mode="pnl",
        block_overnight=False,
        tickbook=book,
        tick_execution_required=True,
        tick_fill_slippage_points=cap,
    )
    env.reset(seed=73)
    return env


@pytest.mark.parametrize(
    ("bid", "ask", "cap", "opened", "fill_price"),
    [
        # Spread 0.6 alone is above a 0.5 cap: refused.
        (100.0, 100.6, 0.5, False, None),
        # Spread 0.6 is within a 5-point cap, and the bid is at the open: no adverse move, filled at ask.
        (100.0, 100.6, 5.0, True, 100.6),
        # Spread 0.6 plus a 0.4 adverse move is 1.0: refused at a 0.5 cap.
        (100.4, 101.0, 0.5, False, None),
        # Same quotes under the 5-point cap: opened, paying the 0.4 adverse move on top of the ask.
        (100.4, 101.0, 5.0, True, 101.4),
        # A zero cap is a zero-slippage replay and refuses nothing.
        (100.0, 100.6, 0.0, True, 100.6),
    ],
)
def test_market_entry_is_refused_only_above_the_cost_cap(
    bid: float, ask: float, cap: float, opened: bool, fill_price: float | None
) -> None:
    env = _env(bid=bid, ask=ask, cap=cap)
    env.step(1)
    opens = [event for event in env.trade_log if event["type"] == "open"]
    if not opened:
        assert opens == []
        assert env._entry_rejection_reason == "entry_cost_above_cap"
        assert env._entry_diag["rejected_entry_execution"] >= 1
        assert env.position is None
        return
    assert len(opens) == 1
    assert opens[0]["price"] == pytest.approx(fill_price)
