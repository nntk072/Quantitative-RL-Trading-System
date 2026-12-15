"""Generator of the f64 bar-range exit fixture (D-8.3b, `native/broker_f64`).

Records the bar-range protective fills of ``TradingEnv`` (the methods ``_exit_side_bar_range``,
``_stop_fill_quote``, ``_untriggered_level_quote`` and ``_sl_tp_fill_quote``, called on a stand-in
object that carries only the attributes those methods read), the pure helpers they call
(``protective_level_fill_quote``, ``nearest_exit_tick_quote``), and the raw spread conversion.
The Rust test replays each scenario and compares every value bit for bit.
Regenerate with ``QRL_REGENERATE_BAR_EXIT_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from market_data.loading.ticks import TickBook, TickExecutionUnavailable
from simulation.environment.env import TradingEnv
from trading.execution.costs import CostModel
from trading.execution.quotes import protective_level_fill_quote, raw_spread_to_price

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "bar_exit_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_BAR_EXIT_F64_FIXTURE"
SCENARIOS = 300
BASE_NS = 1_700_000_000_000_000_000
MINUTE_NS = 60_000_000_000
MAX_WAIT_MS = 60_000


class _Stand(SimpleNamespace):
    """Carries the attributes the bar-exit methods read, plus those methods bound from the env."""


for _name in (
    "_exit_side_bar_range",
    "_stop_fill_quote",
    "_untriggered_level_execution",
    "_untriggered_level_quote",
    "_sl_tp_fill_quote",
    "_tick_fill_mode",
):
    setattr(_Stand, _name, getattr(TradingEnv, _name))


def _book(rng: random.Random, start_ns: int) -> tuple[list[int], list[float], list[float]]:
    count = rng.randint(0, 30)
    mid = 20000.0 + rng.uniform(-30.0, 30.0)
    ts: list[int] = []
    bid: list[float] = []
    ask: list[float] = []
    clock = start_ns + rng.randint(-3 * MINUTE_NS, 3 * MINUTE_NS)
    for _ in range(count):
        clock += rng.randint(50_000_000, 3_000_000_000)
        mid += rng.uniform(-2.5, 2.5)
        spread = rng.choice([0.6, 0.25, 1.0])
        ts.append(clock)
        bid.append(mid - spread / 2.0)
        ask.append(mid + spread / 2.0)
    return ts, bid, ask


def _scenario(rng: random.Random, index: int) -> dict[str, Any]:
    bar_open = 20000.0 + rng.uniform(-40.0, 40.0)
    bar_low = bar_open - rng.uniform(0.5, 25.0)
    bar_high = bar_open + rng.uniform(0.5, 25.0)
    # A missing spread is NaN on the bar (the methods require a float); it is stored as null.
    raw_spread = rng.choice([float("nan"), 60.0, 25.0, 100.0])
    bar_time = BASE_NS + rng.randint(0, 5 * MINUTE_NS)
    ts, bid, ask = _book(rng, bar_time)
    has_book = rng.random() < 0.85
    direction = rng.choice([1, -1])
    level = bar_open + rng.uniform(-15.0, 15.0)
    entry = None if rng.random() < 0.5 else bar_time - rng.randint(0, 2 * MINUTE_NS)
    tick_mode = rng.random() < 0.8
    spread_points = rng.choice([0.6, 1.53])
    slippage_points = rng.choice([0.0, 5.0, 0.5])
    point_size = 0.01
    cost = CostModel(
        commission_per_lot=0.0,
        point_value=1.0,
        spread_points=spread_points,
        slippage_points=slippage_points,
        point_size=point_size,
    )
    book = (
        TickBook(
            np.array(ts, dtype=np.int64),
            np.array(bid, dtype=np.float64),
            np.array(ask, dtype=np.float64),
        )
        if has_book and ts
        else None
    )
    env_like = _Stand(
        cost_model=cost,
        tick_execution_required=tick_mode,
        randomized_fill_latency_ms=0.0,
        _tickbook=book,
        max_tick_quote_wait_ms=MAX_WAIT_MS,
        _minutes_per_step=1.0,
        position=SimpleNamespace(
            entry_timestamp=None if entry is None else pd.Timestamp(entry, unit="ns", tz="UTC")
        ),
    )
    env_like._sl_tp_fill_quote = lambda d, h: protective_level_fill_quote(d, h, cost)
    bar = SimpleNamespace(open=bar_open, high=bar_high, low=bar_low, spread=raw_spread)
    exit_range = env_like._exit_side_bar_range(bar, direction)
    stop_quote = env_like._stop_fill_quote(bar, direction, level)
    protective = protective_level_fill_quote(direction, level, cost)
    try:
        untriggered = env_like._untriggered_level_quote(
            pd.Timestamp(bar_time, unit="ns", tz="UTC"), direction, level
        )
        untriggered_value: Any = (
            None if untriggered is None else [float(untriggered[0]), float(untriggered[1])]
        )
    except TickExecutionUnavailable:
        # Tick mode without a book: the Python raises, and the Rust side must refuse the same way.
        untriggered_value = {"error": "tick_book_required"}
    return {
        "name": f"bar_exit_{index}",
        "bar": {
            "open": bar_open,
            "high": bar_high,
            "low": bar_low,
            "raw_spread": None if np.isnan(raw_spread) else raw_spread,
        },
        "bar_time_ns": bar_time,
        "ticks": None if book is None else {"ts_ns": ts, "bid": bid, "ask": ask},
        "entry_ns": entry,
        "direction": direction,
        "level": level,
        "tick_mode": tick_mode,
        "cost": {
            "spread_points": spread_points,
            "slippage_points": slippage_points,
            "point_size": point_size,
        },
        "max_tick_quote_wait_ms": MAX_WAIT_MS,
        "expected": {
            "raw_spread_price": raw_spread_to_price(
                None if np.isnan(raw_spread) else raw_spread, point_size
            ),
            "exit_range": [float(exit_range[0]), float(exit_range[1])],
            "stop_fill": [float(stop_quote[0]), float(stop_quote[1])],
            "protective": [float(protective[0]), float(protective[1])],
            "untriggered": untriggered_value,
        },
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261206)
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv bar-exit methods, "
        "trading.execution.quotes, market_data.loading.ticks.nearest_exit_tick_quote",
        "scenarios": [_scenario(rng, index) for index in range(SCENARIOS)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
