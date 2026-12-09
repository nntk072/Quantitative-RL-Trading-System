"""Generator of the composed bar-range exit fixture (D-8 composition against the real TradingEnv).

Runs the real ``TradingEnv._check_sl_tp`` on a golden-trace long position in tick mode, with a seeded
tick book that never crosses the stop or the target inside the decision bar, and a bar whose low or
high reaches a level. The environment then closes through the bar-range path (untriggered tick quote
or bar-stop quote). The stand-in bar carries only the fields the method reads. Regenerate with
``QRL_REGENERATE_BAR_PATH_COMPOSED_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd

from market_data.loading.ticks import TickBook
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_env

_T = TypeVar("_T")


def _req(value: _T | None) -> _T:
    assert value is not None
    return value


FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "bar_path_composed_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_BAR_PATH_COMPOSED_F64_FIXTURE"
SCENARIOS = 200


def _scenario(rng: random.Random, index: int) -> dict[str, Any]:
    env = _make_env(seed=42)
    env.step(1)
    pos = env.position
    assert pos is not None
    idx = env.step_idx
    bar_time = env._bar_time(idx)
    bar_ns = int(pd.Timestamp(bar_time).value)
    entry_ns = int(pd.Timestamp(cast(Any, _req(pos.entry_timestamp))).value)
    sl = float(_req(pos.sl_price))
    tp = float(_req(pos.tp_price))
    slippage_points = rng.choice([0.0, 5.0, 0.5])
    spread_points = rng.choice([0.6, 1.53])
    cost = replace(env.cost_model, slippage_points=slippage_points, spread_points=spread_points)
    env.cost_model = cost
    env.broker.cost_model = cost
    env.tick_execution_required = True
    env.tick_fill_slippage_points = rng.choice([0.0, 5.0])
    # Ticks inside the window never cross the stop or the target: bids stay strictly between them.
    count = rng.randint(0, 10)
    span = max(1.0, (tp - sl) / 2.0)
    centre = (sl + tp) / 2.0
    ts = sorted(max(bar_ns, entry_ns) + rng.randint(0, 55_000_000_000) for _ in range(count))
    bid = [centre + rng.uniform(-span * 0.8, span * 0.8) for _ in range(count)]
    # Outside-window ticks give the nearest-in-time fallback something to choose from.
    extra_ts = [
        bar_ns - rng.randint(1, 10) * 60_000_000_000,
        bar_ns + rng.randint(2, 10) * 60_000_000_000,
    ]
    extra_bid = [centre + rng.uniform(-span, span) for _ in extra_ts]
    all_ts = sorted(ts + extra_ts)
    all_bid = [dict(zip(ts + extra_ts, bid + extra_bid, strict=True))[t] for t in all_ts]
    all_ask = [b + 0.6 for b in all_bid]
    env._tickbook = TickBook(
        np.array(all_ts, dtype=np.int64),
        np.array(all_bid, dtype=np.float64),
        np.array(all_ask, dtype=np.float64),
    )
    # The bar: either its low reaches the stop, or its high reaches the target (never both).
    stop_bar = rng.random() < 0.6
    open_price = centre + rng.uniform(-1.0, 1.0)
    low = open_price - rng.uniform(0.2, 3.0)
    high = open_price + rng.uniform(0.2, 3.0)
    if stop_bar:
        low = sl - rng.uniform(0.0, 2.0)
        high = max(high, low + 0.5)
        high = min(high, tp - 0.5)
    else:
        high = tp + rng.uniform(0.0, 2.0)
        low = min(low, high - 0.5)
        low = max(low, sl + 0.5)
    raw_spread = rng.choice([float("nan"), 60.0, 25.0, 100.0])
    bar = SimpleNamespace(open=open_price, high=high, low=low, spread=raw_spread, close=open_price)
    balance_before = float(env.account.balance)
    size_before = float(pos.size)
    env._check_sl_tp(cast(Any, bar), open_price, open_price + 0.6, bar_idx=idx)
    closed = env.position is None
    expected: dict[str, Any] = {"closed": closed, "balance_before": balance_before}
    if closed and env.trade_log:
        record = env.trade_log[-1]
        expected.update(
            {
                "kind": record["type"],
                "price": float(record["price"]),
                "pnl": float(record["pnl"]),
                "balance_after": float(env.account.balance),
            }
        )
    return {
        "name": f"bar_path_composed_{index}",
        "bar": {
            "open": open_price,
            "high": high,
            "low": low,
            "raw_spread": None if np.isnan(raw_spread) else raw_spread,
        },
        "bar_time_ns": bar_ns,
        "entry_ns": entry_ns,
        "entry_price": float(pos.entry_price),
        "size": size_before,
        "direction": 1,
        "sl": sl,
        "tp": tp,
        "slippage_points": slippage_points,
        "spread_points": spread_points,
        "tick_fill_slippage_points": env.tick_fill_slippage_points,
        "ticks": {"ts_ns": all_ts, "bid": all_bid, "ask": all_ask},
        "expected": expected,
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261209)
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._check_sl_tp (tick mode, bar-range path) on a "
        "golden-trace long position with a stand-in bar",
        "scenarios": [_scenario(rng, index) for index in range(SCENARIOS)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
