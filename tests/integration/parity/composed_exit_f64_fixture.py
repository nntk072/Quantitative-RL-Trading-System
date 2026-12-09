"""Generator of the composed tick-exit fixture (D-8, composition check against the real TradingEnv).

Runs the real ``TradingEnv._check_sl_tp`` (tick path, zero latency) on a long position opened by the
golden-trace environment, with a seeded tick book that always contains a crossing of the stop or the
target inside the decision bar. Records the close the environment books (kind, fill, P&L, balance).
The Rust test composes ``resolve_tick_exit``, ``close_at_tick_exit`` and the broker close on the same
inputs and must reproduce each value bit for bit. Regenerate with
``QRL_REGENERATE_COMPOSED_EXIT_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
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
    / "composed_exit_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_COMPOSED_EXIT_F64_FIXTURE"
SCENARIOS = 200


def _scenario(rng: random.Random, index: int) -> dict[str, Any]:
    env = _make_env(seed=42)
    env.step(1)
    pos = env.position
    assert pos is not None
    idx = env.step_idx
    bar = env._bar_at(idx)
    bar_time = env._bar_time(idx)
    bar_ns = int(pd.Timestamp(bar_time).value)
    entry_ns = int(pd.Timestamp(cast(Any, _req(pos.entry_timestamp))).value)
    sl = float(_req(pos.sl_price))
    tp = float(_req(pos.tp_price))
    slippage = rng.choice([0.0, 5.0, 0.5])
    count = rng.randint(3, 12)
    # Ticks inside the bar window, after entry, with a random walk around the entry price.
    start = max(bar_ns, entry_ns)
    offsets = sorted(rng.randint(0, 55_000_000_000) for _ in range(count))
    ts = [start + offset for offset in offsets]
    mid = float(pos.entry_price) + rng.uniform(-6.0, 6.0)
    bid: list[float] = []
    for _ in range(count):
        mid += rng.uniform(-1.5, 1.5)
        bid.append(mid)
    # Force a crossing: a stop cross (below the stop) or a target cross (above the target).
    k = rng.randrange(count)
    if rng.random() < 0.6:
        bid[k] = sl - rng.uniform(0.05, 2.0)
    else:
        bid[k] = tp + rng.uniform(0.05, 2.0)
    for later in range(k + 1, count):
        if rng.random() < 0.5:
            bid[later] = bid[k] + rng.uniform(-2.0, 2.0)
    ask = [b + 0.6 for b in bid]
    env._tickbook = TickBook(
        np.array(ts, dtype=np.int64),
        np.array(bid, dtype=np.float64),
        np.array(ask, dtype=np.float64),
    )
    env.tick_execution_required = True
    env.tick_fill_slippage_points = slippage
    balance_before = float(env.account.balance)
    size_before = float(pos.size)
    env._check_sl_tp(bar, float(bar.close), float(bar.close) + 0.6, bar_idx=idx)
    closed = env.position is None
    record = env.trade_log[-1] if env.trade_log else None
    expected: dict[str, Any] = {"closed": closed, "balance_before": balance_before}
    if closed and record is not None:
        expected.update(
            {
                "kind": record["type"],
                "price": float(record["price"]),
                "pnl": float(record["pnl"]),
                "balance_after": float(env.account.balance),
            }
        )
    return {
        "name": f"composed_exit_{index}",
        "bar_time_ns": bar_ns,
        "entry_ns": entry_ns,
        "entry_price": float(pos.entry_price),
        "size": size_before,
        "direction": 1,
        "sl": sl,
        "tp": tp,
        "slippage_points": slippage,
        "ticks": {"ts_ns": ts, "bid": bid, "ask": ask},
        "expected": expected,
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261208)
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._check_sl_tp (tick path, zero latency) on a "
        "golden-trace long position",
        "scenarios": [_scenario(rng, index) for index in range(SCENARIOS)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
