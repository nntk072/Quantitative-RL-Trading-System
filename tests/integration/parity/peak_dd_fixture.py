"""Generator of the peak trailing-drawdown fixture (D-8, the real ``TradingEnv._apply_peak_trailing_dd``).

Seeded peak-equity limits, account peaks and equities, with and without an open long, on the
golden-trace environment in close-quote mode. Records whether the ceiling fired, the close it booked,
the balance and the fired flag. Regenerate with ``QRL_REGENERATE_PEAK_DD_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_env

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "peak_dd_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_PEAK_DD_F64_FIXTURE"
SCENARIOS = 300


def _scenario(rng: random.Random, index: int) -> dict[str, Any]:
    env = _make_env(seed=42)
    env.step(1)
    if rng.random() < 0.3:
        env.position = None
    limit = rng.choice([0.0, 0.01, 0.03, 0.06])
    env.peak_trailing_dd_limit = limit
    acc = env.account
    peak = 100_000.0 * (1.0 + rng.uniform(0.0, 0.10))
    equity = peak * (1.0 - rng.uniform(-0.02, 0.10))
    acc.peak_equity = peak
    acc.equity = equity
    acc.balance = equity if rng.random() < 0.5 else 100_000.0 * (1.0 + rng.uniform(-0.05, 0.10))
    env.tick_fill_slippage_points = rng.choice([0.0, 5.0, 0.5])
    bid = 20000.0 + rng.uniform(-20.0, 20.0)
    ask = bid + 0.6
    pos = env.position
    before = {
        "balance": float(acc.balance),
        "equity": float(equity),
        "peak": float(peak),
        "open": pos is not None,
        "entry_price": None if pos is None else float(pos.entry_price),
        "size": None if pos is None else float(pos.size),
    }
    fired = env._apply_peak_trailing_dd(bid, ask, env._bar_time(env.step_idx))
    expected: dict[str, Any] = {
        "fired": bool(fired),
        "closed": env.position is None and pos is not None,
        "peak_dd_fired_flag": bool(env._peak_dd_fired),
        "balance_after": float(acc.balance),
    }
    if expected["closed"]:
        record = env.trade_log[-1]
        expected.update(
            {
                "close_type": record["type"],
                "close_reason": record["reason"],
                "close_price": float(record["price"]),
                "close_pnl": float(record["pnl"]),
            }
        )
    return {
        "name": f"peak_dd_{index}",
        "limit": limit,
        "bid": bid,
        "ask": ask,
        "tick_fill_slippage_points": float(env.tick_fill_slippage_points),
        "before": before,
        "expected": expected,
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261214)
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._apply_peak_trailing_dd on a golden-trace position",
        "scenarios": [_scenario(rng, index) for index in range(SCENARIOS)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
