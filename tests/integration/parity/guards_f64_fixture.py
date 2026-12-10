"""Generator of the position-guard fixture (D-8, composition against the real TradingEnv).

Runs the real ``TradingEnv._apply_position_guards`` on a golden-trace long position in close-quote
mode (no tick book), with seeded entry age, ATR, progress, stale counter, planned risk, excursion
state, bar range, quote and the end-of-day flag. Records the close the guard books (if any) and the
guard state it leaves. Regenerate with ``QRL_REGENERATE_GUARDS_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd

from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_env

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "broker_f64"
    / "guards_f64_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_GUARDS_F64_FIXTURE"
SCENARIOS = 300


def _scenario(rng: random.Random, index: int) -> dict[str, Any]:
    env = _make_env(seed=42)
    env.step(1)
    pos = env.position
    assert pos is not None
    idx = env.step_idx
    bar_time = env._bar_time(idx)
    bar_ts = pd.Timestamp(bar_time)
    hours = rng.choice([0.0, 1.0, 7.9, 8.0, 8.1, 12.0])
    entry_ts = bar_ts - pd.Timedelta(hours=hours) if hours > 0 else pos.entry_timestamp
    pos.entry_timestamp = entry_ts
    pos.entry_atr = rng.choice([0.0, 0.5, 1.0, 2.5, 4.0])
    pos.last_progress_favorable = rng.choice([0.0, 0.5, 1.5, 3.0])
    pos.stale_counter = rng.choice([0, 1, 59, 60, 61, 120])
    pos.planned_risk_usd = rng.choice([None, 0.0, 120.0, 400.0, 900.0])
    pos.mfe = rng.uniform(0.0, 4.0)
    pos.mae = rng.uniform(0.0, 4.0)
    pos.best_favorable = rng.uniform(0.0, 3.0)
    env.tick_fill_slippage_points = rng.choice([0.0, 5.0, 0.5])
    entry = float(pos.entry_price)
    close = entry + rng.uniform(-30.0, 30.0)
    high = close + rng.uniform(0.0, 12.0)
    # Wide enough that the adverse cut (USD 500, or 1.1 times planned risk) is reached sometimes.
    low = close - rng.uniform(0.0, 160.0)
    spread = rng.choice([0.6, 1.53])
    bid = close
    ask = close + spread
    bar = SimpleNamespace(open=close, high=high, low=low, close=close, spread=spread)
    eod = rng.random() < 0.5
    before = {
        "entry_ns": int(pd.Timestamp(cast(Any, entry_ts)).value),
        "entry_price": entry,
        "size": float(pos.size),
        "entry_atr": float(pos.entry_atr),
        "last_progress": float(pos.last_progress_favorable),
        "stale": int(pos.stale_counter),
        "planned_risk": float(pos.planned_risk_usd or 0.0),
        "mfe": float(pos.mfe),
        "mae": float(pos.mae),
        "best": float(pos.best_favorable),
        "balance_before": float(env.account.balance),
    }
    env._apply_position_guards(
        cast(Any, bar),
        bar_time,
        bid,
        ask,
        eod=eod,
        feat_row=None,
        bar_idx=idx,
        fill_time=bar_time,
    )
    closed = env.position is None
    expected: dict[str, Any] = {"closed": closed}
    if closed and env.trade_log:
        record = env.trade_log[-1]
        expected.update(
            {
                "reason": record["reason"],
                "price": float(record["price"]),
                "pnl": float(record["pnl"]),
                "balance_after": float(env.account.balance),
            }
        )
    else:
        expected.update(
            {
                "mfe": float(pos.mfe),
                "mae": float(pos.mae),
                "best": float(pos.best_favorable),
                "stale": int(pos.stale_counter),
                "last_progress": float(pos.last_progress_favorable),
                "sl_mode": pos.sl_mode,
                "tp_mode": pos.tp_mode,
            }
        )
    return {
        "name": f"guards_{index}",
        "bar_time_ns": int(bar_ts.value),
        "bar": {"high": high, "low": low, "close": close},
        "bid": bid,
        "ask": ask,
        "eod": eod,
        "tick_fill_slippage_points": float(env.tick_fill_slippage_points),
        "before": before,
        "config": {
            "max_age_hours": float(env._eod_max_age_hours),
            "stale_bars": int(env._eod_stale_bars),
            "progress_atr": float(env._eod_progress_atr),
            "max_loss_usd": float(env._eod_max_loss_usd),
            "respect_planned_risk": bool(env._eod_respect_planned_risk),
            "planned_risk_mult": float(env._eod_planned_risk_mult),
        },
        "expected": expected,
    }


def build_document() -> dict[str, Any]:
    rng = random.Random(20261210)
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv._apply_position_guards (close-quote mode) "
        "on a golden-trace long position",
        "scenarios": [_scenario(rng, index) for index in range(SCENARIOS)],
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
