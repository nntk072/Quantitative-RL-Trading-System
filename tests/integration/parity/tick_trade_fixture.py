"""Generator of the tick-mode whole-trade fixture (D-8.2, the real ``TradingEnv`` with a tick book).

The golden bars are shaped to rise slightly and then fall through the stop. A synthetic tick book with
four quotes per bar (open, low, high, close at 15-second spacing) is attached, and tick execution is on.
The environment stops the trade out on a tick and books ``stop_close`` at the tick's bid with the tick
slippage. The fixture records the tick book, the per-bar quotes and equity, and the close.
Regenerate with ``QRL_REGENERATE_TICK_TRADE_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd

from market_data.loading.ticks import TickBook
from simulation.environment.env import TradingEnv
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import (
    _make_deterministic_bars,
    _make_features,
)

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
    / "tick_trade_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_TICK_TRADE_F64_FIXTURE"
MAX_STEPS = 200


def _env() -> TradingEnv:
    bars = _make_deterministic_bars()
    shape = np.zeros(len(bars))
    shape[62:66] = np.linspace(0, 2, 4)
    shape[66:72] = np.linspace(2, -22, 6)
    shape[72:] = -22
    for column in ("open", "high", "low", "close"):
        bars[column] = bars[column].to_numpy() + shape
    env = TradingEnv(
        bars=bars,
        features=_make_features(bars),
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
    )
    env.reset(seed=42)
    ts: list[int] = []
    bid: list[float] = []
    for index in range(len(bars)):
        t0 = int(pd.Timestamp(env._bar_time(index)).value)
        bar = env._bar_at(index)
        for k, price in enumerate(
            (float(bar.open), float(bar.low), float(bar.high), float(bar.close))
        ):
            ts.append(t0 + k * 15_000_000_000)
            bid.append(price)
    ask = [b + 0.6 for b in bid]
    env._tickbook = TickBook(
        np.array(ts, dtype=np.int64),
        np.array(bid, dtype=np.float64),
        np.array(ask, dtype=np.float64),
    )
    cast(Any, env)._tick_book_arrays = {"ts_ns": ts, "bid": bid, "ask": ask}
    env.tick_execution_required = True
    return env


def build_document() -> dict[str, Any]:
    env = _env()
    env.step(1)
    pos = env.position
    assert pos is not None
    entry = {
        "entry_price": float(pos.entry_price),
        "size": float(pos.size),
        "sl": float(_req(pos.sl_price)),
        "sl_initial": float(_req(pos.sl_initial_price)),
        "tp": float(_req(pos.tp_price)),
        "entry_ns": int(pd.Timestamp(cast(Any, _req(pos.entry_timestamp))).value),
        "entry_atr": float(pos.entry_atr or 0.0),
        "planned_risk_usd": float(pos.planned_risk_usd or 0.0),
        "balance": float(env.account.balance),
        "mfe": float(_req(pos.mfe)),
        "mae": float(pos.mae),
        "best": float(pos.best_favorable),
        "stale": int(pos.stale_counter),
        "last_progress": float(pos.last_progress_favorable),
        "tick_fill_slippage_points": float(env.tick_fill_slippage_points),
        "cost": {
            "spread_points": float(env.cost_model.spread_points),
            "slippage_points": float(env.cost_model.slippage_points),
            "point_size": float(env.cost_model.point_size),
        },
        "guard": {
            "max_age_hours": float(env._eod_max_age_hours),
            "stale_bars": int(env._eod_stale_bars),
            "progress_atr": float(env._eod_progress_atr),
            "max_loss_usd": float(env._eod_max_loss_usd),
            "respect_planned_risk": bool(env._eod_respect_planned_risk),
            "planned_risk_mult": float(env._eod_planned_risk_mult),
        },
    }
    steps: list[dict[str, Any]] = []
    closed = False
    for _ in range(MAX_STEPS):
        if env.position is None:
            break
        idx = env.step_idx
        bar = env._bar_at(idx)
        bid, ask = env._bar_quote(bar)
        before = len(env.trade_log)
        _, _, done, truncated, _ = env.step(0)
        new = env.trade_log[before:]
        row: dict[str, Any] = {
            "bar_idx": int(idx),
            "bar_time_ns": int(env._bar_time(idx).value),
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "raw_spread": float(bar.spread),
            "bid": float(bid),
            "ask": float(ask),
            "equity_after": float(env.account.equity),
            "balance_after": float(env.account.balance),
            "open_after": env.position is not None,
            "sl_after": None if env.position is None else float(_req(env.position.sl_price)),
            "closes": [
                {
                    "type": t["type"],
                    "reason": t.get("reason"),
                    "price": float(t["price"]),
                    "pnl": float(t["pnl"]),
                    "fill_quote_source": t.get("fill_quote_source"),
                }
                for t in new
                if t.get("type")
                in (
                    "eod_close",
                    "stop_close",
                    "tp_close",
                    "close",
                    "forced_close",
                    "tp_partial_close",
                )
            ],
        }
        if row["closes"]:
            closed = True
        steps.append(row)
        if done or truncated or env.position is None:
            break
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv with a synthetic four-quote-per-bar tick book and tick execution",
        "tick_book": env._tick_book_arrays,
        "entry": entry,
        "steps": steps,
        "closed": closed,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
