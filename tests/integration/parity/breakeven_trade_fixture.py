"""Generator of the breakeven whole-trade fixture (D-8.2, the real ``TradingEnv`` on a shaped tape).

The golden bars are shaped to rise about ten points after entry, fall back to one point, and hold. The
stop mode of the entry is set to ``breakeven`` (the agent's stop-mode choice) with a 0.5R trigger and a
2-point buffer. The real environment then moves the stop once the favourable excursion reaches the
trigger, and stops the trade out at the stop. The fixture records every step's bar, quote, stop after
the step, equity, and the close. Regenerate with ``QRL_REGENERATE_BREAKEVEN_TRADE_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd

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
    / "breakeven_trade_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_BREAKEVEN_TRADE_F64_FIXTURE"
MAX_STEPS = 200
TRIGGER_R = 0.5
BUFFER_PTS = 2.0


def _env() -> TradingEnv:
    bars = _make_deterministic_bars()
    n = len(bars)
    shape = np.zeros(n)
    shape[62:70] = np.linspace(0, 10, 8)
    shape[70:76] = np.linspace(10, 1, 6)
    shape[76:] = 1.0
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
    env._breakeven_trigger_r = TRIGGER_R
    env._breakeven_buffer_pts = BUFFER_PTS
    return env


def build_document() -> dict[str, Any]:
    env = _env()
    env.step(1)
    pos = env.position
    assert pos is not None
    pos.sl_mode = "breakeven"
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
        "breakeven_trigger_r": TRIGGER_R,
        "breakeven_buffer_pts": BUFFER_PTS,
        "cost": {
            "spread_points": float(env.cost_model.spread_points),
            "slippage_points": float(env.cost_model.slippage_points),
            "point_size": float(env.cost_model.point_size),
        },
        "tick_fill_slippage_points": float(env.tick_fill_slippage_points),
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
            "sl_updates": [
                {"price": float(t["price"]), "reason": t.get("reason")}
                for t in env.trade_log[before:]
                if t.get("type") == "sl_update"
            ],
        }
        records = [
            t
            for t in env.trade_log[before:]
            if t.get("type") not in ("sl_update", "order_submit", "order_fill", "open")
        ]
        if records:
            record = records[-1]
            row["close"] = {
                "type": record["type"],
                "reason": record.get("reason"),
                "price": float(record["price"]),
                "pnl": float(record["pnl"]),
            }
            closed = True
        steps.append(row)
        if done or truncated or env.position is None:
            break
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv on golden bars shaped to rise, fall back and hold, "
        "with the breakeven stop mode",
        "entry": entry,
        "steps": steps,
        "closed": closed,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
