"""Generator of the multi-level target whole-trade fixture (D-8.2, the real ``TradingEnv``).

A shaped tape (rise twelve points, fall back to three, hold) with three target slots at entry + 6, +10
and +16, fractions (0.5, 0.25, 0.25), the trailing stop mode and the trailing take-profit mode set
explicitly. The environment partial-closes slot 1 and slot 2, moves the final target on a confirmed
swing, and closes the remainder at session end. For every step the fixture records the bar, quote,
slot prices and hit mask after the step, the size, the stop, the target updates, every close record,
equity and balance. Regenerate with ``QRL_REGENERATE_MULTI_TP_TRADE_F64_FIXTURE=1``.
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
    / "multi_tp_trade_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_MULTI_TP_TRADE_F64_FIXTURE"
MAX_STEPS = 200
LEG_FRACTIONS = (0.5, 0.25, 0.25)


def _env() -> TradingEnv:
    bars = _make_deterministic_bars()
    shape = np.zeros(len(bars))
    shape[62:72] = np.linspace(0, 12, 10)
    shape[72:78] = np.linspace(12, 3, 6)
    shape[78:] = 3.0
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
    env.allow_agent_tp_mode = True
    return env


def _slots(pos: Any) -> list[float | None]:
    return [
        None if getattr(pos, f"tp{s}_price") is None else float(getattr(pos, f"tp{s}_price"))
        for s in (1, 2, 3)
    ]


def build_document() -> dict[str, Any]:
    env = _env()
    env.step(1)
    pos = env.position
    assert pos is not None
    pos.sl_mode = "trailing"
    pos.tp_mode = "trailing"
    entry_price = float(pos.entry_price)
    pos.tp1_price = entry_price + 6.0
    pos.tp2_price = entry_price + 10.0
    pos.tp3_price = entry_price + 16.0
    pos.tp_lot_fractions = LEG_FRACTIONS
    pos.tp_initial_size = pos.size
    entry = {
        "entry_price": entry_price,
        "size": float(pos.size),
        "initial_size": float(pos.initial_size or pos.size),
        "tp_initial_size": float(pos.tp_initial_size),
        "tp_lot_fractions": list(LEG_FRACTIONS),
        "ema_runner_fraction": float(pos.ema_runner_fraction),
        "sl": float(_req(pos.sl_price)),
        "sl_initial": float(_req(pos.sl_initial_price)),
        "tp_slots": _slots(pos),
        "tp_hit_mask": int(pos.tp_hit_mask),
        "entry_ns": int(pd.Timestamp(cast(Any, _req(pos.entry_timestamp))).value),
        "entry_atr": float(pos.entry_atr or 0.0),
        "planned_risk_usd": float(pos.planned_risk_usd or 0.0),
        "balance": float(env.account.balance),
        "mfe": float(pos.mfe),
        "mae": float(pos.mae),
        "best": float(pos.best_favorable),
        "stale": int(pos.stale_counter),
        "last_progress": float(pos.last_progress_favorable),
        "sl_buffer_pts": float(env.sl_buffer_pts),
        "tp_alpha": float(env.tp_breakeven_alpha),
        "point_size": float(env.cost_model.point_size),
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
        feat = env._feature_row_at(idx)
        swing_low = env._finite(feat, "last_swing_low")
        swing_high = env._finite(feat, "last_swing_high")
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
            "swing_low": None if swing_low is None else float(swing_low),
            "swing_high": None if swing_high is None else float(swing_high),
            "equity_after": float(env.account.equity),
            "balance_after": float(env.account.balance),
            "open_after": env.position is not None,
            "size_after": None if env.position is None else float(env.position.size),
            "sl_after": None if env.position is None else float(_req(env.position.sl_price)),
            "slots_after": None if env.position is None else _slots(env.position),
            "hit_mask_after": None if env.position is None else int(env.position.tp_hit_mask),
            "sl_updates": [
                {"price": float(t["price"]), "reason": t.get("reason")}
                for t in new
                if t.get("type") == "sl_update"
            ],
            "tp_updates": [
                {"slot": int(t["tp_slot"]), "price": float(t["price"]), "reason": t.get("reason")}
                for t in new
                if t.get("type") == "tp_update"
            ],
            "closes": [
                {
                    "type": t["type"],
                    "reason": t.get("reason"),
                    "price": float(t["price"]),
                    "pnl": float(t["pnl"]),
                    "size": None if t.get("size") is None else float(t["size"]),
                }
                for t in new
                if t.get("type")
                in (
                    "tp_partial_close",
                    "tp_close",
                    "stop_close",
                    "eod_close",
                    "forced_close",
                    "close",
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
        "source": "simulation.environment.env.TradingEnv on the shaped tape with three target slots and the trailing modes",
        "entry": entry,
        "steps": steps,
        "closed": closed,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
