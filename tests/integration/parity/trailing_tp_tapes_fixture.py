"""Generator of the trailing take-profit fixture on volatile tapes (D-8.2, the real ``TradingEnv``).

On each volatile tape the entry's take-profit mode is ``trailing`` (allow_agent_tp_mode on) and the stop
mode is ``fixed``. The single target sits in slot 3 and the environment moves it outward on confirmed
swing highs before the stop, the target or the session end closes the trade. The fixture records each
trade's entry state and every step's bar, quotes, swing high, the target after the step, the target
updates, the closes, equity and balance. Regenerate with ``QRL_REGENERATE_TRAILING_TP_TAPES_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar, cast

import pandas as pd

from simulation.environment.env import TradingEnv
from tests.integration.parity.random_tape_trades_fixture import (
    VOLATILE_SCALE,
    VOLATILE_SEEDS,
    _bars,
)
from tests.unit.simulation.test_environment.test_trading_env_golden_traces import _make_features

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
    / "trailing_tp_tapes_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_TRAILING_TP_TAPES_F64_FIXTURE"
MAX_STEPS = 200


def _trade(seed: int) -> dict[str, Any] | None:
    bars = _bars(seed, scale=VOLATILE_SCALE)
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
    env.step(1)
    pos = env.position
    if pos is None:
        return None
    pos.sl_mode = "fixed"
    pos.tp_mode = "trailing"
    entry = {
        "seed": seed,
        "entry_price": float(pos.entry_price),
        "size": float(pos.size),
        "sl": float(_req(pos.sl_price)),
        "sl_initial": float(_req(pos.sl_initial_price)),
        "tp3": float(_req(pos.tp3_price)),
        "entry_ns": int(pd.Timestamp(cast(Any, _req(pos.entry_timestamp))).value),
        "entry_atr": float(pos.entry_atr or 0.0),
        "planned_risk_usd": float(pos.planned_risk_usd or 0.0),
        "balance": float(env.account.balance),
        "mfe": float(pos.mfe),
        "mae": float(pos.mae),
        "best": float(pos.best_favorable),
        "stale": int(pos.stale_counter),
        "last_progress": float(pos.last_progress_favorable),
        "point_size": float(env.cost_model.point_size),
        "tp_alpha": float(env.tp_breakeven_alpha),
        "sl_buffer_pts": float(env.sl_buffer_pts),
        "entry_sl_ref_price": None
        if pos.entry_sl_ref_price is None
        else float(pos.entry_sl_ref_price),
        "entry_last_swing_high": None
        if pos.entry_last_swing_high is None
        else float(pos.entry_last_swing_high),
        "entry_last_swing_low": None
        if pos.entry_last_swing_low is None
        else float(pos.entry_last_swing_low),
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
        swing_high = env._finite(feat, "last_swing_high")
        swing_low = env._finite(feat, "last_swing_low")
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
            "swing_high": None if swing_high is None else float(swing_high),
            "swing_low": None if swing_low is None else float(swing_low),
            "tp_price_after": None
            if env.position is None or env.position.tp_price is None
            else float(env.position.tp_price),
            "equity_after": float(env.account.equity),
            "balance_after": float(env.account.balance),
            "open_after": env.position is not None,
            "sl_after": None if env.position is None else float(_req(env.position.sl_price)),
            "sl_mode_after": None if env.position is None else str(env.position.sl_mode),
            "tp3_after": None
            if env.position is None or env.position.tp3_price is None
            else float(env.position.tp3_price),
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
    return {"entry": entry, "steps": steps, "closed": closed}


def build_document() -> dict[str, Any]:
    trades = [t for t in (_trade(seed) for seed in VOLATILE_SEEDS) if t is not None]
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv on volatile tapes with the trailing take-profit mode",
        "trades": trades,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
