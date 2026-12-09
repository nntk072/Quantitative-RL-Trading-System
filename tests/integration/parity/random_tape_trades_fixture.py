"""Generator of the non-golden whole-trade fixture (D-8.2, the real ``TradingEnv`` on random tapes).

Twelve tapes with the golden structure but different random walks (seeds 101 to 112). On each, the
environment opens a long at the golden entry bar and steps with no further action to the session-end
close. The fixture records each trade's entry state and every step's bar, quote, equity, balance and
close, for the Rust lifecycle to replay. Regenerate with ``QRL_REGENERATE_RANDOM_TAPE_TRADES_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd

from simulation.environment.env import TradingEnv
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
    / "random_tape_trades_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_RANDOM_TAPE_TRADES_F64_FIXTURE"
SEEDS = range(101, 113)
# Wider random walk: these seeds hit a stop or a target before the session end.
VOLATILE_SEEDS = (101, 103, 106, 107, 109, 113, 123, 130)
VOLATILE_SCALE = 4.0
MAX_STEPS = 200


def _bars(seed: int, count: int = 120, scale: float = 1.0) -> pd.DataFrame:
    index = pd.date_range("2025-01-06 16:30", periods=count, freq="1min", tz="Etc/GMT-3")
    rng = np.random.default_rng(seed)
    close = 20000.0 + np.cumsum(rng.normal(0, scale, count))
    frame = pd.DataFrame(
        {
            "open": close - rng.uniform(0.1, 0.5, count),
            "high": close + rng.uniform(0.1, 1.0, count),
            "low": close - rng.uniform(0.1, 1.0, count),
            "close": close,
            "tickvol": rng.integers(10, 100, count),
            "volume": rng.integers(1000, 5000, count),
            "vol": 0,
            "spread": 0.6,
            "gap_flag": False,
            "session_id": (
                pd.Series(index).dt.floor("D").astype(np.int64) // 86400000000000
            ).values,
        },
        index=index,
    )
    frame.index.name = "datetime"
    return frame


def _trade(seed: int, scale: float = 1.0) -> dict[str, Any] | None:
    bars = _bars(seed, scale=scale)
    env = TradingEnv(
        bars=bars,
        features=_make_features(bars),
        obs_window=10,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
    )
    env.reset(seed=42)
    env.step(1)
    pos = env.position
    if pos is None:
        return None
    entry = {
        "seed": seed,
        "entry_price": float(pos.entry_price),
        "size": float(pos.size),
        "sl": float(_req(pos.sl_price)),
        "sl_initial": float(_req(pos.sl_initial_price)),
        "tp": float(_req(pos.tp_price)),
        "entry_ns": int(pd.Timestamp(cast(Any, _req(pos.entry_timestamp))).value),
        "entry_atr": float(pos.entry_atr or 0.0),
        "planned_risk_usd": float(pos.planned_risk_usd or 0.0),
        "balance": float(env.account.balance),
        "mfe": float(pos.mfe),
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
    trades = [t for t in (_trade(seed) for seed in SEEDS) if t is not None]
    volatile = [
        t for t in (_trade(seed, VOLATILE_SCALE) for seed in VOLATILE_SEEDS) if t is not None
    ]
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv on random tapes with the golden structure, long trades to session end",
        "trades": trades,
        "volatile_trades": volatile,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
