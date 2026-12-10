"""Generator of the swing-trail whole-trade fixture (D-8.2, the real ``TradingEnv`` on the golden tape).

The entry's stop mode is ``trailing`` (the agent's stop-mode choice). On the golden tape the confirmed
swing trail tightens the stop four times before the session-end close. For every step the fixture
records the bar, the quote, the swing features the environment reads for the trail, the stop after the
step, the stop-move records, equity and balance, and the close. Regenerate with
``QRL_REGENERATE_TRAILING_TRADE_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar, cast

import pandas as pd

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
    / "trailing_trade_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_TRAILING_TRADE_F64_FIXTURE"
MAX_STEPS = 200


def build_document() -> dict[str, Any]:
    env = _make_env(seed=42)
    env.step(1)
    pos = env.position
    assert pos is not None
    pos.sl_mode = "trailing"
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
        "sl_buffer_pts": float(env.sl_buffer_pts),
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
        "source": "simulation.environment.env.TradingEnv on the golden tape with the trailing stop mode",
        "entry": entry,
        "steps": steps,
        "closed": closed,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
