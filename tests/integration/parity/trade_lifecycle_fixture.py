"""Generator of the whole-trade lifecycle fixture (D-8.2, the real ``TradingEnv`` on the golden tape).

Opens the golden-trace long, then steps the real environment with no further action until the position
closes or the tape ends. For every step it records the bar (OHLC, raw spread), the executable quote the
environment marks at, the equity after the step, and the close it booked, if any. The Rust lifecycle
replays the same bars from the entry and must reproduce each step's equity and the close.
Regenerate with ``QRL_REGENERATE_TRADE_LIFECYCLE_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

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
    / "trade_lifecycle_v1.json"
)
GUARD_FIXTURE = FIXTURE.with_name("trade_lifecycle_guard_v1.json")
# A limit the golden trade breaches: its close is a production adverse-cut guard exit (D-66).
GUARD_MAX_LOSS_USD = 1.0
REGENERATE_ENV = "QRL_REGENERATE_TRADE_LIFECYCLE_F64_FIXTURE"
MAX_STEPS = 400


def build_guard_document() -> dict[str, Any]:
    return build_document(max_loss_usd=GUARD_MAX_LOSS_USD)


def build_document(max_loss_usd: float | None = None) -> dict[str, Any]:
    env = _make_env(seed=42)
    if max_loss_usd is not None:
        env._eod_max_loss_usd = float(max_loss_usd)
        env._eod_respect_planned_risk = False
    env.step(1)
    pos = env.position
    assert pos is not None
    entry = {
        "entry_price": float(pos.entry_price),
        "size": float(pos.size),
        "sl": float(_req(pos.sl_price)),
        "tp": float(_req(pos.tp_price)),
        "entry_bar_idx": int(env.step_idx),
        "entry_time_ns": int(env._bar_time(env.step_idx).value),
        "balance": float(env.account.balance),
        "contract_size": float(env.contract_size),
        "point_value": float(env.cost_model.point_value),
        "commission_per_lot": float(env.cost_model.commission_per_lot),
        "entry_ns": int(env._bar_time(env.step_idx).value)
        if pos.entry_timestamp is None
        else int(__import__("pandas").Timestamp(pos.entry_timestamp).value),
        "entry_atr": float(pos.entry_atr or 0.0),
        "planned_risk_usd": float(pos.planned_risk_usd or 0.0),
        "last_progress": float(pos.last_progress_favorable),
        "stale": int(pos.stale_counter),
        "mfe": float(pos.mfe),
        "mae": float(pos.mae),
        "best": float(pos.best_favorable),
        "guard": {
            "max_age_hours": float(env._eod_max_age_hours),
            "stale_bars": int(env._eod_stale_bars),
            "progress_atr": float(env._eod_progress_atr),
            "max_loss_usd": float(env._eod_max_loss_usd),
            "respect_planned_risk": bool(env._eod_respect_planned_risk),
            "planned_risk_mult": float(env._eod_planned_risk_mult),
        },
        "sl_mode": pos.sl_mode,
        "cost": {
            "spread_points": float(env.cost_model.spread_points),
            "slippage_points": float(env.cost_model.slippage_points),
            "point_size": float(env.cost_model.point_size),
        },
        "tick_fill_slippage_points": float(env.tick_fill_slippage_points),
    }
    steps: list[dict[str, Any]] = []
    closed_record: dict[str, Any] | None = None
    for _ in range(MAX_STEPS):
        if env.position is None:
            break
        idx = env.step_idx
        bar = env._bar_at(idx)
        bid, ask = env._bar_quote(bar)
        trades_before = len(env.trade_log)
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
        }
        new_records = env.trade_log[trades_before:]
        if new_records:
            record = new_records[-1]
            row["close"] = {
                "type": record["type"],
                "reason": record.get("reason"),
                "price": float(record["price"]),
                "pnl": float(record["pnl"]),
            }
            closed_record = row["close"]
            if max_loss_usd is not None:
                # The guard exit's fill is the next bar's open quote; the replay needs that bar as a fill input.
                following = env._bar_at(idx + 1)
                row["next_bar"] = {
                    "open": float(following.open),
                    "raw_spread": float(following.spread),
                }
        steps.append(row)
        if done or truncated or env.position is None:
            break
    source = (
        "simulation.environment.env.TradingEnv step(0) on a golden-trace long opened by step(1)"
    )
    if max_loss_usd is not None:
        source += f"; adverse-cut limit {float(max_loss_usd)} USD, respect_planned_risk off"
    return {
        "version": 1,
        "source": source,
        "entry": entry,
        "steps": steps,
        "closed": closed_record is not None,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
    GUARD_FIXTURE.write_text(_canonical(build_guard_document()), encoding="utf-8")
    print(f"wrote {GUARD_FIXTURE}")
