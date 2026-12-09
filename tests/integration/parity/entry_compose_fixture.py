"""Generator of the composed entry fixture (D-8, the real ``TradingEnv`` entry on the golden tape).

For several equity and per-trade loss settings, opens the golden-trace long with action 1 and records the
decision inputs the entry reads (the decision bar's swing low, the buffer, the reward ratio, the approved
risk budget, the modelled reserve) and the entry it books (fill price, stop, target, lots, planned risk).
The Rust composition checks the stop and target geometry and the lot size from the recorded budget.
Regenerate with ``QRL_REGENERATE_ENTRY_COMPOSE_F64_FIXTURE=1``.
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
    / "entry_compose_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_ENTRY_COMPOSE_F64_FIXTURE"
EQUITIES = (50_000.0, 100_000.0, 300_000.0)
MAX_LOSSES = (50.0, 100.0, 250.0)


def _entry(equity: float, max_loss: float) -> dict[str, Any]:
    env = _make_env(seed=42)
    env.account.equity = equity
    env.account.balance = equity
    env.max_loss_per_trade_usd = max_loss
    decision_idx = env.step_idx
    feat = env._feature_row_at(decision_idx)
    swing_low = env._finite(feat, "last_swing_low")
    env.step(1)
    pos = env.position
    if pos is None:
        return {
            "equity": equity,
            "max_loss_per_trade_usd": max_loss,
            "decision_swing_low": None if swing_low is None else float(swing_low),
            "refused": True,
            "approved_risk_usd": float(env._last_approved_risk_usd),
        }
    return {
        "refused": False,
        "equity": equity,
        "max_loss_per_trade_usd": max_loss,
        "decision_swing_low": None if swing_low is None else float(swing_low),
        "buffer": float(env.swing_buffer_pts),
        "rr": float(_req(pos.rr_ratio)),
        "approved_risk_usd": float(env._last_approved_risk_usd),
        "execution_reserve_per_lot": float(env._modeled_execution_reserve_usd(1.0)),
        "contract_size": float(env.contract_size),
        "min_lot": float(env.min_lot),
        "max_lot": float(env.max_lot),
        "point_value": float(env.cost_model.point_value),
        "lot_step": 0.01,
        "entry_price": float(pos.entry_price),
        "sl": float(_req(pos.sl_price)),
        "tp": float(_req(pos.tp_price)),
        "lots": float(pos.size),
        "planned_risk_usd": float(_req(pos.planned_risk_usd)),
    }


def build_document() -> dict[str, Any]:
    entries = [_entry(e, m) for e in EQUITIES for m in MAX_LOSSES]
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv entry (action 1) on the golden tape, sizing and geometry",
        "entries": entries,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
