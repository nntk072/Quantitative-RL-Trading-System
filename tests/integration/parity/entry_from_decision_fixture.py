"""Generator of the entry-from-decision whole-trade fixture (D-8, the real ``TradingEnv`` golden trade).

The decision inputs of the golden entry (the decision bar's swing low, the buffer, the reward ratio, the
approved risk budget, the equity, the modelled reserve, the sizing constants) and the fill bar's open and
raw spread, together with the golden trade rows. The Rust wiring builds the entry from the decision inputs
alone, then runs the whole trade through the one-bar function, and must reproduce the environment's
entry and every step. Regenerate with ``QRL_REGENERATE_ENTRY_FROM_DECISION_F64_FIXTURE=1``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from simulation.environment.env import (
    TradingEnv,  # noqa: F401  (type reference for the golden helper)
)
from tests.integration.parity.trade_lifecycle_fixture import (
    build_document as lifecycle_document,
)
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
    / "entry_from_decision_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_ENTRY_FROM_DECISION_F64_FIXTURE"


def build_document() -> dict[str, Any]:
    env = _make_env(seed=42)
    decision_idx = env.step_idx
    feat = env._feature_row_at(decision_idx)
    swing_low = env._finite(feat, "last_swing_low")
    fill_bar = env._bar_at(decision_idx + 1)
    env.step(1)
    assert swing_low is not None
    pos = env.position
    assert pos is not None
    decision = {
        "decision_swing_low": float(swing_low),
        "buffer": float(env.swing_buffer_pts),
        "rr": float(_req(pos.rr_ratio)),
        "approved_risk_usd": float(env._last_approved_risk_usd),
        "equity": float(env.account.equity),
        "execution_reserve_per_lot": float(env._modeled_execution_reserve_usd(1.0)),
        "contract_size": float(env.contract_size),
        "min_lot": float(env.min_lot),
        "max_lot": float(env.max_lot),
        "point_value": float(env.cost_model.point_value),
        "point_size": float(env.cost_model.point_size),
        "lot_step": 0.01,
        "fill_bar_open": float(fill_bar.open),
        "fill_bar_raw_spread": float(fill_bar.spread),
        "expected_entry_price": float(pos.entry_price),
        "expected_sl": float(_req(pos.sl_price)),
        "expected_tp": float(_req(pos.tp_price)),
        "expected_lots": float(pos.size),
    }
    trade = lifecycle_document()
    return {
        "version": 1,
        "source": "simulation.environment.env.TradingEnv golden trade: decision inputs, fill bar, and the whole trade",
        "decision": decision,
        "trade": trade,
    }


def _canonical(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(_canonical(build_document()), encoding="utf-8")
    print(f"wrote {FIXTURE}")
