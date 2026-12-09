"""The committed multi-level target whole-trade fixture equals the real TradingEnv run (D-8.2)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.multi_tp_trade_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_multi_tp_trade_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_a_partial_leg_trailing_target_moves_and_a_session_end_close_occur() -> None:
    steps = build_document()["steps"]
    closes = [c for s in steps for c in s["closes"]]
    reasons = [c["reason"] for c in closes]
    assert "structure_tp1" in reasons, reasons
    assert any(c["reason"] == "session_end" for c in closes), reasons
    moves = [
        u for s in steps for u in s["tp_updates"] if u["reason"] == "new_confirmed_favorable_swing"
    ]
    assert len(moves) >= 2, moves
