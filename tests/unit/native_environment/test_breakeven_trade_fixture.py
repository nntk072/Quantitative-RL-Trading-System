"""The committed breakeven whole-trade fixture equals the real TradingEnv run (D-8.2)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.breakeven_trade_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_breakeven_trade_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_breakeven_moves_the_stop_and_the_trade_is_stopped_out() -> None:
    document = build_document()
    moves = [
        u for s in document["steps"] for u in s["sl_updates"] if u["reason"] == "breakeven_trigger"
    ]
    assert len(moves) == 1, moves
    assert document["closed"]
    assert any(
        isinstance(s.get("close"), dict) and s["close"]["reason"] == "structure_sl"
        for s in document["steps"]
    )
