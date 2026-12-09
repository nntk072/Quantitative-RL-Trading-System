"""The committed take-profit breakeven whole-trade fixture equals the real TradingEnv run (D-8.2)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.tp_breakeven_trade_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_tp_breakeven_trade_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_target_moves_once_and_the_trade_closes_on_it() -> None:
    document = build_document()
    moves = [u for s in document["steps"] for u in s["tp_updates"]]
    assert len(moves) == 1, moves
    assert document["steps"][-1]["close"]["reason"] == "structure_tp3"
