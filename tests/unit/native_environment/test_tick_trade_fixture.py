"""The committed tick-mode whole-trade fixture equals the real TradingEnv run (D-8.2)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.tick_trade_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_tick_trade_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_trade_is_stopped_out_on_a_tick() -> None:
    document = build_document()
    closes = [c for s in document["steps"] for c in s["closes"]]
    assert closes and closes[-1]["reason"] == "structure_sl", closes
    assert closes[-1]["fill_quote_source"] == "tick", closes[-1]
