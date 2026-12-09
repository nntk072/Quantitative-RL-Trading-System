"""The committed non-golden trade fixture equals the real TradingEnv runs (D-8.2)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.random_tape_trades_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_random_tape_trades_equal_fresh_trading_env_runs() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_every_tape_opens_a_trade_and_closes_it() -> None:
    trades = build_document()["trades"]
    assert len(trades) == 12
    assert all(t["closed"] for t in trades)


def test_volatile_tapes_hit_a_stop_and_a_target() -> None:
    volatile = build_document()["volatile_trades"]
    closes = [c for trade in volatile for step in trade["steps"] for c in step["closes"]]
    kinds = {c["type"] for c in closes}
    assert "stop_close" in kinds, kinds
    assert "tp_close" in kinds, kinds
