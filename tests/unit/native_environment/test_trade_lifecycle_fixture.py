"""The committed whole-trade lifecycle fixture equals the real TradingEnv run (D-8.2)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.trade_lifecycle_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_trade_lifecycle_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_golden_trade_closes_and_records_steps() -> None:
    document = build_document()
    assert document["steps"], "the trade must step through bars"
    assert document["closed"], "the golden trade closes before the tape ends"
