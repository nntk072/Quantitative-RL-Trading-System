"""The committed trailing take-profit fixture equals the real TradingEnv runs (D-8.2)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.trailing_tp_tapes_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_trailing_tp_tapes_equal_fresh_trading_env_runs() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_trailing_target_moves_on_some_tapes() -> None:
    trades = build_document()["trades"]
    moves = [u for t in trades for s in t["steps"] for u in s["tp_updates"]]
    assert moves, "some trade moves its target"
