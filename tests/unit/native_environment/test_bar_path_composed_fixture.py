"""The committed bar-range composed fixture equals a fresh run of the real TradingEnv (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.bar_path_composed_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_bar_path_fixture_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_has_closes_on_both_levels_and_the_bar_path() -> None:
    scenarios = build_document()["scenarios"]
    closed = [s for s in scenarios if s["expected"]["closed"]]
    assert closed, "some bars must reach a level"
    assert {s["expected"]["kind"] for s in closed} == {"stop_close", "tp_close"}
