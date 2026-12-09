"""The committed composed-exit fixture equals a fresh run of the real TradingEnv (D-8 composition)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.composed_exit_f64_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_composed_exit_fixture_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_every_scenario_closes_on_the_tick_and_both_kinds_occur() -> None:
    scenarios = build_document()["scenarios"]
    assert all(s["expected"]["closed"] for s in scenarios)
    kinds = {s["expected"]["kind"] for s in scenarios}
    assert kinds == {"stop_close", "tp_close"}, kinds
