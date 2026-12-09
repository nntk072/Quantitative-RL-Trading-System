"""The committed peak trailing-drawdown fixture equals a fresh run of the real TradingEnv (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.peak_dd_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_peak_dd_fixture_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_fires_with_and_without_a_position_and_stays_quiet_below_the_limit() -> None:
    scenarios = build_document()["scenarios"]
    assert any(s["expected"]["fired"] and s["expected"]["closed"] for s in scenarios)
    assert any(s["expected"]["fired"] and not s["expected"]["closed"] for s in scenarios)
    assert any(not s["expected"]["fired"] for s in scenarios)
