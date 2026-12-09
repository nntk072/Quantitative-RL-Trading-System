"""The committed guard fixture equals a fresh run of the real TradingEnv guards (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.guards_f64_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_guard_fixture_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_covers_every_guard_reason_and_survival() -> None:
    scenarios = build_document()["scenarios"]
    reasons = {s["expected"]["reason"] for s in scenarios if s["expected"]["closed"]}
    assert {"max_age", "eod_max_loss", "stale"} <= reasons, reasons
    assert any(not s["expected"]["closed"] for s in scenarios)
