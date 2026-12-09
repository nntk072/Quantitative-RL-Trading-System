"""The committed breach-handling fixture equals a fresh run of the real TradingEnv (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.breach_composed_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_breach_fixture_equals_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_has_breaches_with_and_without_a_forced_close() -> None:
    scenarios = build_document()["scenarios"]
    breached = [s for s in scenarios if s["expected"]["reason"] is not None]
    assert any(s["expected"]["closed"] for s in breached)
    assert any(not s["expected"]["closed"] for s in breached)
    assert any(s["expected"]["reason"] is None for s in scenarios)
