"""The committed NY session-boundary fixture equals the real TradingEnv calendar (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.ny_boundary_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_ny_boundary_equals_fresh_trading_env_calendar() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_last_ny_bar_is_the_only_boundary_on_the_golden_tape() -> None:
    document = build_document()
    flags = [b["boundary"] for b in document["boundaries"]]
    assert flags[-1] is True and not any(flags[:-1]), flags
