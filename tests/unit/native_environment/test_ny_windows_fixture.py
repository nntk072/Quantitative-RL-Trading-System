"""The committed session-window fixture equals the real environment calendar for each window (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.ny_windows_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_ny_windows_equal_fresh_trading_env_calendar() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_windows_are_distinct() -> None:
    windows = build_document()["windows"]
    assert len({len(w["indices"]) for w in windows}) >= 3
