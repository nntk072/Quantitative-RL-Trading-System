"""The committed composed entry fixture equals the real TradingEnv entries (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.entry_compose_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_entry_compose_equals_fresh_trading_env_entries() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_settings_change_the_lot_size() -> None:
    lots = {round(e["lots"], 2) for e in build_document()["entries"] if not e["refused"]}
    assert len(lots) >= 3, lots
    assert any(e["refused"] for e in build_document()["entries"])
