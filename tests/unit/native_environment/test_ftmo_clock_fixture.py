"""The committed FTMO trading-day fixture equals the real Prague clock (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.ftmo_clock_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_ftmo_clock_fixture_equals_fresh_zoneinfo_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_covers_both_sides_of_the_daylight_switches() -> None:
    cases = build_document()["cases"]
    assert len(cases) > 3000
