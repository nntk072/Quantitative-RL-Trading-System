"""The committed entry geometry fixture equals the real trading.risk.sizing functions (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.entry_geometry_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_entry_geometry_equals_fresh_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_has_accepted_and_refused_structures_for_both_sides() -> None:
    cases = build_document()["cases"]
    assert any(c["side"] == 1 and not c["expected"]["refused"] for c in cases)
    assert any(c["side"] == -1 and not c["expected"]["refused"] for c in cases)
    assert any(c["expected"]["refused"] for c in cases)
