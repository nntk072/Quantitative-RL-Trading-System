"""The committed f64 stop-management fixture equals a fresh run of the Python functions (D-8.4)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.stop_management_f64_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_stop_management_fixture_equals_fresh_python_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_covers_values_and_refusals_for_every_function() -> None:
    cases = build_document()["cases"]
    for kind in ("swing", "tight", "breakeven"):
        assert any(c["kind"] == kind and c["expected"]["error"] for c in cases), kind
        assert any(c["kind"] == kind and c["expected"]["value"] is not None for c in cases), kind
