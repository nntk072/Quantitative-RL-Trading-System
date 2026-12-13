"""The committed f64 bar-exit fixture equals a fresh run of the Python methods (D-8.3b)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.bar_exit_f64_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_bar_exit_fixture_equals_fresh_python_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_covers_untriggered_and_fallback_quotes() -> None:
    scenarios = build_document()["scenarios"]
    assert any(s["expected"]["untriggered"] is None for s in scenarios)
    assert any(s["expected"]["untriggered"] is not None for s in scenarios)
    assert any(s["bar"]["raw_spread"] is None for s in scenarios)
    assert any(s["expected"]["untriggered"] == {"error": "tick_book_required"} for s in scenarios)
