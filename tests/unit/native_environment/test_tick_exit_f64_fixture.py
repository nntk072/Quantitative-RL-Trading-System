"""The committed f64 tick-exit fixture equals a fresh run of the Python resolver (D-8.3)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.tick_exit_f64_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_tick_exit_fixture_equals_fresh_python_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_covers_stop_target_and_no_exit() -> None:
    scenarios = build_document()["scenarios"]
    kinds = {s["expected"]["kind"] for s in scenarios if s["expected"] is not None}
    assert kinds == {"sl", "tp"}
    assert any(s["expected"] is None for s in scenarios)
