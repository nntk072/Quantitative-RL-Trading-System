"""The committed zero-latency tick execution fixture equals a fresh run of the real resolution."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.tick_execution_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_tick_execution_fixture_equals_fresh_resolution() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == json.loads(_canonical(document))
