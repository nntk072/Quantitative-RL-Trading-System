"""The committed PO3 non-legacy modes fixture equals a fresh run of the real ``context_direction``."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.po3_modes_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_po3_modes_equal_fresh_strategy_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)
