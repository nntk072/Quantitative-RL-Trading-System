"""The committed PO3 legacy direction fixture equals a fresh run of the real ``PO3IFVGStrategy``."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.po3_direction_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_po3_direction_equals_fresh_strategy_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)
