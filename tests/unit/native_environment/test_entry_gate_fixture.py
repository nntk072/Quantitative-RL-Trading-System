"""The committed entry-gate fixture equals a fresh run of the real ``_prepare_action_intent``."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.entry_gate_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_entry_gate_fixture_equals_fresh_prepare_action_intent_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)
