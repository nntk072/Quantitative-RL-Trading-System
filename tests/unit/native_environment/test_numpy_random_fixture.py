"""The committed numpy random fixture equals a fresh run of numpy."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.numpy_random_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_numpy_random_fixture_equals_fresh_numpy_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed["event_keyed"] == document["event_keyed"]
    assert committed["integers"] == document["integers"]
    assert committed["seed_sequence"] == document["seed_sequence"]
