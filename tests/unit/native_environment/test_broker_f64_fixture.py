"""The committed f64 broker fixture equals a fresh run of the Python broker (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.broker_f64_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_broker_fixture_equals_fresh_python_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_covers_every_result_kind() -> None:
    document = build_document()
    kinds = {result["status"] for case in document["cases"] for result in case["results"]}
    assert {"opened", "refused", "marked", "closed", "error"} <= kinds
