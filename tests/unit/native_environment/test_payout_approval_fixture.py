"""The committed repeated-payout approval fixture equals the real approve_dynamic_risk (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.payout_approval_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_payout_approval_equals_fresh_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_reserve_and_the_caps_bind_on_some_cases() -> None:
    cases = build_document()["cases"]
    assert any(c["expected"]["approved"] == 0.0 for c in cases)
    assert any(c["expected"]["approved"] > 0.0 for c in cases)
