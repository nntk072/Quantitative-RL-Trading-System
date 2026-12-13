"""The committed guardrail fixture equals a fresh run of the real guardrail code (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.guardrails_f64_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_guardrail_fixture_equals_fresh_python_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_fixture_covers_every_reason_and_both_daily_bases() -> None:
    cases = build_document()["cases"]
    reasons = {c["expected"]["reason"] for c in cases}
    assert {None, "trailing_dd", "max_drawdown", "daily_loss"} <= reasons, reasons
    bases = {c["account"]["daily_pnl_basis_override"] for c in cases}
    assert bases == {None, "ftmo_midnight_balance"}, bases
