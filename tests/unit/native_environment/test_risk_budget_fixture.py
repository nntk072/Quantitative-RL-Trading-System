"""The committed risk budget fixture equals the real budget functions (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.risk_budget_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_risk_budget_equals_fresh_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_each_cap_binds_on_some_case() -> None:
    cases = build_document()["cases"]
    binds = {"requested": 0, "loss": 0, "guard": 0}
    for c in cases:
        e = c["expected"]
        if e["approved"] == e["requested"]:
            binds["requested"] += 1
        if e["approved"] == max(0.0, c["max_loss_per_trade_usd"]):
            binds["loss"] += 1
        if e["approved"] == e["guard_limit"]:
            binds["guard"] += 1
    assert all(v > 0 for v in binds.values()), binds
