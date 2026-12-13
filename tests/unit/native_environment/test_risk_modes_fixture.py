"""The committed risk budget modes fixture equals the real environment method (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.risk_modes_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_risk_modes_equal_fresh_trading_env_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_every_mode_occurs() -> None:
    modes = {c["mode"] for c in build_document()["cases"]}
    assert modes == {"fixed", "dollar_band", "dynamic"}, modes
