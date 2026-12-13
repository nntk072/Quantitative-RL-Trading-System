"""The committed legacy clock fixture equals the real session_reference_index (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.legacy_clock_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_legacy_clock_equals_fresh_run() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV.split("=")[0]) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_both_models_convert_and_refuse() -> None:
    cases = build_document()["cases"]
    for model in ("europe_helsinki", "ftmo_mt5_us_dst"):
        mine = [c for c in cases if c["model"] == model]
        assert any(c["expected"]["refused"] for c in mine), model
        assert any(not c["expected"]["refused"] for c in mine), model
