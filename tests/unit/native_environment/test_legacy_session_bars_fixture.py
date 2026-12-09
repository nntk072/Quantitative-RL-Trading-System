"""The committed legacy-clock session bars equal the environment resolver (D-8)."""

from __future__ import annotations

import json
import os

from tests.unit.native_environment.legacy_session_bars_fixture import (
    FIXTURE,
    REGENERATE_ENV,
    _canonical,
    build_document,
)


def test_committed_legacy_session_bars_equal_fresh_environment_resolver() -> None:
    document = build_document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(_canonical(document), encoding="utf-8")
    assert FIXTURE.exists(), "fixture missing; regenerate with the environment variable"
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _canonical(committed) == _canonical(document)


def test_the_models_are_recorded() -> None:
    models = build_document()["models"]
    assert set(models) == {"europe_helsinki", "ftmo_mt5_us_dst"}
