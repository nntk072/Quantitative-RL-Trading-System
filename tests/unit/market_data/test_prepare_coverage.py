"""Command entry point of market_data.commands.prepare, run as __main__ with the pipeline stubbed."""

from __future__ import annotations

import runpy
import sys
from types import SimpleNamespace

import pandas as pd
import pytest


def test_prepare_entry_point_runs_the_pipeline_without_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_force: list[bool] = []
    cfg = SimpleNamespace(data=SimpleNamespace(raw_dir="raw", cache_dir="cache"))

    def fake_load_config(overrides: list[str]) -> SimpleNamespace:
        assert overrides == []
        return cfg

    def fake_run_pipeline(config: object, force: bool) -> dict[str, dict[str, pd.DataFrame]]:
        assert config is cfg
        seen_force.append(force)
        return {"US100.cash": {"M1": pd.DataFrame({"close": [1.0, 2.0]})}}

    monkeypatch.setattr("configuration.load_config", fake_load_config)
    monkeypatch.setattr("market_data.loading.run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(sys, "argv", ["prepare"])

    runpy.run_module("market_data.commands.prepare", run_name="__main__")

    assert seen_force == [False]
