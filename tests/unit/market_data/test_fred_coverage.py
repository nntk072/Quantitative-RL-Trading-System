"""Module entry point of market_data.news.fred when run as __main__."""

from __future__ import annotations

import runpy
import sys

import pytest


def test_fred_module_entry_point_exits_through_system_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["fred", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("market_data.news.fred", run_name="__main__")

    assert exc_info.value.code == 0
    assert "--out" in capsys.readouterr().out
