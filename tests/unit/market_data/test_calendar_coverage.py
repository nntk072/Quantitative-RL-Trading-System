"""Module entry point of market_data.news.calendar when run as __main__."""

from __future__ import annotations

import runpy
import sys

import pytest


def test_calendar_module_entry_point_exits_through_system_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["calendar", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("market_data.news.calendar", run_name="__main__")

    assert exc_info.value.code == 0
    assert "--bea-ics" in capsys.readouterr().out
