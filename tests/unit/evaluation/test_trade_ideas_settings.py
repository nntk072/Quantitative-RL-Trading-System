from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from evaluation.trade_ideas.settings import TradeIdeaSettings, hhmm, wall_clock

REPO_ROOT = Path(__file__).resolve().parents[3]


def _settings() -> TradeIdeaSettings:
    return TradeIdeaSettings.from_config(
        cast(DictConfig, OmegaConf.load(REPO_ROOT / "config" / "base" / "default.yaml"))
    )


def test_signal_window_opens_after_the_skip_and_closes_at_session_end() -> None:
    settings = _settings()
    # Session 08:30 Chicago, skip 10 minutes, close 15:00.
    assert settings.signal_window == (8 * 60 + 40, 15 * 60)


def test_wall_clock_reads_utc_instants_on_the_exchange_clock() -> None:
    stamps = pd.DatetimeIndex(["2026-01-05 14:40:00"], tz="UTC")
    labels = wall_clock(stamps, "America/Chicago")
    assert (labels.hour[0], labels.minute[0]) == (8, 40)
    assert labels.tz is None


def test_hhmm_converts_clock_text_to_minutes() -> None:
    assert hhmm("23:00") == 23 * 60
    assert hhmm("08:05") == 8 * 60 + 5


def test_period_end_is_exclusive() -> None:
    settings = _settings()
    wall = pd.DatetimeIndex(
        ["2025-01-01 23:59", "2025-01-02 00:00", "2025-12-31 23:59", "2026-01-01 00:00"]
    )
    assert settings.in_period(wall, "TRAIN").tolist() == [False, True, True, False]


def test_in_any_period_is_the_union_of_periods() -> None:
    settings = replace(
        _settings(),
        periods={
            "A": (pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")),
            "B": (pd.Timestamp("2025-02-02"), pd.Timestamp("2025-02-03")),
        },
    )
    wall = pd.DatetimeIndex(["2025-01-02 10:00", "2025-01-20 10:00", "2025-02-02 10:00"])
    assert settings.in_any_period(wall).tolist() == [True, False, True]
