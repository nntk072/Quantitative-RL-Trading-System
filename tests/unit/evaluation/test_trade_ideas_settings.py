from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from evaluation.trade_ideas.settings import TradeIdeaSettings, TradeIdeaStudy, hhmm, wall_clock

REPO_ROOT = Path(__file__).resolve().parents[3]


def _settings() -> TradeIdeaSettings:
    return TradeIdeaSettings.from_config(
        cast(DictConfig, OmegaConf.load(REPO_ROOT / "config" / "base" / "default.yaml")),
        TradeIdeaStudy.from_yaml(REPO_ROOT / "config" / "research" / "trade_idea_periods.yaml"),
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


def test_exposed_period_is_the_one_the_study_names() -> None:
    assert _settings().exposed_period == "TEST"


def test_base_config_carries_no_study_periods() -> None:
    section = OmegaConf.load(
        REPO_ROOT / "config" / "base" / "default.yaml"
    ).evaluation.trade_idea_report
    assert not {"periods", "report_years", "sample_orders", "evidence_note"} & set(section)


def test_restricted_study_keeps_one_period_with_its_report_year_and_orders() -> None:
    study = TradeIdeaStudy.from_yaml(
        REPO_ROOT / "config" / "research" / "trade_idea_periods.yaml", period="TRAIN"
    )
    assert list(study.periods) == ["TRAIN"]
    assert study.report_years == (2025,)
    assert list(study.sample_order) == [2025]
    assert study.exposed_period == "TEST"


def test_study_file_must_name_a_period_as_exposed(tmp_path: Path) -> None:
    text = (REPO_ROOT / "config" / "research" / "trade_idea_periods.yaml").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "study.yaml"
    path.write_text(
        text.replace("exposed_period: TEST", "exposed_period: HOLDOUT"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="exposed_period"):
        TradeIdeaStudy.from_yaml(path)


def test_period_names_and_notes_come_from_the_configured_dates() -> None:
    # Dates well after the registered study: nothing in the settings may name a year or a period.
    settings = replace(
        _settings(),
        periods={
            "TRAIN": (pd.Timestamp("2027-01-04"), pd.Timestamp("2028-01-01")),
            "HOLDOUT": (pd.Timestamp("2028-01-03"), pd.Timestamp("2028-06-01")),
        },
        exposed_period="HOLDOUT",
    )
    assert settings.exposed_period == "HOLDOUT"
    assert settings.period_slug("TRAIN") == "train2027"
    assert settings.period_label("HOLDOUT") == "holdout period, 2028-01-03 to 2028-05-31"
    assert settings.period_note("TRAIN") is None
    assert settings.period_note("HOLDOUT") == settings.evidence_note
