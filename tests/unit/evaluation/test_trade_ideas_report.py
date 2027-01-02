from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from evaluation.trade_ideas.descriptions import DESCRIPTIONS, DISPLAY_NAMES, SKETCHES
from evaluation.trade_ideas.outcomes import _beyond_zone
from evaluation.trade_ideas.report import _rows
from evaluation.trade_ideas.settings import TradeIdeaSettings, TradeIdeaStudy

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_every_configured_idea_has_a_name_a_description_and_a_sketch() -> None:
    settings = TradeIdeaSettings.from_config(
        cast(DictConfig, OmegaConf.load(REPO_ROOT / "config" / "base" / "default.yaml")),
        TradeIdeaStudy.from_yaml(REPO_ROOT / "config" / "research" / "trade_idea_periods.yaml"),
    )
    for idea in settings.ideas:
        assert idea in DISPLAY_NAMES, idea
        assert idea in DESCRIPTIONS, idea
        assert idea in SKETCHES, idea


def test_rows_exposes_each_frame_row_by_column_name() -> None:
    frame = pd.DataFrame({"idea": ["po3", "fvg_retest"], "low": [-1.0, 0.5]})
    rows = _rows(frame)
    assert [r.idea for r in rows] == ["po3", "fvg_retest"]
    assert rows[1].low == 0.5


def test_stop_below_a_demand_zone_must_be_a_swing_beyond_the_zone() -> None:
    zone = (100.0, 101.0)
    assert _beyond_zone("swing_low", 99.5, zone, direction=1)
    assert not _beyond_zone("swing_low", 100.5, zone, direction=1)
    assert not _beyond_zone("ema_21", 99.5, zone, direction=1)


def test_stop_above_a_supply_zone_must_be_a_swing_beyond_the_zone() -> None:
    zone = (100.0, 101.0)
    assert _beyond_zone("sweep_high", 101.5, zone, direction=-1)
    assert not _beyond_zone("sweep_high", 100.5, zone, direction=-1)
