"""Trade-idea replay filtering and stop, target, and breakeven outcomes."""

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from evaluation.trade_ideas.outcomes import _outcome_arrays, replayed_market_trades
from evaluation.trade_ideas.settings import TradeIdeaSettings

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("side", "high", "low", "trigger", "expected", "exit_bar"),
    [
        (1, [103, 105, 104], [98, 99, 99], 0, (-1, -1, -1), 0),
        (1, [102, 105, 106], [99, 99, 100], 0, (1, 2, 2), 0),
        (-1, [101, 101, 100], [98, 95, 94], 0, (1, 2, 2), 0),
        (1, [102, 102, 101], [99, 100, 99], 1, (1, 0.25, 1), 0),
        (1, [101, 101, 101], [99.5, 99.5, 99.5], 0, (0.5, 0.5, 0.5), 2),
    ],
)
def test_outcome_arrays_respect_stop_priority_targets_and_close(
    side: int,
    high: list[float],
    low: list[float],
    trigger: float,
    expected: tuple[float, float, float],
    exit_bar: int,
) -> None:
    opens = np.array([100.0, 100.0, 100.0])
    closes = np.array([100.0, 100.0, 101.0])
    out = _outcome_arrays(
        np.array([0]),
        np.array([3]),
        np.array([2.0]),
        [np.array([2.0, 4.0])],
        np.array([side]),
        (opens, np.array(high), np.array(low), closes),
        (trigger, 0.5),
    )
    assert tuple(out[f"{choice}_gross"][0] for choice in ("near", "far", "best")) == expected
    assert out["near_exit"][0] == exit_bar


def test_outcome_arrays_leave_invalid_trades_unresolved() -> None:
    prices = np.array([100.0, 101.0])
    out = _outcome_arrays(
        np.array([0, 0, 2]),
        np.array([0, 2, 3]),
        np.array([1.0, 0.0, 1.0]),
        [np.array([1.0])] * 3,
        np.array([1, 1, 1]),
        (prices, prices, prices, prices),
        (0, 0),
    )
    assert all(np.isnan(values).all() for values in out.values())


def test_replayed_market_trades_filter_and_sort_in_wall_clock_periods() -> None:
    settings = TradeIdeaSettings.from_config(
        cast(DictConfig, OmegaConf.load(ROOT / "config/base/default.yaml"))
    )
    lo, _ = next(iter(settings.periods.values()))
    first = lo.tz_localize(settings.wall_clock_tz).tz_convert("UTC")
    orders = pd.DataFrame(
        {
            "entry_type": ["market", "market", "limit", "market", "market"],
            "exit_mode": ["structural"] * 5,
            "status": ["filled_resolved"] * 5,
            "setup_family": [settings.ideas[0]] * 5,
            "gross_r": [1.0, 1.0, 1.0, np.nan, 1.0],
            "net_1_r": [0.8] * 5,
            "stop_points": [2.0] * 5,
            "planned_rr": [1.0] * 5,
            "decision_at": [
                first + pd.Timedelta(minutes=2),
                first,
                first,
                first,
                first - pd.Timedelta(days=1),
            ],
        }
    )
    result = replayed_market_trades(orders, settings)
    assert result["dec"].tolist() == [first, first + pd.Timedelta(minutes=2)]
