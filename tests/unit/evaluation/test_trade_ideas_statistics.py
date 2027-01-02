from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from evaluation.trade_ideas.settings import TradeIdeaSettings, TradeIdeaStudy
from evaluation.trade_ideas.statistics import edge_interval, net_interval, simulate, worst_fall

REPO_ROOT = Path(__file__).resolve().parents[3]


def _settings(**overrides: Any) -> TradeIdeaSettings:
    base = TradeIdeaSettings.from_config(
        cast(DictConfig, OmegaConf.load(REPO_ROOT / "config" / "base" / "default.yaml")),
        TradeIdeaStudy.from_yaml(REPO_ROOT / "config" / "research" / "trade_idea_periods.yaml"),
    )
    return replace(base, **overrides)


def _signals(sent: list[int], exits: list[int], nets: list[float] | None = None) -> pd.DataFrame:
    nets = nets or [1.0] * len(sent)
    return pd.DataFrame(
        {
            "sent": sent,
            "day": ["2026-01-05"] * len(sent),
            "near_exit": exits,
            "near_net": nets,
        }
    )


def test_second_signal_inside_an_open_trade_is_not_taken() -> None:
    status = simulate(_signals([0, 3, 6], [5, 5, 8]), _settings(), after_any=0, after_loss=0)
    assert status.tolist() == ["taken", "in_trade", "taken"]


def test_signal_inside_the_pause_after_a_trade_is_paused() -> None:
    status = simulate(_signals([0, 6, 9], [5, 8, 12]), _settings(), after_any=2, after_loss=0)
    # Trade 1 exits at bar 5, so a 2-bar pause runs to bar 7: the signal at 6 is paused.
    assert status.tolist() == ["taken", "pause", "taken"]


def test_loss_extends_the_pause_only_when_after_loss_is_longer() -> None:
    losing = simulate(
        _signals([0, 6], [5, 8], nets=[-1.0, 1.0]), _settings(), after_any=0, after_loss=3
    )
    winning = simulate(
        _signals([0, 6], [5, 8], nets=[1.0, 1.0]), _settings(), after_any=0, after_loss=3
    )
    assert losing.tolist() == ["taken", "pause"]
    assert winning.tolist() == ["taken", "taken"]


def test_daily_trade_cap_blocks_the_next_signal_the_same_day() -> None:
    status = simulate(
        _signals([0, 6], [5, 8]), _settings(max_trades_per_day=1), after_any=0, after_loss=0
    )
    assert status.tolist() == ["taken", "day_cap"]


def test_worst_fall_is_the_largest_drop_from_a_running_peak() -> None:
    assert worst_fall(np.array([1.0, 1.0, -2.0, 1.0])) == 2.0
    assert worst_fall(np.array([0.5, 0.5])) == 0.0
    assert worst_fall(np.array([-1.0, -1.0])) == 2.0
    assert worst_fall(np.array([])) == 0.0


def test_edge_interval_needs_at_least_two_days() -> None:
    trades = pd.DataFrame(
        {"near_gross": [1.0, 2.0], "rnd": [0.0, 0.5], "day": ["2026-01-05", "2026-01-05"]}
    )
    assert all(np.isnan(value) for value in edge_interval(trades, _settings()))


def test_bootstrap_group_means_is_reproducible_and_brackets_the_mean():
    from evaluation.trade_ideas.statistics import bootstrap_group_means

    frame = pd.DataFrame({"family": ["a"] * 50 + ["b"] * 50, "net": np.linspace(-1.0, 1.0, 100)})
    first = bootstrap_group_means(
        frame, group_col="family", value_col="net", n_resamples=400, seed=7
    )
    second = bootstrap_group_means(
        frame, group_col="family", value_col="net", n_resamples=400, seed=7
    )
    pd.testing.assert_frame_equal(first, second)
    assert list(first["group"]) == ["a", "b"]
    assert ((first["lo"] <= first["mean"]) & (first["mean"] <= first["hi"])).all()


def test_bootstrap_group_means_drops_groups_too_small_for_an_interval():
    from evaluation.trade_ideas.statistics import bootstrap_group_means

    frame = pd.DataFrame({"family": ["a", "b", "b"], "net": [0.5, 0.1, -0.1]})
    table = bootstrap_group_means(frame, group_col="family", value_col="net", n_resamples=50)
    assert list(table["group"]) == ["b"]


def test_bootstrap_group_means_rejects_invalid_level():
    import pytest

    from evaluation.trade_ideas.statistics import bootstrap_group_means

    with pytest.raises(ValueError, match="level"):
        bootstrap_group_means(
            pd.DataFrame({"g": [1, 1], "v": [0.0, 1.0]}), group_col="g", value_col="v", level=1.0
        )


def test_net_interval_brackets_the_net_mean_not_the_edge() -> None:
    days = [f"2026-01-{d:02d}" for d in range(1, 29) for _ in range(3)]
    net = np.tile([-1.0, -0.5, 1.0], 28)
    trades = pd.DataFrame(
        {"near_gross": net + 0.02, "near_net": net, "rnd": np.full(len(net), -0.6), "day": days}
    )
    mean, low, high = net_interval(trades, _settings())
    assert low <= mean <= high
    assert mean == net.mean()
    edge, _, _ = edge_interval(trades, _settings())
    assert edge != mean
