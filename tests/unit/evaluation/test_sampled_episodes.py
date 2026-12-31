"""Sampled-start episode evaluation: per-episode scoring and its summary."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from evaluation.rollout import sampled_episodes
from evaluation.rollout.sampled_episodes import (
    EPISODE_COLUMNS,
    evaluate_sampled_episodes,
    summarize_episodes,
)
from simulation.environment.spec import EnvSpec


def _spec() -> EnvSpec:
    """Return a minimal real spec; the fake builder never opens its bundle."""
    return EnvSpec(bundle_dir="unused", algo="ppo", reward="dsr", arch="tcn", config={})


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch, results: list[dict[str, Any]], seen: list[Any]
) -> None:
    """Replace the environment builder and the rollout with scripted episodes.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        results: Rollout results returned in order, one per episode.
        seen: List that records each rollout's keyword arguments.
    """
    monkeypatch.setattr(
        sampled_episodes,
        "make_bundle_env",
        lambda spec: SimpleNamespace(max_episode_steps=4, spec=spec),
    )
    queue = iter(results)

    def rollout(model: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return next(queue)

    monkeypatch.setattr(sampled_episodes, "evaluate_model", rollout)
    monkeypatch.setattr(sampled_episodes, "account_path_metric_inputs", lambda result: {})
    monkeypatch.setattr(
        sampled_episodes,
        "calculate_metrics",
        lambda equity, **kwargs: SimpleNamespace(
            total_return_pct=(equity[-1] / equity[0] - 1.0) * 100.0,
            max_drawdown=0.01,
            n_trades=len(kwargs["trades"]),
        ),
    )


def test_episodes_use_distinct_reset_seeds_and_classify_how_they_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each episode resets with its own seed; breach, step limit and data end are told apart."""
    results: list[dict[str, Any]] = [
        {"equity": [100.0, 101.0], "trades": [1], "breach_events": []},
        {"equity": [100.0, 99.0, 98.0, 97.0], "trades": [], "breach_events": []},
        {"equity": [100.0, 90.0], "trades": [1, 2], "breach_events": [{"reason": "max_loss"}]},
    ]
    seen: list[Any] = []
    _install_fakes(monkeypatch, results, seen)

    frame = evaluate_sampled_episodes(
        object(),
        _spec(),
        n_episodes=3,
        base_seed=100,
        deterministic=True,
        periods_per_year=252,
        eval_kwargs={"observation_schema_version": "v"},
    )

    assert list(frame.columns) == list(EPISODE_COLUMNS)
    assert [call["execution_seed"] for call in seen] == [100, 101, 102]
    assert all(call["deterministic"] is True for call in seen)
    assert all(call["observation_schema_version"] == "v" for call in seen)
    assert list(frame["ended_by"]) == ["data_end", "step_limit", "breach"]
    assert list(frame["n_trades"]) == [1, 0, 2]
    assert frame["total_return_pct"].iloc[0] == pytest.approx(1.0)


def test_nonpositive_episode_count_is_refused() -> None:
    with pytest.raises(ValueError, match="n_episodes"):
        evaluate_sampled_episodes(
            object(),
            _spec(),
            n_episodes=0,
            base_seed=0,
            deterministic=True,
            periods_per_year=252,
            eval_kwargs={},
        )


def test_summary_reports_quantiles_and_shares() -> None:
    frame = pd.DataFrame(
        {
            "total_return_pct": [-2.0, 0.0, 1.0, 3.0],
            "n_trades": [0, 2, 4, 6],
            "n_steps": [10, 20, 30, 40],
            "ended_by": ["breach", "data_end", "step_limit", "data_end"],
        }
    )

    summary = summarize_episodes(frame)

    assert summary["n_episodes"] == 4
    assert summary["mean_return_pct"] == pytest.approx(0.5)
    assert summary["median_return_pct"] == pytest.approx(0.5)
    assert summary["share_positive"] == pytest.approx(0.5)
    assert summary["share_breached"] == pytest.approx(0.25)
    assert summary["mean_trades"] == pytest.approx(3.0)
    assert summarize_episodes(frame.iloc[0:0]) == {"n_episodes": 0}
    assert np.isclose(summary["p10_return_pct"], np.percentile([-2.0, 0.0, 1.0, 3.0], 10))
