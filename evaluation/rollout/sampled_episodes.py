"""Score a trained policy on short sampled episodes of an evaluation window.

The continuous stage replay runs one account over the whole window. A policy trained on short
risk-terminated episodes may meet account states in that replay that training never showed it.
This module scores the same checkpoint under the training episode protocol instead: each episode
starts at a seeded random NY session on a fresh account and ends at a risk breach or after
``env.max_episode_steps``. The result is a descriptive companion to the stage replay.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics.performance import account_path_metric_inputs, calculate_metrics
from evaluation.rollout.trained_policy_rollout import evaluate_model
from simulation.environment.spec import EnvSpec
from simulation.environment.worker import make_bundle_env

DEFAULT_EPISODES = 30
DEFAULT_BASE_SEED = 20260101

log = logging.getLogger(__name__)

EPISODE_COLUMNS = (
    "episode",
    "reset_seed",
    "n_steps",
    "total_return_pct",
    "max_drawdown",
    "n_trades",
    "n_breach_events",
    "ended_by",
)


def episode_eval_settings(cfg: Any) -> tuple[int, int]:
    """Read the sampled-episode settings from a run configuration.

    Args:
        cfg: Run configuration; its ``evaluation.episode_eval`` section may be absent in old runs.

    Returns:
        ``(n_episodes, base_seed)`` with the repository defaults for missing keys.
    """
    section = (getattr(cfg, "evaluation", None) or {}).get("episode_eval") or {}
    return (
        int(section.get("n_episodes", DEFAULT_EPISODES)),
        int(section.get("base_seed", DEFAULT_BASE_SEED)),
    )


def evaluate_sampled_episodes(
    model: Any,
    spec: EnvSpec,
    *,
    n_episodes: int,
    base_seed: int,
    deterministic: bool,
    periods_per_year: int,
    eval_kwargs: Mapping[str, Any],
) -> pd.DataFrame:
    """Run a policy through sampled-start episodes of one evaluation bundle.

    Args:
        model: Trained model or decision provider.
        spec: Evaluation spec of the stage window; its episodic settings are replaced here.
        n_episodes: Number of episodes to run; must be positive.
        base_seed: Episode ``i`` resets the environment with ``base_seed + i``, which draws its start.
        deterministic: Whether the policy acts deterministically.
        periods_per_year: Bars per year used to annualise ratios.
        eval_kwargs: Shared evaluation keyword arguments (the run's ``eval_common``).

    Returns:
        One row per episode with the columns in ``EPISODE_COLUMNS``.

    Raises:
        ValueError: If ``n_episodes`` is not positive.
    """
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    env = make_bundle_env(dataclasses.replace(spec, episodic=True, sampled_starts=True))
    max_steps = getattr(env, "max_episode_steps", None)
    rows: list[dict[str, Any]] = []
    for episode in range(n_episodes):
        reset_seed = int(base_seed) + episode
        kwargs = {**eval_kwargs, "execution_seed": reset_seed}
        result = evaluate_model(
            model,
            bars=pd.DataFrame(),
            features=pd.DataFrame(),
            max_episode_steps=None,
            tickbook=None,
            env=env,
            deterministic=deterministic,
            **kwargs,
        )
        metrics = calculate_metrics(
            result["equity"],
            trades=result["trades"],
            n_sessions=result.get("n_sessions", 1),
            n_breach_sessions=result.get("n_breach_sessions", 0),
            periods_per_year=periods_per_year,
            **account_path_metric_inputs(result),
        )
        n_steps = int(len(result["equity"]))
        n_breaches = len(result.get("breach_events") or [])
        if n_breaches:
            ended_by = "breach"
        elif max_steps is not None and n_steps >= int(max_steps):
            ended_by = "step_limit"
        else:
            ended_by = "data_end"
        log.info(
            "[episode %d/%d] seed=%d steps=%d return=%.2f%% trades=%d ended_by=%s",
            episode + 1,
            n_episodes,
            reset_seed,
            n_steps,
            metrics.total_return_pct,
            metrics.n_trades,
            ended_by,
        )
        rows.append(
            {
                "episode": episode,
                "reset_seed": reset_seed,
                "n_steps": n_steps,
                "total_return_pct": float(metrics.total_return_pct),
                "max_drawdown": float(metrics.max_drawdown),
                "n_trades": int(metrics.n_trades),
                "n_breach_events": int(n_breaches),
                "ended_by": ended_by,
            }
        )
    return pd.DataFrame(rows, columns=list(EPISODE_COLUMNS))


def summarize_episodes(episodes: pd.DataFrame) -> dict[str, Any]:
    """Summarize sampled-episode results.

    Args:
        episodes: Frame returned by :func:`evaluate_sampled_episodes`.

    Returns:
        JSON-ready mapping with the episode count, return quantiles, the share of positive and of
        breached episodes, and the mean trade count. Empty input gives a zero count only.
    """
    if episodes.empty:
        return {"n_episodes": 0}
    returns = episodes["total_return_pct"].to_numpy(dtype=float)
    return {
        "n_episodes": int(len(episodes)),
        "mean_return_pct": float(np.mean(returns)),
        "median_return_pct": float(np.median(returns)),
        "p10_return_pct": float(np.percentile(returns, 10)),
        "p90_return_pct": float(np.percentile(returns, 90)),
        "share_positive": float(np.mean(returns > 0.0)),
        "share_breached": float(np.mean(episodes["ended_by"].to_numpy() == "breach")),
        "mean_trades": float(episodes["n_trades"].mean()),
        "mean_steps": float(episodes["n_steps"].mean()),
    }
