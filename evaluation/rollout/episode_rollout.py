"""Episode runner: steps a policy through an environment and scores it.

The runner is policy-agnostic: ``action_fn`` maps observations to actions,
so classical baselines, supervised models and RL agents all share the same
evaluation loop. Trade PnLs are read from the environment's ``trade_log``
and breaches from ``breach_events``, both maintained by :class:`TradingEnv`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np

from evaluation.metrics.distributions import compute_distribution_metrics
from evaluation.metrics.performance import (
    DEFAULT_PERIODS_PER_YEAR,
    PerformanceMetrics,
    completed_position_trade_pnls,
    compute_metrics,
)


def run_episode(
    env: Any,
    action_fn: Callable[
        [Any], int | float | np.floating[Any] | np.integer[Any] | np.ndarray[Any, Any]
    ],
    max_steps: int = 100_000,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> PerformanceMetrics:
    """Run one full episode and return performance metrics.

    Args:
        env: A gym-style environment (e.g. ``TradingEnv``) exposing
            ``reset()``, ``step()`` and, ideally, ``trade_log`` /
            ``breach_events`` lists.
        action_fn: Maps the observation to an action accepted by ``env``.
        max_steps: Safety cap on the number of environment steps.
        periods_per_year: Bars per year used to annualise ratios.

    Returns:
        Metrics computed over the collected equity curve and trades.

    Raises:
        ValueError: If the episode produced no steps, so its equity curve is empty.
    """
    observation, _ = env.reset()
    equities: list[float] = []
    account_state_rows: list[dict[str, Any]] = []
    done = truncated = False
    steps = 0

    while not (done or truncated) and steps < max_steps:
        observation, _, done, truncated, info = env.step(action_fn(observation))
        steps += 1
        # Some environments emit an empty info dict on the terminal step
        if "equity" in info:
            equities.append(float(info["equity"]))
        snapshot = info.get("account_state_snapshot")
        if isinstance(snapshot, dict):
            account_state_rows.append(snapshot)

    if not equities:
        raise ValueError("episode produced no steps; equity curve is empty")

    log = getattr(env, "trade_log", [])
    trade_pnls, fill_count, incomplete_positions = completed_position_trade_pnls(log)
    breach_events = list(getattr(env, "breach_events", []))
    breach_count = len(breach_events)
    initial_balance = float(getattr(env, "initial_balance", equities[0]))
    episode_equity = info.get("episode_equity", {}) if isinstance(info, dict) else {}

    dist = compute_distribution_metrics(trade_pnls)
    extras = {
        f"pnl_dist_{k}": float(v) for k, v in asdict(dist).items() if isinstance(v, (int, float))
    }
    extras["fill_count"] = float(fill_count)
    extras["incomplete_positions"] = float(incomplete_positions)
    extras["entry_active"] = float(bool(trade_pnls))
    # Entry-state lifecycle + refusal funnel, so a collapsing FSM is
    # distinguishable from a working one in the report.
    entry_diag = getattr(env, "_entry_diag", None)
    if entry_diag:
        opened = float(entry_diag.get("opened", 0))
        attempts = opened + sum(v for k, v in entry_diag.items() if k.startswith("rejected_"))
        extras["entry_opened"] = float(opened)
        extras["entry_attempts"] = float(attempts)
        extras["entry_rejection_rate"] = round(1.0 - opened / attempts, 6) if attempts else 0.0
        for key, value in entry_diag.items():
            if key.startswith("rejected_"):
                extras[f"entry_{key}"] = float(value)
                extras[f"entry_{key}_rate"] = round(value / attempts, 6) if attempts else 0.0
    state_diag = getattr(env, "entry_state_diagnostics", None)
    if callable(state_diag):
        extras.update(state_diag())

    return compute_metrics(
        equities,
        initial_balance=initial_balance,
        trade_pnls=trade_pnls,
        periods_per_year=periods_per_year,
        breach_count=breach_count,
        n_sessions=len(getattr(env, "all_sessions", [])),
        extras=extras,
        account_state_trace=account_state_rows or None,
        breach_events=breach_events if hasattr(env, "breach_events") else None,
        completed_data_split=(
            episode_equity.get("completed_data_split") if isinstance(episode_equity, dict) else None
        ),
    )
