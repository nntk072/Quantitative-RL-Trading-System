"""Training callback construction."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from learning.rl.callbacks import (
    EarlyAbortCallback,
    LagrangianRiskCallback,
    PeriodicCheckpointCallback,
)
from training.setup.environments import _training_episodic

log = logging.getLogger(__name__)


def _periodic_checkpoint_callback(
    cfg: DictConfig,
    model_dir: Path,
    *,
    checkpoint_identity: Mapping[str, Any] | None = None,
) -> PeriodicCheckpointCallback | None:
    """Build the periodic checkpoint callback that saves numbered and latest model archives every ``ppo.checkpoint_freq`` steps.

    Args:
        cfg: Run configuration.
        model_dir: Directory that receives the checkpoints.
        checkpoint_identity: Frozen source, configuration, and fit identity for resumable runs, or ``None``.

    Returns:
        The callback, or ``None`` when checkpointing is disabled.
    """
    freq = int(cfg.ppo.get("checkpoint_freq", 1_000_000))
    if freq <= 0:
        log.info("Periodic checkpoints disabled (checkpoint_freq=%s)", freq)
        return None
    log.info("Periodic checkpoints every %d env steps → %s", freq, model_dir)
    return PeriodicCheckpointCallback(
        save_freq=freq,
        save_path=model_dir,
        checkpoint_identity=checkpoint_identity,
    )


def _build_lagrangian_callback(cfg: Any, *, algo: str, mvp: bool) -> Any | None:
    """Build the constrained-RL (Lagrangian) survival callback, which is valid only for PPO on the full chronological train split.

    Args:
        cfg: Run configuration.
        algo: Learner name.
        mvp: Whether the run uses the capped MVP configuration.

    Returns:
        The callback, or ``None`` when constrained RL is not configured.

    Raises:
        ValueError: When the learner is not PPO, the episode mode is not ``full_split``, or the run is an MVP.
    """
    constrained = cfg.get("constrained_rl", {})
    if not bool(constrained.get("enabled", False)):
        return None
    mode = str(cfg.get("training", {}).get("episode_mode", "full_split"))
    if algo != "ppo":
        raise ValueError("constrained_rl is implemented for PPO only")
    if mode != "full_split" or _training_episodic(cfg):
        raise ValueError("constrained_rl requires training.episode_mode='full_split'")
    if mvp:
        raise ValueError(
            "constrained_rl requires the complete chronological train split; MVP is invalid"
        )
    ftmo = cfg.get("ftmo", {})
    account = cfg.get("account", {})
    initial_balance = float(account.get("initial_balance", 100_000.0))
    daily_loss_limit_usd = initial_balance * float(ftmo.get("daily_loss_limit_pct", 0.05))
    max_loss_limit_usd = initial_balance * float(ftmo.get("max_loss_limit_initial_pct", 0.10))
    return LagrangianRiskCallback(
        episode_cost_budget=float(constrained.get("episode_cost_budget", 1.0)),
        dual_learning_rate=float(constrained.get("dual_learning_rate", 0.1)),
        lambda_initial=float(constrained.get("lambda_initial", 0.0)),
        lambda_max=float(constrained.get("lambda_max", 100.0)),
        gamma=float(cfg.ppo.gamma),
        cost_discount_gamma=float(constrained.get("cost_discount_gamma", 1.0)),
        daily_loss_limit_usd=daily_loss_limit_usd,
        max_loss_limit_usd=max_loss_limit_usd,
        trailing_dd_limit_usd=float(ftmo.get("trailing_dd_limit", 0.0)),
    )


def _early_abort_callback(cfg: Any) -> EarlyAbortCallback | None:
    """Build the mid-training early-abort callback, or return ``None`` when the configuration disables it.

    Args:
        cfg: Run configuration.

    Returns:
        The callback, or ``None`` when the early-abort block is disabled.
    """
    training = cfg.get("training") if hasattr(cfg, "get") else None
    block: Any = {}
    if training is not None:
        raw = training.get("early_abort", {})
        if raw is not None:
            block = raw
    if not bool(block.get("enabled", True)):
        return None
    env = cfg.get("env", {}) if hasattr(cfg, "get") else {}
    survival_objective = str(env.get("reward_mode", "dsr")).strip().lower() == "survival"
    return EarlyAbortCallback(
        min_timesteps=int(block.get("min_timesteps", 5_000_000)),
        window=int(block.get("window", 4)),
        stop_on_nonfinite=bool(block.get("stop_on_nonfinite", True)),
        stop_on_no_trades=(
            False if survival_objective else bool(block.get("stop_on_no_trades", False))
        ),
        stop_on_equity_gate=(
            False if survival_objective else bool(block.get("stop_on_equity_gate", False))
        ),
    )


def _dashboard_block(cfg: Any) -> Any:
    """Return the ``training.dashboard`` configuration block.

    Args:
        cfg: Run configuration.

    Returns:
        The dashboard block, or an empty mapping when it is absent.
    """
    training = cfg.get("training") if hasattr(cfg, "get") else None
    if training is None:
        return {}
    raw = training.get("dashboard", {})
    return {} if raw is None else raw
