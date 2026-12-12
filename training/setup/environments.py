"""Training-facing environment setup compatibility surface."""

from __future__ import annotations

import os
from typing import Any

from omegaconf import OmegaConf

from decisioning.adapters.sb3 import SB3DecisionProvider
from decisioning.contracts import DecisionProvider
from evaluation.rollout.trained_policy_rollout import evaluate_model
from simulation.environment import (
    build_eval_common,
    configured_min_sl_points,
    cost_model,
    eval_guardrail_kwargs,
    fill_delay_ms,
    guardrail_kwargs,
    make_env,
    max_episode_steps,
    max_loss_per_trade,
    max_tick_quote_wait_ms,
    mtf_settings,
    randomized_fill_latency_ms,
    strategy_from_cfg,
    strategy_risk_ranges,
    tick_execution_required,
)
from trading.policy import resolve_trading_policy

__all__ = [
    "build_eval_common",
    "build_eval_provider",
    "build_sb3_provider",
    "configured_min_sl_points",
    "cost_model",
    "eval_guardrail_kwargs",
    "_evaluate_final_split",
    "fill_delay_ms",
    "final_evaluation_deterministic",
    "guardrail_kwargs",
    "max_episode_steps",
    "max_loss_per_trade",
    "max_tick_quote_wait_ms",
    "mtf_settings",
    "randomized_fill_latency_ms",
    "strategy_from_cfg",
    "strategy_risk_ranges",
    "tick_execution_required",
    "_training_episodic",
    "make_env",
]


def _training_episodic(cfg: Any) -> bool:
    """Resolve whether risk breaches terminate training episodes.

    Args:
        cfg: Run configuration used by this operation.

    Returns:
        Whether training episodic meets the requested condition.
    """
    training = cfg.get("training", {}) if hasattr(cfg, "get") else getattr(cfg, "training", {})
    mode = str(training.get("episode_mode", "full_split")).strip().lower()
    reward_mode = str(cfg.env.get("reward_mode", "dsr")).strip().lower()
    repeated_payout = resolve_trading_policy(cfg).repeated_payout
    if reward_mode == "survival":
        if repeated_payout:
            raise ValueError("survival reward requires one continuous account per full data split")
        if mode != "full_split":
            raise ValueError("survival reward requires training.episode_mode='full_split'")
        if max_episode_steps(cfg) is not None:
            raise ValueError("survival reward requires env.max_episode_steps=null")
        return False
    if repeated_payout:
        return True
    if mode == "full_split":
        if max_episode_steps(cfg) is not None:
            raise ValueError(
                "training.episode_mode='full_split' requires env.max_episode_steps=null"
            )
        if str(cfg.env.get("reset_start_mode", "first_bar")) == "random_session":
            raise ValueError(
                "env.reset_start_mode='random_session' requires "
                "training.episode_mode='risk_terminated'"
            )
        return False
    if mode == "risk_terminated":
        return True
    raise ValueError(
        f"training.episode_mode must be 'full_split' or 'risk_terminated', got {mode!r}"
    )


def _evaluate_final_split(model: Any, **kwargs: Any) -> dict[str, Any]:
    """Evaluate a final split using the experiment run's declared action mode.

    Args:
        model: Model used for this operation.
        **kwargs: Kwargs used by the operation described above.

    Returns:
        Mapping from ``str`` keys to ``Any`` values.
    """
    kwargs.setdefault("deterministic", False)
    return evaluate_model(model, **kwargs)


def final_evaluation_deterministic(cfg: Any) -> bool:
    """Resolve the final replay mode, with experiment run metadata overriding config defaults.

    Args:
        cfg: Run configuration used by this operation.

    Returns:
        Whether final evaluation deterministic meets the requested condition.
    """
    override = os.environ.get("QUANT_RL_EVALUATION_DETERMINISTIC")
    if override is not None:
        normalized = override.strip().lower()
        if normalized in {"1", "true"}:
            return True
        if normalized in {"0", "false"}:
            return False
        raise ValueError("QUANT_RL_EVALUATION_DETERMINISTIC must be true or false")

    value = OmegaConf.select(cfg, "evaluation.deterministic", default=False)
    if not isinstance(value, bool):
        raise ValueError("evaluation.deterministic must be a boolean")
    return value


def build_sb3_provider(model: Any, input_schema_version: str) -> DecisionProvider:
    """Wrap an SB3 model at a training/evaluation composition boundary.

    Args:
        model: Model used for this operation.
        input_schema_version: Text or path value identifying the input schema version.

    Returns:
        Result of wrap an SB3 model at a training/evaluation composition boundary.
    """
    return SB3DecisionProvider(model, input_schema_version=input_schema_version)


def build_eval_provider(
    model: Any,
    *,
    cfg: Any,
    args: Any,
    env_vae: Any,
    pre_ny_by_date: Any,
    arch: str | None,
) -> DecisionProvider:
    """Build a provider using the same resolved observation schema as evaluation.

    Args:
        model: Model used for this operation.
        cfg: Run configuration used by this operation.
        args: Parsed command-line arguments for this operation.
        env_vae: Env vae used by the operation described above.
        pre_ny_by_date: Pre ny by date used by the operation described above.
        arch: Arch used by the operation described above.

    Returns:
        Result of build a provider using the same resolved observation schema as evaluation.
    """
    eval_common, *_ = build_eval_common(cfg, args, env_vae, pre_ny_by_date, arch=arch)
    return build_sb3_provider(model, str(eval_common["observation_schema_version"]))
