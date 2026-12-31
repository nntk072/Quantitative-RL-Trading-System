"""Per-seed persistence and multi-seed aggregation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from artifacts.atomic import write_text_atomic
from evaluation.period_role import evaluation_period_role
from training.artifacts.manifests import entry_funnel_by_split


def _recorded_true(value: Any) -> bool:
    """Accept only an explicit boolean pass from persisted gate data.

    Args:
        value: Persisted gate status value.

    Returns:
        Whether the value is exactly Python ``True``.
    """
    return value is True


def save_seed_artifacts(
    seed_dir: Path,
    seed: int,
    cfg: Any,
    train_result: dict[str, Any],
    test_result: dict[str, Any] | None,
    train_m: Any,
    test_m: Any | None,
) -> None:
    """Write the per-seed artifacts of one seed in multi-seed mode.

    Args:
        seed_dir: Directory that receives the seed's artifacts.
        seed: Seed of the run.
        cfg: Resolved run configuration.
        train_result: Training-split result mapping.
        test_result: Report-only result, or ``None`` when not evaluated.
        train_m: Training-split metrics.
        test_m: Test metrics, or ``None`` when not evaluated.

    Raises:
        ValueError: When the test result and the test metrics are not both present or both absent.
    """
    train_trades = train_result.get("trades")
    if (test_result is None) != (test_m is None):
        raise ValueError("test result and metrics must either both be present or both be absent")
    test_trades = test_result.get("trades") if test_result is not None else None
    trade_log = {
        "train": train_trades.to_dict(orient="records") if train_trades is not None else [],
        "test": test_trades.to_dict(orient="records") if test_trades is not None else None,
        "test_evaluation_status": "completed" if test_result is not None else "not_run",
    }
    write_text_atomic(seed_dir / "trade_log.json", json.dumps(trade_log, indent=2, default=str))
    entry_diag = {
        "train": train_result.get("entry_diag", {}),
        "test": test_result.get("entry_diag", {}) if test_result is not None else None,
    }
    write_text_atomic(seed_dir / "entry_diag.json", json.dumps(entry_diag, indent=2, default=str))
    entry_state = {
        "train": train_result.get("entry_state_diagnostics", {}),
        "test": (
            test_result.get("entry_state_diagnostics", {}) if test_result is not None else None
        ),
    }
    write_text_atomic(seed_dir / "entry_state.json", json.dumps(entry_state, indent=2, default=str))
    try:
        config_dict = OmegaConf.to_container(cfg, resolve=True)
        write_text_atomic(seed_dir / "config.json", json.dumps(config_dict, indent=2, default=str))
    except Exception:
        pass


def aggregate_seed_results(
    *,
    seed_results: list[dict[str, Any]],
    seed: int,
    mvp: bool,
    algo: str,
    arch: str,
    reward: str,
    timesteps: int,
    train_bars: int,
    test_bars: int,
    strategy: str,
    strategy_actions: bool,
    cfg: Any,
    args: Any,
    run_dir: Path,
) -> dict[str, Any]:
    """Aggregate the per-seed results of a multi-seed run into one ``training_log.json`` mapping.

    Args:
        seed_results: Per-seed result records, one per seed.
        seed: Seed label recorded for the aggregate.
        mvp: Whether the run used the capped MVP configuration.
        algo: Learning algorithm name.
        arch: Encoder architecture name.
        reward: Legacy CLI reward selector.
        timesteps: Training timesteps per seed.
        train_bars: Number of training bars.
        test_bars: Number of test bars.
        strategy: Strategy name used to select or evaluate trades.
        strategy_actions: Whether the strategy supplies actions.
        cfg: Resolved run configuration.
        args: Parsed command-line arguments.
        run_dir: Run directory for the aggregate.

    Returns:
        The aggregate training log mapping.

    Raises:
        ValueError: When the seeds mix evaluated and unevaluated test splits, or their observation or action schemas differ.
    """
    test_evaluation_states = [result.get("test_m") is not None for result in seed_results]
    test_evaluated = bool(test_evaluation_states) and all(test_evaluation_states)
    test_not_evaluated = not any(test_evaluation_states)
    if not test_evaluated and not test_not_evaluated:
        raise ValueError("multi-seed run cannot mix evaluated and unevaluated test splits")
    ok_seeds = [r for r in seed_results if r["test_m"].n_trades > 0] if test_evaluated else []
    n_seeds_ok = len(ok_seeds)

    scalar_metrics = [
        "sharpe",
        "sortino",
        "max_drawdown",
        "total_return_pct",
        "profit_factor",
        "win_rate",
        "avg_trade",
        "turnover",
        "n_trades",
    ]

    aggregated: dict[str, Any] = {
        "seeds": [r["seed"] for r in seed_results],
        "n_seeds": len(seed_results),
        "n_seeds_ok": n_seeds_ok if test_evaluated else None,
        "evaluation_scope": (
            "development_only"
            if cfg.evaluation.get("development_only", False) is True
            else "all_configured_splits"
        ),
        "test_evaluation_status": "completed" if test_evaluated else "not_run",
        "algo": algo,
        "arch": arch,
        "reward": reward,
        # The CLI reward selector only controls legacy sweep shaping; the environment objective is recorded separately.
        "environment_reward_mode": str(cfg.env.get("reward_mode", "dsr")),
        "equity_log_growth_scale": float(cfg.env.get("equity_log_growth_scale", 100.0)),
        "equity_log_growth_peak_dd_weight": float(
            cfg.env.get("equity_log_growth_peak_dd_weight", 0.5)
        ),
        "equity_log_growth_daily_dd_weight": float(
            cfg.env.get("equity_log_growth_daily_dd_weight", 1.0)
        ),
        "equity_log_growth_daily_room_weight": float(
            cfg.env.get("equity_log_growth_daily_room_weight", 0.0)
        ),
        "equity_log_growth_max_loss_room_weight": float(
            cfg.env.get("equity_log_growth_max_loss_room_weight", 0.0)
        ),
        "equity_log_growth_daily_room_start": float(
            cfg.env.get("equity_log_growth_daily_room_start", 0.5)
        ),
        "equity_log_growth_daily_room_end": float(
            cfg.env.get("equity_log_growth_daily_room_end", 0.8)
        ),
        "equity_log_growth_max_loss_room_start": float(
            cfg.env.get("equity_log_growth_max_loss_room_start", 0.5)
        ),
        "equity_log_growth_max_loss_room_end": float(
            cfg.env.get("equity_log_growth_max_loss_room_end", 0.8)
        ),
        "equity_log_growth_entry_friction_weight": float(
            cfg.env.get("equity_log_growth_entry_friction_weight", 0.0)
        ),
        "equity_log_growth_entry_friction_free": int(
            cfg.env.get("equity_log_growth_entry_friction_free", 2)
        ),
        "equity_log_growth_realized_r_weight": float(
            cfg.env.get("equity_log_growth_realized_r_weight", 0.0)
        ),
        "equity_log_growth_breach_penalty": float(
            cfg.env.get("equity_log_growth_breach_penalty", -10.0)
        ),
        "strategy": strategy,
        "strategy_actions": strategy_actions,
        "mvp": mvp,
        "timesteps": timesteps,
        "train_bars": train_bars,
        "test_bars": test_bars,
        "timestamp": datetime.now().isoformat(),
    }

    for metric in scalar_metrics:
        test_vals = (
            [float(getattr(r["test_m"], metric)) for r in seed_results] if test_evaluated else []
        )
        train_vals = [float(getattr(r["train_m"], metric)) for r in seed_results]
        if test_vals:
            aggregated[f"test_{metric}_mean"] = round(sum(test_vals) / len(test_vals), 4)
            aggregated[f"test_{metric}_std"] = round(float(np.std(test_vals)), 4)
            aggregated[f"test_{metric}_seeds"] = test_vals
        if train_vals:
            aggregated[f"train_{metric}_mean"] = round(sum(train_vals) / len(train_vals), 4)
            aggregated[f"train_{metric}_std"] = round(float(np.std(train_vals)), 4)

    all_ok = bool(seed_results) and all(
        _recorded_true(r["train_gate"].get("ok")) for r in seed_results
    )
    aggregated["train_equity_ok"] = all_ok
    aggregated["train_end_equity"] = float(seed_results[-1]["train_gate"]["end_equity"])
    aggregated["train_equity_slope"] = float(seed_results[-1]["train_gate"]["slope"])
    aggregated["train_equity_reason"] = str(seed_results[-1]["train_gate"]["reason"])
    aggregated["train_activity_status_by_seed"] = {
        str(result["seed"]): str(result["train_activity_gate"]["status"]) for result in seed_results
    }
    aggregated["train_activity_ok_by_seed"] = {
        str(result["seed"]): _recorded_true(result["train_activity_gate"].get("ok"))
        for result in seed_results
    }
    aggregated["train_n_trades_by_seed"] = {
        str(result["seed"]): int(result["train_activity_gate"]["n_trades"])
        for result in seed_results
    }

    abort_reasons = [r["abort_reason"] for r in seed_results if r["abort_reason"]]
    aggregated["early_abort_reason"] = abort_reasons[0] if abort_reasons else ""
    aggregated["timesteps_completed"] = seed_results[-1]["model_num_timesteps"]

    first = seed_results[0]
    aggregated["entry_funnel_seed"] = int(first["seed"])
    aggregated["entry_funnel_by_split"] = entry_funnel_by_split(
        first.get("train_result"), first.get("test_result")
    )

    evaluation_cfg = getattr(cfg, "evaluation", None)
    development_only = (
        evaluation_cfg.get("development_only", False) is True
        if evaluation_cfg is not None
        else False
    )
    aggregated["oos_role"] = (
        "development_only"
        if development_only
        else (
            "development_validation"
            if evaluation_period_role(cfg) == "development_validation"
            else (
                "selection_acknowledged"
                if getattr(args, "allow_locked_oos_for_selection", False)
                else "final_report_only"
            )
        )
    )
    aggregated["evaluation_period_role"] = evaluation_period_role(cfg)

    env_flags = {
        key: bool(cfg.env.get(key, False))
        for key in (
            "strategy_actions",
            "allow_agent_sl_mode",
            "allow_agent_tp_mode",
            "allow_multi_tp",
            "allow_simplex",
            "entry_state_machine",
            "entry_state_observation",
            "arm_requires_retest",
            "regime_observation",
        )
    }
    aggregated["env_flags"] = env_flags

    action_widths = [
        r.get("action_space_width") for r in seed_results if r.get("action_space_width") is not None
    ]
    obs_dims = [
        r.get("observation_account_dim")
        for r in seed_results
        if r.get("observation_account_dim") is not None
    ]
    if action_widths:
        aggregated["action_space_width"] = action_widths[0]
    schemas = [r.get("action_schema") for r in seed_results if r.get("action_schema")]
    if schemas:
        if any(schema != schemas[0] for schema in schemas[1:]):
            raise ValueError("multi-seed run produced inconsistent action schemas")
        aggregated["action_schema"] = schemas[0]
    if obs_dims:
        aggregated["observation_account_dim"] = obs_dims[0]
    observation_shapes = [
        r.get("observation_space_shapes")
        for r in seed_results
        if r.get("observation_space_shapes") is not None
    ]
    if observation_shapes:
        aggregated["observation_space_shapes"] = observation_shapes[0]
    observation_schemas = [
        result.get("observation_schema")
        for result in seed_results
        if result.get("observation_schema") is not None
    ]
    if observation_schemas:
        if any(schema != observation_schemas[0] for schema in observation_schemas[1:]):
            raise ValueError("multi-seed run produced inconsistent observation schemas")
        aggregated["observation_schema"] = observation_schemas[0]

    return aggregated
