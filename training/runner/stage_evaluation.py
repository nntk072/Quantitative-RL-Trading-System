"""Evaluate one trained checkpoint across the ordered ``evaluation.stages`` windows."""

from __future__ import annotations

from typing import Any

from evaluation.period_role import EvaluationStage


def build_stage_eval_spec(
    cfg: Any,
    *,
    algo: str,
    reward: str,
    arch: str,
    cache_dir: Any,
    feat_cache_stem: str,
    bars: Any,
    features: Any,
    primary_ticks: Any,
) -> Any:
    """Build the evaluation bundle and environment spec for one stage window.

    Mirrors the full test-window bundle in ``run_assets_stage`` so a stage replays through the
    same environment contract as the scored test.

    Args:
        cfg: Resolved run configuration.
        algo: Training algorithm name.
        reward: Reward mode from the training arguments.
        arch: Policy architecture name.
        cache_dir: Directory that holds shared environment bundles.
        feat_cache_stem: Feature-cache stem used as the bundle's feature identity.
        bars: Stage primary bars.
        features: Stage feature frame aligned with ``bars``.
        primary_ticks: Full primary tick book covering the stage.

    Returns:
        Evaluation ``EnvSpec`` whose bundle directory holds the stage's observations.
    """
    from market_data.loading.ticks import ticks_covering
    from simulation.environment.bundles import build_env_bundle
    from simulation.environment.spec import EnvSpec
    from training.setup.environments import strategy_from_cfg

    bundle_path = build_env_bundle(
        cache_dir,
        bars,
        features,
        cfg,
        raw_columns=list(strategy_from_cfg(cfg)[0].raw_columns),
        feature_config_hash=feat_cache_stem,
        tickbook=ticks_covering(
            primary_ticks,
            bars,
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        ),
        pre_ny_by_date=None,
    )
    return EnvSpec.from_cfg(
        cfg,
        algo=algo,
        reward=reward,
        arch=arch,
        bundle_dir=str(bundle_path),
        episodic=False,
        evaluation=True,
    )


def stage_payload(
    stage: EvaluationStage,
    *,
    total_return_pct: float,
    n_trades: int,
    sharpe: float | None,
    max_drawdown: float,
    profit_factor: float | None,
    policy_action_mode: str,
    episodes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the JSON-ready summary written for one evaluated stage.

    Args:
        stage: The evaluated window.
        total_return_pct: Stage return in percent.
        n_trades: Number of closed trades in the stage.
        sharpe: Stage Sharpe ratio, or ``None`` when undefined.
        max_drawdown: Maximum drawdown as a fraction.
        profit_factor: Gross profit over gross loss, or ``None`` when undefined.
        policy_action_mode: ``"deterministic"`` or ``"stochastic"``.
        episodes: Optional summary of the sampled-start episode evaluation of this stage.

    Returns:
        Mapping with the stage identity and its metrics, plus ``episodes`` when given.
    """
    payload = {
        "name": stage.name,
        "role": stage.role,
        "start": stage.start,
        "end": stage.end,
        "policy_action_mode": policy_action_mode,
        "total_return_pct": float(total_return_pct),
        "n_trades": int(n_trades),
        "sharpe": None if sharpe is None else float(sharpe),
        "max_drawdown": float(max_drawdown),
        "profit_factor": None if profit_factor is None else float(profit_factor),
    }
    if episodes is not None:
        payload["episodes"] = episodes
    return payload
