from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from artifacts.atomic import write_text_atomic
from configuration.paths import repository_root
from evaluation import account_path_metric_inputs, calculate_metrics, evaluation_periods_per_year
from evaluation.reporting.run_manifest import source_state
from features import build_walkforward_fold_features
from features.context.policy_market import attach_policy_market_context
from learning.rl.agent import build_agent
from market_data.loading.ticks import ticks_covering
from market_data.splits.walkforward import purged_walk_forward
from training.artifacts.flags import strict_nonnegative_int
from training.artifacts.walk_forward import (
    _write_walk_forward_fold_receipt,
    build_walk_forward_identity,
    build_walk_forward_progress,
    fold_identity_sha256,
    fold_split_sha256,
    load_walk_forward_progress,
)
from training.runner.seed import _setup_rngs
from training.setup.environments import (
    _evaluate_final_split,
    build_eval_provider,
    eval_guardrail_kwargs,
    fill_delay_ms,
    final_evaluation_deterministic,
    make_env,
    max_episode_steps,
    max_loss_per_trade,
    strategy_from_cfg,
    strategy_risk_ranges,
)
from training.setup.observation_memmap import publish_observation_memmap

log = logging.getLogger(__name__)


def run_walk_forward_validation(
    *,
    args: Any,
    timesteps: int,
    train_bars: pd.DataFrame,
    train_sec: pd.DataFrame | None,
    cfg: Any,
    cache_dir: Path,
    primary_sym: str,
    primary_ticks: Any,
    schedule_path: Path,
    feature_columns: list[str],
    run_dir: Path,
    env_vae: Any,
    pre_ny_by_date: Any,
    device: Any,
    vae_model: Any,
    seed: int,
    only_fold: int | None = None,
    primary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    secondary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
) -> None:
    """Run optional purged walk-forward validation without altering the main split flow.

    Args:
        args: Parsed command-line arguments for this operation.
        timesteps: Numeric value used for the timesteps.
        train_bars: Market bar or price data used for run optional purged walk-forward validation without altering the main split flow.
        train_sec: Tabular data used for the train sec.
        cfg: Run configuration used by this operation.
        cache_dir: Directory used to store or read cached data.
        primary_sym: Text or path value identifying the primary sym.
        primary_ticks: Primary ticks used by the operation described above.
        schedule_path: Path or filename identifying the schedule.
        feature_columns: Items supplied for the feature columns, in input order.
        run_dir: Text or path value identifying the run dir.
        env_vae: Env vae used by the operation described above.
        pre_ny_by_date: Pre ny by date used by the operation described above.
        device: Compute device on which to perform the operation.
        vae_model: Vae model used by the operation described above.
        seed: Random seed used to make sampling reproducible.
        only_fold: Optional fold identifier selected for one bounded campaign work unit.
        primary_timeframe_bars: Cached primary bars used by fold feature construction.
        secondary_timeframe_bars: Cached secondary bars used by fold feature construction.
    """
    if not args.walk_forward:
        return

    deterministic_eval = final_evaluation_deterministic(cfg)
    log.info("Running walk-forward validation with %d splits...", args.wf_splits)
    wf_steps = args.wf_steps or timesteps
    wf_steps = int(wf_steps)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"walk-forward seed run manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source") != source_state(repository_root(__file__)):
        raise ValueError("walk-forward source differs from the completed seed run")
    identity = build_walk_forward_identity(
        run_manifest_path=manifest_path,
        seed=int(seed),
        wf_splits=int(args.wf_splits),
        purge_bars=int(args.purge_bars),
        embargo_bars=int(args.embargo_bars),
        wf_steps=wf_steps,
    )
    wf_path = run_dir / "walk_forward.json"
    receipts_dir = run_dir / "walk_forward_folds"
    splits = list(
        purged_walk_forward(
            len(train_bars),
            n_splits=args.wf_splits,
            purge_bars=args.purge_bars,
            embargo_bars=args.embargo_bars,
        )
    )
    expected_fold_ids = {int(split.fold) for split in splits}
    previous_folds = load_walk_forward_progress(
        wf_path,
        identity=identity,
        expected_fold_ids=expected_fold_ids,
        receipts_dir=receipts_dir,
    )
    if only_fold is not None and int(only_fold) not in expected_fold_ids:
        raise ValueError(f"walk-forward fold {only_fold} is outside the configured split set")

    def persist_progress() -> None:
        """Atomically refresh the aggregate view of completed folds."""
        payload = build_walk_forward_progress(
            identity=identity,
            expected_fold_ids=expected_fold_ids,
            purge_bars=int(args.purge_bars),
            embargo_bars=int(args.embargo_bars),
            folds=previous_folds,
        )
        write_text_atomic(wf_path, json.dumps(payload, indent=2))

    persist_progress()
    for split in splits:
        fold_id = int(split.fold)
        split_sha256 = fold_split_sha256(split.train_idx, split.test_idx)
        fold_sha256 = fold_identity_sha256(identity, fold_id, split_sha256)
        existing = previous_folds.get(fold_id)
        if existing is not None:
            if (
                existing.get("split_sha256") != split_sha256
                or existing.get("fold_identity_sha256") != fold_sha256
            ):
                raise ValueError(f"walk-forward fold {fold_id} identity differs on resume")
            continue
        if only_fold is not None and fold_id != int(only_fold):
            continue
        fold_train_bars = train_bars.iloc[split.train_idx]
        fold_test_bars = train_bars.iloc[split.test_idx]
        fold_train_feat, fold_test_feat, fold_cache = build_walkforward_fold_features(
            train_bars,
            train_sec,
            cfg,
            fold_train_bars,
            fold_test_bars,
            cache_dir,
            str(primary_sym),
            timeframe_bars=primary_timeframe_bars,
            secondary_timeframe_bars=secondary_timeframe_bars,
        )
        fold_train_feat = attach_policy_market_context(
            fold_train_bars,
            fold_train_feat,
            primary_ticks,
            schedule_path=schedule_path,
            session_start=str(cfg.session.start),
            session_end=str(cfg.session.end),
            session_tz=str(cfg.session.tz),
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        )
        fold_test_feat = attach_policy_market_context(
            fold_test_bars,
            fold_test_feat,
            primary_ticks,
            schedule_path=schedule_path,
            session_start=str(cfg.session.start),
            session_end=str(cfg.session.end),
            session_tz=str(cfg.session.tz),
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        )
        if list(fold_train_feat.columns) != feature_columns:
            raise RuntimeError(f"Walk-forward fold {split.fold} changed feature schema")

        log.info(
            "WF fold %d: train=%d test=%d",
            split.fold,
            len(fold_train_bars),
            len(fold_test_bars),
        )

        fold_mmap = publish_observation_memmap(
            fold_train_feat,
            fold_train_bars,
            cfg,
            run_dir / f"obs_features_fold{split.fold}.npy",
        )
        fold_env = make_env(
            fold_train_bars,
            fold_train_feat,
            cfg,
            algo=args.algo,
            reward=args.reward,
            use_vae=args.use_vae,
            vae=env_vae,
            pre_ny_by_date=pre_ny_by_date,
            obs_features_mmap=fold_mmap,
            tickbook=ticks_covering(
                primary_ticks,
                fold_train_bars,
                source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            ),
            arch=args.arch,
        )
        fold_model = build_agent(
            fold_env,
            cfg,
            arch=args.arch,
            algo=args.algo,
            device=device,
            use_vae=args.use_vae,
            vae=vae_model,
            env_fn=partial(
                make_env,
                fold_train_bars,
                fold_train_feat,
                cfg,
                algo=args.algo,
                reward=args.reward,
                use_vae=args.use_vae,
                vae=env_vae,
                pre_ny_by_date=pre_ny_by_date,
                obs_features_mmap=fold_mmap,
                tickbook=ticks_covering(
                    primary_ticks,
                    fold_train_bars,
                    source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                ),
                arch=args.arch,
            ),
            seed=int(seed),
        )
        fold_model.learn(total_timesteps=wf_steps, callback=None, progress_bar=False)

        provider = build_eval_provider(
            fold_model,
            cfg=cfg,
            args=args,
            env_vae=env_vae,
            pre_ny_by_date=pre_ny_by_date,
            arch=args.arch,
        )

        _setup_rngs(int(seed))
        fold_result = _evaluate_final_split(
            provider,
            bars=fold_test_bars,
            features=fold_test_feat,
            obs_window=cfg.env.obs_window,
            initial_balance=cfg.account.initial_balance,
            guardrail_kwargs=eval_guardrail_kwargs(cfg),
            risk_frac_range=strategy_risk_ranges(cfg)[0],
            rr_ratio_range=strategy_risk_ranges(cfg)[1],
            swing_buffer_pts=cfg.risk.swing_buffer_pts,
            sl_mode=str(cfg.risk.get("sl_mode", "fixed")),
            contract_size=cfg.account.contract_size,
            max_loss_per_trade_usd=max_loss_per_trade(cfg),
            dsr_eta=cfg.env.reward_dsr_eta,
            max_episode_steps=max_episode_steps(cfg),
            continuous_actions=(args.algo == "sac"),
            use_sweep_reward=(args.reward == "sweep"),
            block_overnight=bool(cfg.env.get("block_overnight", True)),
            eod_risk=dict(cfg.env.get("eod_risk", {})),
            strategy=strategy_from_cfg(cfg)[0],
            strategy_actions=bool(cfg.env.get("strategy_actions", False)),
            trade_setup_actions=bool(cfg.env.get("trade_setup_actions", False)),
            candidate_geometry_actions=bool(cfg.env.get("candidate_geometry_actions", False)),
            agent_entry_execution=bool(cfg.env.get("agent_entry_execution", False)),
            entry_state_machine=bool(cfg.env.get("entry_state_machine", False)),
            candidate_max_age_bars=int(cfg.env.get("candidate_max_age_bars", 5)),
            arm_requires_retest=bool(cfg.env.get("arm_requires_retest", False)),
            entry_state_observation=bool(cfg.env.get("entry_state_observation", True)),
            feature_validity_channels=bool(cfg.env.get("feature_validity_channels", False)),
            strict_research_eligibility=bool(cfg.env.get("strict_research_eligibility", False)),
            use_vae=args.use_vae,
            vae=env_vae,
            pre_ny_by_date=pre_ny_by_date,
            min_sl_atr_mult=float(cfg.risk.get("min_sl_atr_mult", 0.5)),
            min_sl_points=float(cfg.risk.get("min_sl_points", 0.0)),
            max_entries_per_session=int(cfg.env.get("max_entries_per_session", 0)),
            entry_cooldown_bars=int(cfg.env.get("entry_cooldown_bars", 0)),
            reward_mode=str(cfg.env.get("reward_mode", "dsr")),
            equity_log_growth_scale=float(cfg.env.get("equity_log_growth_scale", 100.0)),
            entry_intensity_threshold=float(cfg.env.get("entry_intensity_threshold", 0.0)),
            agent_direction_control=bool(cfg.env.get("agent_direction_control", False)),
            direction_override_threshold=float(cfg.env.get("direction_override_threshold", 0.0)),
            allow_agent_sl_mode=bool(cfg.env.get("allow_agent_sl_mode", True)),
            sl_mode_defer_threshold=float(cfg.env.get("sl_mode_defer_threshold", 0.1)),
            allow_agent_tp_mode=bool(cfg.env.get("allow_agent_tp_mode", False)),
            tp_mode_defer_threshold=float(cfg.env.get("tp_mode_defer_threshold", 0.1)),
            allow_multi_tp=bool(cfg.env.get("allow_multi_tp", False)),
            allow_ema_exit=bool(cfg.env.get("allow_ema_exit", True)),
            ema_runner_fraction=float(cfg.env.get("ema_runner_fraction", 0.0)),
            allow_simplex=bool(cfg.env.get("allow_simplex", True)),
            tp_breakeven_alpha=float(cfg.env.get("tp_breakeven_alpha", 0.5)),
            tickbook=ticks_covering(
                primary_ticks,
                fold_test_bars,
                source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            ),
            fill_delay_ms=fill_delay_ms(cfg),
            deterministic=deterministic_eval,
        )
        fold_result["policy_action_mode"] = "deterministic" if deterministic_eval else "stochastic"
        fold_result["action_rng_seed"] = int(seed) if not deterministic_eval else None
        fold_m = calculate_metrics(
            fold_result["equity"],
            trades=fold_result["trades"],
            n_sessions=fold_result.get("n_sessions", 1),
            n_breach_sessions=fold_result.get("n_breach_sessions", 0),
            periods_per_year=evaluation_periods_per_year(cfg),
            **account_path_metric_inputs(fold_result),
        )
        fold_record: dict[str, Any] = {
            "fold": fold_id,
            "split_sha256": split_sha256,
            "fold_identity_sha256": fold_sha256,
            "train_bars": len(fold_train_bars),
            "test_bars": len(fold_test_bars),
            "sharpe": float(fold_m.sharpe),
            "max_drawdown": float(fold_m.max_drawdown),
            "total_return_pct": float(fold_m.total_return_pct),
            "n_trades": fold_m.n_trades,
            "feature_cache_name": fold_cache.name,
            "normalization_mode": "frozen_fold",
            "policy_action_mode": fold_result["policy_action_mode"],
            "completed_data_split": fold_result.get("completed_data_split") is True,
            "survived_full_year": fold_result.get("survived_full_year") is True,
            "n_breach_sessions": strict_nonnegative_int(fold_result.get("n_breach_sessions")),
            "episode_end_reason": str(fold_result.get("episode_end_reason", "")),
            "fail_time": str(fold_result.get("fail_time") or ""),
        }
        if not deterministic_eval:
            fold_record["action_rng_seed"] = int(seed)
        _write_walk_forward_fold_receipt(
            receipts_dir,
            identity=identity,
            record=fold_record,
        )
        previous_folds[fold_id] = fold_record
        persist_progress()

    wf_summary = json.loads(wf_path.read_text(encoding="utf-8"))
    if wf_summary["status"] == "complete":
        log.info(
            "Walk-forward complete. Mean Sharpe=%.3f std=%.3f",
            wf_summary["mean_sharpe"],
            wf_summary["std_sharpe"],
        )
    else:
        log.info(
            "Walk-forward progress: %d/%d folds complete",
            len(wf_summary["folds"]),
            wf_summary["splits"],
        )
