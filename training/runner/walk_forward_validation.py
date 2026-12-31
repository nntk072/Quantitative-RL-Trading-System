from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from artifacts.atomic import write_text_atomic
from artifacts.checkpoint_resume import (
    build_checkpoint_identity,
    select_latest_verified_checkpoint,
    validate_checkpoint_receipt,
)
from configuration.paths import repository_root
from evaluation import account_path_metric_inputs, calculate_metrics, evaluation_periods_per_year
from evaluation.reporting.run_manifest import build_stop_candidate_schema, source_state
from evaluation.reporting.run_summary import performance_metrics_payload, ratio_value_display
from features import build_walkforward_fold_features
from features.context.policy_market import attach_policy_market_context
from features.contracts import FeatureAssetClass
from features.input_view import FuturesFeatureIdentity
from learning.rl.agent import build_agent
from learning.rl.checkpoint import load_sb3_training_checkpoint
from learning.rl.checkpoint_runtime import callbacks_with_restored_runtime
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
from training.setup.callbacks import _periodic_checkpoint_callback
from training.setup.environments import (
    _evaluate_final_split,
    build_eval_common,
    build_eval_provider,
    final_evaluation_deterministic,
    make_env,
)
from training.setup.observation_memmap import publish_observation_memmap

log = logging.getLogger(__name__)


def prepare_registered_fold_resume(*, args: Any, cfg: Any, destination: Path) -> None:
    """Verify a pinned interrupted fold and prepare a separate continuation output.

    Args:
        args: Arguments supplied to the registered command.
        cfg: Resolved configuration used by the caller.
        destination: New destination for the copied or restored artifacts.
    """
    from artifacts.checkpoint_resume import checkpoint_receipt_path
    from artifacts.identity import file_sha256
    from training.artifacts.walk_forward import prepare_walk_forward_resume
    from training.configuration.studio_checkpoint import (
        interrupted_studio_fold,
        registered_fold_checkpoint_identity,
        studio_checkpoint_boundary,
        studio_walk_forward_contract,
        validate_studio_fold_resume_args,
    )

    validate_studio_fold_resume_args(args)
    root = repository_root(__file__)
    checkpoint = Path(args.resume_checkpoint).expanduser().resolve()
    source = checkpoint.parents[2]
    fold = int(args.studio_resume_fold)
    interrupted_studio_fold(root, checkpoint, source, fold)
    receipt_path = checkpoint_receipt_path(checkpoint)
    if (
        file_sha256(checkpoint) != args.resume_checkpoint_sha256
        or file_sha256(receipt_path) != args.resume_receipt_sha256
    ):
        raise ValueError("registered fold checkpoint or receipt changed")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    split = str(receipt.get("identity", {}).get("studio_scope", {}).get("split_sha256", ""))
    state = source_state(root)
    if not state.get("available") or state.get("dirty_files") != []:
        raise ValueError("registered fold resume requires a clean source revision")
    identity = registered_fold_checkpoint_identity(
        root=root,
        run=source,
        cfg=cfg,
        args=args,
        seed=int(args.seed),
        source_commit=str(state["head"]),
        fold=fold,
        split_sha256=split,
    )
    budget = int(identity["requested_transitions"])
    receipt = validate_checkpoint_receipt(
        checkpoint, expected_identity=identity, maximum_timesteps=budget
    )
    if not studio_checkpoint_boundary(
        cfg, int(receipt["num_timesteps"]), algo=args.algo, budget=budget
    ):
        raise ValueError("registered fold checkpoint is outside its collection boundary")
    contract = studio_walk_forward_contract(args, cfg)
    assert contract is not None
    protocol = build_walk_forward_identity(
        run_manifest_path=source / "run_manifest.json",
        seed=int(args.seed),
        wf_splits=contract["n_splits"],
        purge_bars=contract["purge_bars"],
        embargo_bars=contract["embargo_bars"],
        label_horizon_bars=contract["label_horizon_bars"],
        wf_steps=budget,
    )
    prepare_walk_forward_resume(
        source=source, destination=destination, identity=protocol, fold=fold, checkpoint=checkpoint
    )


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
    resume_checkpoint: str | Path | None = None,
    primary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    secondary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    futures_identity: FuturesFeatureIdentity | None = None,
    asset_class: FeatureAssetClass = "non_futures",
) -> None:
    """Run the purged walk-forward validation folds for one seed without changing the main split flow.

    Args:
        args: Parsed command-line arguments.
        timesteps: Training timesteps for each fold fit.
        train_bars: Primary training bars.
        train_sec: Secondary training bars, or ``None``.
        cfg: Run configuration.
        cache_dir: Directory used to store or read cached data.
        primary_sym: Primary symbol.
        primary_ticks: Primary tick books used for fill execution.
        schedule_path: Path of the execution schedule file.
        feature_columns: Feature column names, in model order.
        run_dir: Run directory that receives the fold artifacts.
        env_vae: VAE used by the environment, or ``None``.
        pre_ny_by_date: Pre-New-York data keyed by date.
        device: Compute device for the fold fits.
        vae_model: VAE model used for encoding, or ``None``.
        seed: Random seed of the fold fits.
        only_fold: Fold identifier to run alone for one bounded campaign work unit, or ``None`` to run every fold.
        resume_checkpoint: Receipt-validated checkpoint for one fold fit, or ``None``.
        primary_timeframe_bars: Cached primary bars used by fold feature construction.
        secondary_timeframe_bars: Cached secondary bars used by fold feature construction.
        futures_identity: Resolved futures feature identity from the data-stage caller.
        asset_class: Explicit configured source asset class.

    Raises:
        FileNotFoundError: When the seed run manifest is missing.
        ValueError: When the source differs from the completed seed run, ``only_fold`` is outside the split set, a resumed fold
            identity differs, a checkpoint is invalid, or a checkpoint exceeds the fit budget.
        RuntimeError: When a fold's feature schema differs from the main feature columns.
    """
    if not args.walk_forward:
        return

    deterministic_eval = final_evaluation_deterministic(cfg)
    purge_bars = strict_nonnegative_int(args.purge_bars)
    embargo_bars = strict_nonnegative_int(args.embargo_bars)
    label_horizon_bars = strict_nonnegative_int(getattr(args, "label_horizon_bars", 0))
    if purge_bars is None or embargo_bars is None or label_horizon_bars is None:
        raise ValueError(
            "walk-forward purge, embargo, and label horizon must be nonnegative integers"
        )
    split_config: dict[str, int] = {
        "purge_bars": purge_bars,
        "embargo_bars": embargo_bars,
        "label_horizon_bars": label_horizon_bars,
    }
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
        purge_bars=split_config["purge_bars"],
        embargo_bars=split_config["embargo_bars"],
        label_horizon_bars=split_config["label_horizon_bars"],
        wf_steps=wf_steps,
    )
    wf_path = run_dir / "walk_forward.json"
    receipts_dir = run_dir / "walk_forward_folds"
    splits = list(
        purged_walk_forward(
            len(train_bars),
            n_splits=args.wf_splits,
            purge_bars=split_config["purge_bars"],
            embargo_bars=split_config["embargo_bars"],
            label_horizon=split_config["label_horizon_bars"],
        )
    )
    expected_fold_ids = {int(split.fold) for split in splits}
    if getattr(args, "registered_study_id", None) and expected_fold_ids != set(
        range(int(args.wf_splits))
    ):
        raise ValueError("registered walk-forward cannot construct the complete purged split set")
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
            purge_bars=split_config["purge_bars"],
            embargo_bars=split_config["embargo_bars"],
            label_horizon_bars=split_config["label_horizon_bars"],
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
            futures_identity=futures_identity,
            asset_class=asset_class,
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
        fold_env_factory = partial(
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
        )
        checkpoint_identity = None
        resume_identity = None
        checkpoint_dir = run_dir / "walk_forward_checkpoints" / f"fold_{fold_id}"
        selected_checkpoint: Path | None = None
        if getattr(args, "survival_campaign_phase", None) == "walk_forward_fold":
            checkpoint_identity = build_checkpoint_identity(
                campaign_id=str(args.survival_campaign_id),
                arm=str(args.confirmatory_arm),
                source_commit=str(args.expected_source_commit),
                config_sha256=str(args.expected_config_sha256),
                data_manifest_sha256=str(args.expected_data_manifest_sha256),
                phase="walk_forward_fold",
                seed=int(seed),
                fold=fold_id,
                requested_transitions=wf_steps,
            )
            if resume_checkpoint:
                selected_checkpoint = Path(resume_checkpoint).expanduser().resolve()
                if selected_checkpoint.parent != checkpoint_dir.resolve():
                    raise ValueError("walk-forward resume checkpoint belongs to a different fold")
                validate_checkpoint_receipt(
                    selected_checkpoint,
                    expected_identity=checkpoint_identity,
                    maximum_timesteps=wf_steps,
                )
            else:
                selected_checkpoint = select_latest_verified_checkpoint(
                    checkpoint_dir,
                    expected_identity=checkpoint_identity,
                    maximum_timesteps=wf_steps,
                )
                if selected_checkpoint is None and any(checkpoint_dir.glob("*.zip")):
                    raise ValueError(
                        f"walk-forward fold {fold_id} has checkpoint files but none are "
                        "intact and identity-matched; refusing to restart from zero"
                    )
        elif getattr(args, "registered_study_id", None):
            from training.configuration.studio_checkpoint import (
                interrupted_studio_fold,
                registered_fold_checkpoint_identity,
            )

            root = repository_root(__file__)
            source_commit = str(manifest["source"]["head"])
            checkpoint_identity = registered_fold_checkpoint_identity(
                root=root,
                run=run_dir,
                cfg=cfg,
                args=args,
                seed=seed,
                source_commit=source_commit,
                fold=fold_id,
                split_sha256=split_sha256,
            )
            if resume_checkpoint and fold_id == getattr(args, "studio_resume_fold", None):
                selected_checkpoint = Path(resume_checkpoint).expanduser().resolve()
                source_run = selected_checkpoint.parents[2]
                interrupted_studio_fold(root, selected_checkpoint, source_run, fold_id)
                resume_identity = registered_fold_checkpoint_identity(
                    root=root,
                    run=source_run,
                    cfg=cfg,
                    args=args,
                    seed=seed,
                    source_commit=source_commit,
                    fold=fold_id,
                    split_sha256=split_sha256,
                )
                validate_checkpoint_receipt(
                    selected_checkpoint,
                    expected_identity=resume_identity,
                    maximum_timesteps=wf_steps,
                )

        if selected_checkpoint is None:
            fold_model = build_agent(
                fold_env,
                cfg,
                arch=args.arch,
                algo=args.algo,
                device=device,
                use_vae=args.use_vae,
                vae=vae_model,
                env_fn=fold_env_factory,
                seed=int(seed),
            )
            reset_num_timesteps = True
        else:
            from learning.rl.agent import (
                build_vector_env,
                validate_model_architecture,
                validate_model_candidate_geometry_observation_schema,
                validate_model_observation_schema,
                validate_model_trade_setup_observation_schema,
            )

            fold_resume_env = build_vector_env(fold_env, cfg, fold_env_factory)
            fold_model = load_sb3_training_checkpoint(
                selected_checkpoint,
                env=fold_resume_env,
                device=device,
                algo=str(args.algo),
                expected_identity=resume_identity,
                maximum_timesteps=wf_steps if resume_identity is not None else None,
                expected_checkpoint_sha256=getattr(args, "resume_checkpoint_sha256", None)
                if resume_identity is not None
                else None,
                expected_receipt_sha256=getattr(args, "resume_receipt_sha256", None)
                if resume_identity is not None
                else None,
            )
            validate_model_architecture(fold_model, args.arch, use_vae=args.use_vae)
            validate_model_observation_schema(
                fold_model,
                fold_env.observation_schema,
                allow_legacy_v1=bool(args.allow_legacy_observation_schema),
            )
            validate_model_trade_setup_observation_schema(
                fold_model,
                fold_env.trade_setup_observation_schema,
            )
            validate_model_candidate_geometry_observation_schema(
                fold_model,
                fold_env.candidate_geometry_observation_schema,
            )
            if getattr(fold_model, "stop_candidate_schema", None) != build_stop_candidate_schema(
                cfg
            ):
                raise ValueError("walk-forward checkpoint stop-candidate schema differs")
            if int(fold_model.num_timesteps) > wf_steps:
                raise ValueError("walk-forward checkpoint exceeds the registered fit budget")
            reset_num_timesteps = False

        if checkpoint_identity is not None:
            if selected_checkpoint is None:
                fold_model.stop_candidate_schema = build_stop_candidate_schema(cfg)
            checkpoint_callback = _periodic_checkpoint_callback(
                cfg,
                checkpoint_dir,
                checkpoint_identity=checkpoint_identity,
            )
            if checkpoint_callback is None:
                raise ValueError("Plan 2 walk-forward fits require periodic checkpoints")
        else:
            checkpoint_callback = None
        model_timesteps = int(getattr(fold_model, "num_timesteps", 0))
        remaining_steps = max(0, wf_steps - model_timesteps)
        if remaining_steps:
            from training.configuration.studio_checkpoint import registered_fit_lease

            callbacks = callbacks_with_restored_runtime(checkpoint_callback, fold_model)
            with (
                registered_fit_lease(checkpoint_dir)
                if getattr(args, "registered_study_id", None)
                else nullcontext()
            ):
                fold_model.learn(
                    total_timesteps=remaining_steps,
                    callback=callbacks,
                    progress_bar=False,
                    reset_num_timesteps=reset_num_timesteps,
                )

        provider = build_eval_provider(
            fold_model,
            cfg=cfg,
            args=args,
            env_vae=env_vae,
            pre_ny_by_date=pre_ny_by_date,
            arch=args.arch,
        )

        _setup_rngs(int(seed))
        # The shared builder keeps the fold replay on the same action, observation and risk contract as the main run.
        eval_common, *_ = build_eval_common(cfg, args, env_vae, pre_ny_by_date, arch=args.arch)
        fold_result = _evaluate_final_split(
            provider,
            bars=fold_test_bars,
            features=fold_test_feat,
            max_episode_steps=None,
            tickbook=ticks_covering(
                primary_ticks,
                fold_test_bars,
                source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            ),
            deterministic=deterministic_eval,
            **eval_common,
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
        fold_metrics_payload = performance_metrics_payload(fold_m)
        fold_record: dict[str, Any] = {
            "fold": fold_id,
            "split_sha256": split_sha256,
            "fold_identity_sha256": fold_sha256,
            "train_bars": len(fold_train_bars),
            "test_bars": len(fold_test_bars),
            "sharpe": fold_metrics_payload["sharpe"],
            "sharpe_availability": fold_metrics_payload["metric_availability"].get("sharpe"),
            "sharpe_denominator": fold_metrics_payload["metric_denominators"]["sharpe"],
            "sharpe_sample_count": fold_metrics_payload["metric_sample_counts"]["sharpe"],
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
            "Walk-forward complete. Mean Sharpe=%s std=%s availability=%s (folds=%d/%d)",
            ratio_value_display(
                wf_summary["mean_sharpe"],
                reason=wf_summary["mean_sharpe_availability"],
                denominator=None,
                sample_count=wf_summary["mean_sharpe_sample_count"],
            ),
            (f"{wf_summary['std_sharpe']:.3f}" if wf_summary["std_sharpe"] is not None else "N/A"),
            wf_summary["mean_sharpe_availability"] or "available",
            wf_summary["mean_sharpe_sample_count"],
            wf_summary["mean_sharpe_fold_count"],
        )
    else:
        log.info(
            "Walk-forward progress: %d/%d folds complete",
            len(wf_summary["folds"]),
            wf_summary["splits"],
        )
