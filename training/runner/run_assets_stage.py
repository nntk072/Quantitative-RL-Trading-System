"""Focused run assets preparation stage."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from artifacts.layout import ArtifactLayout
from evaluation.period_role import evaluation_stages
from market_data.loading.ticks import ticks_covering
from training.artifacts import attach_run_log, write_run_config_snapshot
from training.runner.survival_campaign import validate_survival_campaign
from training.setup.callbacks import (
    _dashboard_block,
)
from training.setup.environments import (
    _training_episodic,
    strategy_from_cfg,
)
from training.setup.observation_memmap import publish_observation_memmap

from .stages import (
    TrainingConfigurationStage,
    TrainingDataStage,
    TrainingPreparation,
    TrainingRunAssetsStage,
)

log = logging.getLogger(__name__)


def _prepare_run_assets(
    config_stage: TrainingConfigurationStage, data_stage: TrainingDataStage
) -> TrainingPreparation:
    """Prepare the run assets: the output directories, the environment data source, and the training slices.

    Args:
        config_stage: Configuration stage of the run.
        data_stage: Data stage with the loaded splits and feature matrices.

    Returns:
        The preparation with the configuration, data, and run assets.

    Raises:
        ValueError: When the data source, VAE phase, feature mode, or survival-campaign reward mode is inconsistent.
        SystemExit: When ``--resume-checkpoint`` is combined with more than one seed.
    """
    args = config_stage.args
    cfg = config_stage.cfg
    development_only = cfg.evaluation.get("development_only", False) is True
    primary_ticks = data_stage.primary_ticks
    cache_dir = data_stage.cache_dir
    feat_cache = data_stage.feat_cache
    train_bars = data_stage.train_bars
    train_feat = data_stage.train_feat
    test_bars = data_stage.test_bars
    test_feat = data_stage.test_feat
    pre_ny_by_date = data_stage.pre_ny_by_date
    seeds = list(args.seeds) if args.seeds else [args.seed]
    resumable_campaign_seed = (
        getattr(args, "survival_campaign_phase", None) == "train_seed"
        and getattr(args, "survival_campaign_seed", None) in seeds
    )
    if args.resume_checkpoint and (
        args.algo not in {"ppo", "sac"} or (len(seeds) != 1 and not resumable_campaign_seed)
    ):
        raise SystemExit("--resume-checkpoint supports one PPO or SAC seed per run")
    campaign_dir = getattr(args, "survival_campaign_dir", None)
    is_multi_seed = len(seeds) > 1 or campaign_dir is not None
    quality_variant = str(cfg.get("quality_variant_id", ""))
    if quality_variant:
        run_name = (
            f"quality_{quality_variant}_seeds_{args.arch}"
            if is_multi_seed
            else f"quality_{quality_variant}_seed{args.seed}_{args.arch}"
        )
    elif is_multi_seed:
        run_name = f"rl_train_seeds_{args.arch}"
    else:
        run_name = f"rl_train_seed{args.seed}_{args.arch}"
    run_dir = (
        Path(campaign_dir).expanduser().resolve()
        if campaign_dir is not None
        else ArtifactLayout(Path(args.out)).timestamped_run(run_name)
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    if campaign_dir is not None:
        if str(cfg.env.get("reward_mode", "")).strip().lower() != "survival":
            raise ValueError("bounded survival campaigns require env.reward_mode='survival'")
        validate_survival_campaign(run_dir=run_dir, cfg=cfg, args=args, create=True)
    attach_run_log(run_dir)
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    # Written before any model work so an interrupted trial keeps its exact invocation settings.
    write_run_config_snapshot(run_dir, cfg)
    data_source = str(cfg.env.get("data_source", "frames"))
    obs_mmap: str | None
    bundle_path: Path | None = None
    test_bundle_path: Path | None = None
    train_env_spec: Any | None = None
    train_eval_spec: Any | None = None
    test_eval_spec: Any | None = None
    stage_eval_specs: dict[str, Any] = {}
    train_bar_count = len(train_bars)
    test_bar_count = len(test_bars)
    best_bars: pd.DataFrame | None = None
    best_features: pd.DataFrame | None = None
    dashboard_bars: pd.DataFrame | None = None
    dashboard_features: pd.DataFrame | None = None
    if data_stage.feature_cache_mode == "memory_only" and data_source == "bundle":
        raise ValueError("memory_only feature mode cannot materialize an environment bundle")
    if data_source == "bundle":
        from simulation.environment.bundles import build_env_bundle
        from simulation.environment.spec import EnvSpec

        if args.use_vae:
            raise ValueError(
                "env.data_source=bundle with --use-vae requires the VAE latent-table phase"
            )

        bundle_path = build_env_bundle(
            cache_dir,
            train_bars,
            train_feat,
            cfg,
            raw_columns=list(strategy_from_cfg(cfg)[0].raw_columns),
            feature_config_hash=feat_cache.stem,
            tickbook=ticks_covering(
                primary_ticks,
                train_bars,
                source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            ),
            pre_ny_by_date=pre_ny_by_date,
        )
        obs_mmap = str(bundle_path / "obs_features.npy")
        train_env_spec = EnvSpec.from_cfg(
            cfg,
            algo=args.algo,
            reward=args.reward,
            arch=args.arch,
            bundle_dir=str(bundle_path),
            episodic=_training_episodic(cfg),
        )
        train_eval_spec = EnvSpec.from_cfg(
            cfg,
            algo=args.algo,
            reward=args.reward,
            arch=args.arch,
            bundle_dir=str(bundle_path),
            episodic=False,
            evaluation=True,
        )
        if not development_only:
            test_bundle_path = build_env_bundle(
                cache_dir,
                test_bars,
                test_feat,
                cfg,
                raw_columns=list(strategy_from_cfg(cfg)[0].raw_columns),
                feature_config_hash=feat_cache.stem,
                tickbook=ticks_covering(
                    primary_ticks,
                    test_bars,
                    source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                ),
                pre_ny_by_date=None,
            )
            test_eval_spec = EnvSpec.from_cfg(
                cfg,
                algo=args.algo,
                reward=args.reward,
                arch=args.arch,
                bundle_dir=str(test_bundle_path),
                episodic=False,
                evaluation=True,
            )
            # Stage bundles are built here, while the test frames are still loaded; the bundle
            # path releases them before the stage loop runs.
            from market_data.splits.definitions import slice_window
            from training.runner.stage_evaluation import build_stage_eval_spec

            for stage in evaluation_stages(cfg):
                stage_eval_specs[stage.name] = build_stage_eval_spec(
                    cfg,
                    algo=str(args.algo),
                    reward=str(args.reward),
                    arch=str(args.arch),
                    cache_dir=cache_dir,
                    feat_cache_stem=feat_cache.stem,
                    bars=slice_window(test_bars, stage.start, stage.end),
                    features=slice_window(test_feat, stage.start, stage.end),
                    primary_ticks=primary_ticks,
                )
        best_count = min(20_000, train_bar_count)
        # .copy() detaches these from the full train arrays, so `del train_bars, train_feat` frees the base frame;
        # a bare .iloc slice would keep the whole frame alive.
        best_bars = train_bars.iloc[:best_count].copy()
        best_features = train_feat.iloc[:best_count].copy()
        dash_cfg = _dashboard_block(cfg)
        dashboard_count = min(int(dash_cfg.get("eval_bars", 20_000)), train_bar_count)
        dashboard_bars = train_bars.iloc[:dashboard_count].copy()
        dashboard_features = train_feat.iloc[:dashboard_count].copy()
        log.info("Built shared environment bundle: %s", bundle_path)
    elif data_source == "frames":
        obs_mmap = publish_observation_memmap(
            train_feat, train_bars, cfg, run_dir / "obs_features.npy"
        )
    else:
        raise ValueError(f"env.data_source must be 'frames' or 'bundle', got {data_source!r}")
    runtime_train_bars = train_bars
    runtime_train_feat = train_feat
    runtime_test_bars = test_bars
    runtime_test_feat = test_feat
    if data_source == "bundle" and not args.walk_forward:
        runtime_train_bars = runtime_train_feat = None
        runtime_test_bars = runtime_test_feat = None
        import gc

        gc.collect()
        log.info("Released train/test frames; bundle workers now map the shared arrays")

    data_stage.train_bars = runtime_train_bars
    data_stage.train_feat = runtime_train_feat
    data_stage.test_bars = runtime_test_bars
    data_stage.test_feat = runtime_test_feat
    run_assets = TrainingRunAssetsStage(
        seeds=[int(seed) for seed in seeds],
        is_multi_seed=is_multi_seed,
        run_dir=run_dir,
        model_dir=model_dir,
        data_source=data_source,
        obs_mmap=obs_mmap,
        bundle_path=bundle_path,
        test_bundle_path=test_bundle_path,
        train_env_spec=train_env_spec,
        train_eval_spec=train_eval_spec,
        test_eval_spec=test_eval_spec,
        stage_eval_specs=stage_eval_specs,
        train_bar_count=train_bar_count,
        test_bar_count=test_bar_count,
        best_bars=best_bars,
        best_features=best_features,
        dashboard_bars=dashboard_bars,
        dashboard_features=dashboard_features,
    )
    return TrainingPreparation(
        configuration=config_stage,
        data=data_stage,
        run_assets=run_assets,
    )
