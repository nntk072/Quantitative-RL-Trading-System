"""Train PPO/SAC agent on structure-aware trading environment.

Trains a PPO or SAC policy to learn entry/exit timing and risk/reward parameter selection
using swing structure and SMT divergence features.

Usage
-----
    cd Quantitative-RL-Trading-System
    uv run python -m training.runner.training --seed 42
    uv run python -m training.runner.training --mvp --seed 42  # MVP: first 30 days
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from artifacts.checkpoint_resume import (
    build_checkpoint_identity,
    select_latest_verified_checkpoint,
    validate_checkpoint_receipt,
)
from compute.slurm.inventory import read_inventory
from compute.slurm.thread_limits import apply_process_torch_threads
from configuration import load_config
from evaluation.reporting.run_manifest import file_sha256
from features.input_view import FuturesFeatureIdentity
from training.configuration.survival_gate import build_survival_gate
from training.runner.configuration_stage import _prepare_training_configuration
from training.runner.reporting_runtime import finalize_training_run
from training.runner.seed_runtime import SeedRunContext, run_seed_training
from training.runner.setup_runtime import prepare_training_run
from training.runner.survival_campaign import validate_survival_campaign
from training.runner.walk_forward_validation import run_walk_forward_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _preflight_campaign_checkpoint(args: Any) -> None:
    """Validate resumable campaign state before market data is loaded or environments are built.

    Args:
        args: Parsed training arguments carrying the campaign identity, the expected configuration hash, and any resume checkpoint.

    Raises:
        SystemExit: When the configuration hash changed, the campaign ID or arm does not match the artifact path, the resume
            checkpoint is invalid or belongs to another fit, or the fit has checkpoint files but none is intact and identity-matched.
    """
    phase = str(getattr(args, "survival_campaign_phase", ""))
    if phase not in {"train_seed", "walk_forward_fold"}:
        return
    config_path = Path(args.config).expanduser().resolve(strict=True)
    config_hash = file_sha256(config_path)
    if config_hash != str(args.expected_config_sha256):
        raise SystemExit("campaign config changed before checkpoint preflight")
    cfg = load_config(config_path=config_path)
    campaign_dir = Path(args.survival_campaign_dir).expanduser().resolve()
    campaign_id = str(args.survival_campaign_id)
    arm = str(args.confirmatory_arm)
    if campaign_dir.parents[1].name != campaign_id or campaign_dir.name != arm:
        raise SystemExit("campaign ID or arm does not match the campaign artifact path")
    seed = int(args.survival_campaign_seed)
    fold = int(args.survival_campaign_fold) if phase == "walk_forward_fold" else None
    requested_steps = (
        int(args.wf_steps or cfg.ppo.total_timesteps)
        if fold is not None
        else int(cfg.ppo.total_timesteps)
    )
    identity = build_checkpoint_identity(
        campaign_id=campaign_id,
        arm=arm,
        source_commit=str(args.expected_source_commit),
        config_sha256=config_hash,
        data_manifest_sha256=str(args.expected_data_manifest_sha256),
        phase=phase,
        seed=seed,
        fold=fold,
        requested_transitions=requested_steps,
    )
    campaign_dir = Path(args.survival_campaign_dir).expanduser().resolve()
    seed_dir = campaign_dir / "seeds" / f"seed{seed}"
    checkpoint_dir = (
        seed_dir / "model"
        if phase == "train_seed"
        else seed_dir / "walk_forward_checkpoints" / f"fold_{fold}"
    )
    selected: Path | None
    if args.resume_checkpoint:
        selected = Path(args.resume_checkpoint).expanduser().resolve()
        if selected.parent != checkpoint_dir.resolve():
            raise SystemExit("campaign resume checkpoint belongs to a different fit")
        try:
            validate_checkpoint_receipt(
                selected,
                expected_identity=identity,
                maximum_timesteps=requested_steps,
            )
        except ValueError as exc:
            raise SystemExit(f"campaign resume checkpoint is invalid: {exc}") from exc
    else:
        selected = select_latest_verified_checkpoint(
            checkpoint_dir,
            expected_identity=identity,
            maximum_timesteps=requested_steps,
        )
        has_checkpoint_artifacts = (
            any(checkpoint_dir.glob("*.zip"))
            or any(checkpoint_dir.glob("*.zip.json"))
            or any(checkpoint_dir.glob("*.zip.runtime"))
        )
        if selected is None and has_checkpoint_artifacts:
            raise SystemExit(
                "campaign fit has checkpoint artifacts but none are intact and "
                "identity-matched; refusing to restart from zero"
            )
    args.resume_checkpoint = str(selected) if selected is not None else None


def _verify_completed_campaign_seed(seed_dir: Path) -> None:
    """Fail closed unless a previously completed seed has every required artifact with its recorded checkpoint hash.

    Args:
        seed_dir: Directory containing the completed seed run artifacts.

    Raises:
        ValueError: When a required artifact is missing, or the checkpoint is missing or its SHA-256 differs.
    """
    manifest_path = seed_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint_path = seed_dir / str(manifest["artifact_paths"]["checkpoint"])
    if (
        not checkpoint_path.is_file()
        or file_sha256(checkpoint_path) != manifest["checkpoint"]["sha256"]
    ):
        raise ValueError("completed campaign seed checkpoint is missing or changed")
    for name in ("train_equity_gate.json", "train_path_outcome.json"):
        if not (seed_dir / name).is_file():
            raise ValueError(f"completed campaign seed artifact is missing: {name}")


def main(*, futures_identity: FuturesFeatureIdentity | None = None) -> None:
    """Run one training invocation: set up the data and configuration, train each seed, write the reports, and run walk-forward validation when requested.

    Args:
        futures_identity: Resolver-produced identity for configured futures inputs, when applicable.

    Returns:
        ``None`` after the invocation has completed its configured stages.

    Raises:
        SystemExit: When the survival campaign phase, seed, checkpoint, or walk-forward request is inconsistent with the
            campaign contract.
    """
    args = None
    if any(arg.startswith("--survival-campaign-") for arg in sys.argv[1:]):
        from training.configuration.cli import parse_train_args

        args = parse_train_args()
    campaign_phase = args.survival_campaign_phase if args is not None else None
    if campaign_phase is not None:
        assert args is not None
    if campaign_phase == "finalize":
        configuration = _prepare_training_configuration(args)
        args = configuration.args
        cfg = configuration.cfg
        run_dir = Path(args.survival_campaign_dir).expanduser().resolve()
        seeds = [int(seed) for seed in (args.seeds or [args.seed])]
        if not args.walk_forward or len(seeds) < 6 or len(set(seeds)) != len(seeds):
            raise SystemExit(
                "survival campaign finalization requires the complete seed/fold request"
            )
        validate_survival_campaign(run_dir=run_dir, cfg=cfg, args=args, create=False)
        build_survival_gate(
            cfg=cfg,
            args=args,
            run_dir=run_dir,
            seed_results=[{"seed": seed} for seed in seeds],
            seeds=seeds,
        )
        log.info("Survival campaign gate written: %s", run_dir / "survival_phase_gate.json")
        return

    if campaign_phase == "train_seed":
        assert args is not None
        completed_seed = (
            Path(args.survival_campaign_dir).expanduser().resolve()
            / "seeds"
            / f"seed{args.survival_campaign_seed}"
        )
        if (completed_seed / "run_manifest.json").is_file():
            _verify_completed_campaign_seed(completed_seed)
            log.info(
                "Seed %d artifacts are already complete; skipping duplicate training",
                args.survival_campaign_seed,
            )
            return
    _preflight_campaign_checkpoint(args)

    prep = prepare_training_run(args, futures_identity=futures_identity)
    config = prep.configuration
    data = prep.data
    assets = prep.run_assets
    seed_context = SeedRunContext(preparation=prep)
    survival_qualification = str(config.cfg.env.get("reward_mode", "dsr")).lower() == "survival"
    seed_results: list[dict[str, Any]] = []

    if campaign_phase is not None:
        campaign_args = args
        assert campaign_args is not None
        if not survival_qualification or not campaign_args.walk_forward or campaign_args.mvp:
            raise SystemExit("bounded campaign phases require uncapped survival qualification")
        seeds = list(assets.seeds)
        campaign_seed = int(campaign_args.survival_campaign_seed)
        if len(seeds) < 6 or len(set(seeds)) != len(seeds) or campaign_seed not in seeds:
            raise SystemExit("bounded campaign phase requires the configured unique seed set")
        seed_dir = assets.run_dir / "seeds" / f"seed{campaign_seed}"
        if campaign_phase == "train_seed":
            if (seed_dir / "run_manifest.json").exists():
                _verify_completed_campaign_seed(seed_dir)
                log.info(
                    "Seed %d artifacts are already complete; skipping duplicate training",
                    campaign_seed,
                )
                return
            model_dir = seed_dir / "model"
            checkpoint_identity = build_checkpoint_identity(
                campaign_id=str(campaign_args.survival_campaign_id),
                arm=str(campaign_args.confirmatory_arm),
                source_commit=str(campaign_args.expected_source_commit),
                config_sha256=str(campaign_args.expected_config_sha256),
                data_manifest_sha256=str(campaign_args.expected_data_manifest_sha256),
                phase="train_seed",
                seed=campaign_seed,
                fold=None,
                requested_transitions=int(config.cfg.ppo.total_timesteps),
            )
            resume_path: Path | None = None
            if campaign_args.resume_checkpoint:
                resume_path = Path(campaign_args.resume_checkpoint).expanduser().resolve()
                if resume_path.parent != model_dir.resolve():
                    raise SystemExit("campaign resume checkpoint must belong to the selected seed")
                try:
                    validate_checkpoint_receipt(
                        resume_path,
                        expected_identity=checkpoint_identity,
                        maximum_timesteps=int(config.cfg.ppo.total_timesteps),
                    )
                except ValueError as exc:
                    raise SystemExit(f"campaign resume checkpoint is not valid: {exc}") from exc
                campaign_args.resume_checkpoint = str(resume_path)
            else:
                resume_path = select_latest_verified_checkpoint(
                    model_dir,
                    expected_identity=checkpoint_identity,
                    maximum_timesteps=int(config.cfg.ppo.total_timesteps),
                )
                if resume_path is None and any(model_dir.glob("*.zip")):
                    raise SystemExit(
                        "campaign seed has checkpoint files but no intact, identity-matched "
                        "checkpoint; refusing to restart the fit from zero"
                    )
                if resume_path is not None:
                    campaign_args.resume_checkpoint = str(resume_path)
            config.args.resume_checkpoint = campaign_args.resume_checkpoint
            seed_results, _ = run_seed_training(seed_context, selected_seeds=[campaign_seed])
            return
        if campaign_phase == "walk_forward_fold":
            if not (seed_dir / "run_manifest.json").is_file():
                raise SystemExit(f"seed {campaign_seed} must finish training before walk-forward")
            run_walk_forward_validation(
                args=config.args,
                timesteps=int(config.cfg.ppo.total_timesteps),
                train_bars=data.train_bars,
                train_sec=data.train_sec,
                cfg=config.cfg,
                cache_dir=data.cache_dir,
                primary_sym=data.primary_sym,
                primary_ticks=data.primary_ticks,
                schedule_path=data.schedule_path,
                feature_columns=data.feature_columns,
                run_dir=seed_dir,
                env_vae=data.env_vae,
                pre_ny_by_date=data.pre_ny_by_date,
                device=config.device,
                vae_model=data.vae_model,
                seed=campaign_seed,
                only_fold=int(campaign_args.survival_campaign_fold),
                resume_checkpoint=campaign_args.resume_checkpoint,
                primary_timeframe_bars=data.primary_timeframe_bars,
                secondary_timeframe_bars=data.secondary_timeframe_bars,
                futures_identity=data.futures_identity,
                asset_class=data.asset_class,
            )
            return
        raise SystemExit(f"unsupported survival campaign phase: {campaign_phase}")

    try:
        seed_results, timesteps = run_seed_training(seed_context)
        finalize_training_run(
            cfg=config.cfg,
            args=config.args,
            is_multi_seed=assets.is_multi_seed,
            seed_results=seed_results,
            timesteps=int(timesteps),
            train_bar_count=assets.train_bar_count,
            test_bar_count=assets.test_bar_count,
            run_dir=assets.run_dir,
            feat_cache=data.feat_cache,
            feature_cache_hash=data.feature_cache_hash,
            feature_cache_mode=data.feature_cache_mode,
            feature_cache_materialized=data.feature_cache_materialized,
            feature_columns=data.feature_columns,
            seeds=assets.seeds,
        )
        for result in seed_results if survival_qualification else seed_results[-1:]:
            seed_dir = (
                assets.run_dir / "seeds" / f"seed{int(result['seed'])}"
                if assets.is_multi_seed
                else assets.run_dir
            )
            run_walk_forward_validation(
                args=config.args,
                timesteps=int(timesteps),
                train_bars=data.train_bars,
                train_sec=data.train_sec,
                cfg=config.cfg,
                cache_dir=data.cache_dir,
                primary_sym=data.primary_sym,
                primary_ticks=data.primary_ticks,
                schedule_path=data.schedule_path,
                feature_columns=data.feature_columns,
                run_dir=seed_dir,
                env_vae=data.env_vae,
                pre_ny_by_date=data.pre_ny_by_date,
                device=config.device,
                vae_model=data.vae_model,
                seed=int(result["seed"]),
                primary_timeframe_bars=data.primary_timeframe_bars,
                secondary_timeframe_bars=data.secondary_timeframe_bars,
                futures_identity=data.futures_identity,
                asset_class=data.asset_class,
            )
    except (Exception, SystemExit) as training_failure:
        if survival_qualification:
            try:
                build_survival_gate(
                    cfg=config.cfg,
                    args=config.args,
                    run_dir=assets.run_dir,
                    seed_results=seed_results,
                    seeds=assets.seeds,
                    forced_failures=[
                        "survival qualification execution failed: "
                        f"{str(training_failure) or 'SystemExit'}"
                    ],
                )
            except (Exception, SystemExit) as gate_failure:
                log.error("Survival qualification failed closed: %s", gate_failure)
        raise

    if survival_qualification:
        build_survival_gate(
            cfg=config.cfg,
            args=config.args,
            run_dir=assets.run_dir,
            seed_results=seed_results,
            seeds=assets.seeds,
        )
    log.info("Training complete. Run directory: %s", assets.run_dir)


if __name__ == "__main__":
    # Size PyTorch's pools from the cores this process was granted, before any parallel work.
    apply_process_torch_threads(max(1, read_inventory().granted_cpus))
    main()
