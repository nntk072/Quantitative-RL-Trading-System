"""Per-seed training lifecycle for the RL training composition root."""

from __future__ import annotations

import json
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import pandas as pd
from omegaconf import OmegaConf

from artifacts.atomic import write_json_atomic, write_text_atomic
from artifacts.checkpoint_resume import build_checkpoint_identity
from artifacts.plot_sources import record_plot_sources
from configuration.paths import repository_root
from decisioning.contracts import DecisionProvider
from evaluation import account_path_metric_inputs, calculate_metrics, evaluation_periods_per_year
from evaluation.period_role import (
    evaluation_input_end,
    evaluation_period_role,
    evaluation_stages,
    stage_switch_enabled,
)
from evaluation.reporting.run_artifact_writer import save_run
from evaluation.reporting.run_manifest import (
    build_stop_candidate_schema,
    build_training_run_manifest,
    file_sha256,
    write_run_manifest,
)
from evaluation.reporting.run_summary import ratio_metric_display
from evaluation.rollout.trained_policy_rollout import BAR_CLOSE_EXPOSURE_MEASURE, evaluate_provider
from features.context.policy_market import (
    POLICY_MARKET_CONTEXT_VERSION,
)
from learning.contracts import FitResult
from learning.rl.agent import build_agent
from learning.rl.auxiliary import AuxiliaryTrainerCallback
from learning.rl.callbacks import (
    BestCheckpointEvalCallback,
    ClipLogStdCallback,
    EarlyAbortCallback,
    EpisodeEquityCallback,
    LagrangianRiskCallback,
    LearningDiagnosticsCallback,
    PeriodicCheckpointCallback,
    ProgressLoggerCallback,
    TrainingProgressCallback,
)
from learning.rl.checkpoint import is_sb3_box_model, load_sb3_training_checkpoint
from learning.rl.ppo import install_post_update_std_clip
from learning.rl.rollout_geometry import ppo_rollout_geometry_manifest
from market_data.loading.ticks import ticks_covering
from market_data.splits.definitions import slice_window
from trading.policy import resolve_trading_policy
from training.artifacts import (
    action_schema_manifest,
    observation_account_dim,
    observation_schema_manifest,
    observation_space_shapes,
    save_seed_artifacts,
    sequence_feature_schema_manifest,
    training_protocol_manifest,
    write_evaluation_artifacts,
    write_run_config_snapshot,
)
from training.artifacts import (
    action_space_width as get_action_space_width,
)
from training.artifacts.flags import strict_nonnegative_int
from training.callbacks.activity import (
    assess_dead_rollouts,
    assess_train_activity,
    dead_rollout_limit,
    merge_resumed_diagnostics,
)
from training.callbacks.dashboard import TrainingDashboardCallback, ppo_log_interval
from training.callbacks.debug_trace import install_flight_recorder
from training.callbacks.equity import assess_train_equity
from training.runner.seed import _direction_summary, _setup_rngs
from training.runner.seed_stages import (
    EvaluatedSeedRun,
    PersistedSeedRun,
    PreparedSeedRun,
    TrainedSeedRun,
)
from training.runner.setup_runtime import TrainingPreparation
from training.setup.callbacks import (
    _dashboard_block,
    _early_abort_callback,
    _periodic_checkpoint_callback,
)
from training.setup.environments import (
    _evaluate_final_split,
    _training_episodic,
    build_eval_common,
    build_sb3_provider,
    fill_delay_ms,
    final_evaluation_deterministic,
    make_env,
    strategy_from_cfg,
)
from training.setup.learner import build_fit_request, build_training_learner
from training.setup.model_state import _initialize_value_head
from training.setup.policy_diagnostics import (
    _log_effective_ppo,
    _training_architecture_provenance,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _log_train_survival_status(
    *,
    survival_objective: bool,
    train_result: dict[str, Any],
    train_gate: dict[str, Any],
    train_activity_gate: dict[str, Any],
    n_trades: int,
) -> None:
    """Log full-split survival and portfolio diagnostics under their own meanings.

    Args:
        survival_objective: Whether this run is in the survival-qualification phase.
        train_result: Full-split replay outcome and breach counts.
        train_gate: Hard-risk and auxiliary equity/policy-fit assessment.
        train_activity_gate: Activity diagnostic for the training replay.
        n_trades: Number of closed trades in the training replay.
    """
    if survival_objective:
        breach_count = train_result.get("n_breach_sessions")
        survival_ok = (
            train_gate.get("hard_risk_ok") is True
            and train_result.get("survived_full_year") is True
            and train_result.get("completed_data_split") is True
            and isinstance(breach_count, int)
            and not isinstance(breach_count, bool)
            and breach_count == 0
        )
        if survival_ok:
            log.info("TRAIN_FULL_SPLIT_SURVIVAL PASS")
        else:
            log.error(
                "TRAIN_FULL_SPLIT_SURVIVAL FAIL survived=%s completed=%s "
                "breach_sessions=%s hard_risk_ok=%s",
                train_result.get("survived_full_year"),
                train_result.get("completed_data_split"),
                breach_count,
                train_gate.get("hard_risk_ok"),
            )
        log.info(
            "TRAIN_PORTFOLIO_FIT_DIAGNOSTIC %s reason=%s",
            "PASS" if train_gate.get("ok") else "MISS",
            train_gate.get("reason", ""),
        )
        log.info(
            "TRAIN_ACTIVITY_DIAGNOSTIC status=%s trades=%d",
            train_activity_gate.get("status", "unknown"),
            n_trades,
        )
        return

    if not train_gate["ok"]:
        log.error("TRAIN_SURVIVAL_GATE FAIL %s", train_gate)
    else:
        log.info("TRAIN_SURVIVAL_GATE PASS")
    if not train_activity_gate["ok"]:
        log.error("TRAIN_ACTIVITY_GATE FAIL %s", train_activity_gate)
    else:
        log.info(
            "TRAIN_ACTIVITY_GATE PASS trades=%d status=%s",
            n_trades,
            train_activity_gate["status"],
        )


def _learning_diagnostics_enabled(
    algo: str, quality_enabled: bool, trade_setup_enabled: bool
) -> bool:
    """Return whether the PPO rollout diagnostics callback should be attached.

    Args:
        algo: Resolved learning algorithm name.
        quality_enabled: Whether quality rollout diagnostics are enabled.
        trade_setup_enabled: Whether trade-setup diagnostics are enabled.

    Returns:
        ``True`` only for ``ppo`` when quality or trade-setup diagnostics are enabled.
    """
    return algo == "ppo" and (quality_enabled or trade_setup_enabled)


@dataclass(slots=True)
class SeedRunContext:
    """Prepared configuration, data, and assets shared by one seed lifecycle."""

    preparation: TrainingPreparation


class SeedRunner:
    """Execute one seed through preparation, learning, evaluation, and export."""

    # (result, metrics, bars, secondary bars) of the development-validation stage, when one ran.
    validation_stage: tuple[Any, Any, Any, Any] | None = None

    def __init__(self, context: SeedRunContext, seed: int) -> None:
        """Create the runner for one seed and its state holders.

        Args:
            context: Preparation state shared by the configured seeds.
            seed: Seed this runner fits and evaluates.
        """
        self.context = context
        self.seed = int(seed)
        self.fit_result: FitResult | None = None
        self.initial_timesteps = 0
        self.optimizer_updates_before = 0
        self.model_path: Path | None = None
        self.dead_rollouts: dict[str, Any] | None = None
        self.provider: DecisionProvider | None = None
        self.development_only = (
            context.preparation.configuration.cfg.evaluation.get("development_only", False) is True
        )
        self.test_result: dict[str, Any] | None = None
        self.test_m: Any | None = None
        self.final_eval_deterministic = final_evaluation_deterministic(
            context.preparation.configuration.cfg
        )

    def _ppo_rollout_geometry(self) -> dict[str, Any] | None:
        """Return effective PPO geometry and observed transition accounting.

        Returns:
            PPO rollout and transition counts, or ``None`` for non-PPO fits.
        """
        cfg = self.context.preparation.configuration.cfg
        args = self.context.preparation.configuration.args
        if str(args.algo).lower() != "ppo" or self.fit_result is None:
            return None
        ppo_config = cfg.get("ppo")
        if ppo_config is None:
            return None
        model = self.model
        return ppo_rollout_geometry_manifest(
            model,
            configured_n_steps=int(ppo_config.n_steps),
            requested_fit_steps=int(self.fit_result.requested_steps),
            initial_timesteps=int(getattr(self, "initial_timesteps", 0)),
            optimizer_updates_before=int(getattr(self, "optimizer_updates_before", 0)),
        )

    def _training_phase(self) -> str:
        """Return the explicitly authorized phase represented by this fit.

        Returns:
            The survival, post-survival portfolio, or authorized direct phase.

        Raises:
            RuntimeError: If the fit is neither survival-qualified nor directly authorized.
        """
        configuration = self.context.preparation.configuration
        cfg = configuration.cfg
        if str(cfg.env.get("reward_mode", "dsr")).strip().lower() == "survival":
            return "survival_qualification"
        args = getattr(configuration, "args", None)
        # Direct authorization wins: a crash-recovery resume of a gate-free run has no gate manifest.
        if cfg.training.get("require_survival_gate_for_portfolio", True) is False:
            return "direct_economic_optimization"
        if getattr(args, "resume_checkpoint", None):
            return "portfolio_after_survival"
        raise RuntimeError(
            "non-survival training has neither a survival gate nor direct authorization"
        )

    @staticmethod
    def _bundle_eval_factory(env_spec: Any) -> Any:
        """Return a factory that builds bundle evaluation environments from an environment spec.

        Args:
            env_spec: Environment specification used to build each evaluation environment.

        Returns:
            A ``partial`` of ``make_bundle_env`` bound to ``env_spec``.
        """
        from simulation.environment.worker import make_bundle_env

        return partial(make_bundle_env, env_spec)

    def prepare_training(self) -> PreparedSeedRun:
        """Create the seed environment, learner, callbacks, and checkpoint context before any fit.

        Returns:
            The prepared seed run holding the environment, model, and checkpoint state.

        Raises:
            FileNotFoundError: When a configured resume checkpoint does not exist.
            ValueError: When a resume checkpoint is more than one rollout past the requested steps, its stop-candidate
                schema differs from the current config, or the dead-rollout limit is set for a non-PPO learner.
        """
        ctx = self.context
        args = ctx.preparation.configuration.args
        cfg = ctx.preparation.configuration.cfg
        if not stage_switch_enabled(cfg, "training"):
            raise NotImplementedError(
                "evaluation.run_stages.training=false is not supported: fitting always runs"
            )
        seed = self.seed
        seeds = ctx.preparation.run_assets.seeds
        is_multi_seed = ctx.preparation.run_assets.is_multi_seed
        run_dir = ctx.preparation.run_assets.run_dir
        model_dir = ctx.preparation.run_assets.model_dir
        train_env_spec = ctx.preparation.run_assets.train_env_spec
        train_bars = ctx.preparation.data.train_bars
        train_feat = ctx.preparation.data.train_feat
        env_vae = ctx.preparation.data.env_vae
        pre_ny_by_date = ctx.preparation.data.pre_ny_by_date
        obs_mmap = ctx.preparation.run_assets.obs_mmap
        primary_ticks = ctx.preparation.data.primary_ticks
        device = ctx.preparation.configuration.device
        vae_model = ctx.preparation.data.vae_model
        lagrangian_cb = ctx.preparation.configuration.lagrangian_cb
        _setup_rngs(seed)
        phase_timings_seconds: dict[str, float] = {}
        log.info("=== Seed %d / %d ===", seed, len(seeds))

        if is_multi_seed:
            seed_dir = run_dir / "seeds" / f"seed{seed}"
            seed_model_dir = seed_dir / "model"
            seed_model_dir.mkdir(parents=True, exist_ok=True)
        else:
            seed_dir = run_dir
            seed_model_dir = model_dir

        log.info("Creating training environment...")
        if train_env_spec is not None:
            from simulation.environment.worker import make_bundle_env

            train_env = make_bundle_env(train_env_spec)
            env_factory = partial(make_bundle_env, train_env_spec)
        else:
            train_env = make_env(
                train_bars,
                train_feat,
                cfg,
                algo=args.algo,
                reward=args.reward,
                episodic=_training_episodic(cfg),
                use_vae=args.use_vae,
                vae=env_vae,
                pre_ny_by_date=pre_ny_by_date,
                obs_features_mmap=obs_mmap,
                tickbook=ticks_covering(
                    primary_ticks,
                    train_bars,
                    source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                ),
                arch=args.arch,
            )
            env_factory = partial(
                make_env,
                train_bars,
                train_feat,
                cfg,
                algo=args.algo,
                reward=args.reward,
                use_vae=args.use_vae,
                vae=env_vae,
                pre_ny_by_date=pre_ny_by_date,
                obs_features_mmap=obs_mmap,
                tickbook=ticks_covering(
                    primary_ticks,
                    train_bars,
                    source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                ),
                arch=args.arch,
            )

        timesteps = cfg.ppo.total_timesteps if not args.mvp else cfg.training.total_timesteps_mvp
        checkpoint_identity = None
        resume_checkpoint_identity = None
        if getattr(args, "survival_campaign_phase", None) == "train_seed":
            checkpoint_identity = build_checkpoint_identity(
                campaign_id=str(args.survival_campaign_id),
                arm=str(args.confirmatory_arm),
                source_commit=str(args.expected_source_commit),
                config_sha256=str(args.expected_config_sha256),
                data_manifest_sha256=str(args.expected_data_manifest_sha256),
                phase="train_seed",
                seed=int(seed),
                fold=None,
                requested_transitions=int(timesteps),
            )
        elif getattr(args, "registered_study_id", None):
            from evaluation.reporting.run_manifest import source_state
            from training.configuration.studio_checkpoint import (
                interrupted_studio_run,
                registered_checkpoint_identity,
            )

            root = repository_root(__file__)
            source = source_state(root)
            if not source.get("available") or source.get("dirty_files") != []:
                raise ValueError("registered checkpoint requires a clean source revision")
            write_run_config_snapshot(seed_dir, cfg)
            checkpoint_identity = registered_checkpoint_identity(
                root=root,
                run=seed_dir,
                cfg=cfg,
                args=args,
                seed=int(seed),
                source_commit=str(source["head"]),
            )
            if args.resume_checkpoint:
                resume_checkpoint_identity = registered_checkpoint_identity(
                    root=root,
                    run=interrupted_studio_run(root, Path(args.resume_checkpoint)),
                    cfg=cfg,
                    args=args,
                    seed=int(seed),
                    source_commit=str(source["head"]),
                )
        checkpoint_callback = _periodic_checkpoint_callback(
            cfg,
            seed_model_dir,
            checkpoint_identity=checkpoint_identity,
        )

        log.info("Training %s for %d timesteps...", args.algo.upper(), timesteps)

        if args.resume_checkpoint:
            from learning.rl.agent import build_vector_env, validate_model_architecture

            resume_path = Path(args.resume_checkpoint)
            if not resume_path.is_file():
                raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
            resume_env = build_vector_env(train_env, cfg, env_factory)
            model = load_sb3_training_checkpoint(
                resume_path,
                env=resume_env,
                device=device,
                algo=str(args.algo),
                require_receipt=(checkpoint_identity is not None),
                expected_identity=(
                    resume_checkpoint_identity
                    if getattr(args, "registered_study_id", None)
                    else checkpoint_identity
                ),
                maximum_timesteps=int(timesteps) if checkpoint_identity is not None else None,
                expected_checkpoint_sha256=getattr(args, "resume_checkpoint_sha256", None),
                expected_receipt_sha256=getattr(args, "resume_receipt_sha256", None),
            )
            validate_model_architecture(model, args.arch, use_vae=args.use_vae)
            from learning.rl.agent import (
                validate_model_candidate_geometry_observation_schema,
                validate_model_observation_schema,
                validate_model_trade_setup_observation_schema,
            )

            validate_model_observation_schema(
                model,
                train_env.observation_schema,
                allow_legacy_v1=bool(args.allow_legacy_observation_schema),
            )
            validate_model_trade_setup_observation_schema(
                model,
                train_env.trade_setup_observation_schema,
            )
            validate_model_candidate_geometry_observation_schema(
                model,
                train_env.candidate_geometry_observation_schema,
            )
            overshoot = int(model.num_timesteps) - int(timesteps)
            # PPO rounds the last rollout up, so a finished run ends up to one rollout past the target.
            rollout_steps = int(getattr(model, "n_steps", 0)) * int(getattr(model, "n_envs", 1))
            if overshoot > rollout_steps:
                raise ValueError(
                    f"resume checkpoint has {model.num_timesteps} steps, exceeding requested {timesteps}"
                )
            learning_timesteps = max(0, -overshoot)
            log.info(
                "Resuming %s from %s at %d/%d steps; %d remain",
                str(args.algo).upper(),
                resume_path,
                model.num_timesteps,
                timesteps,
                learning_timesteps,
            )
        else:
            model = build_agent(
                train_env,
                cfg,
                arch=args.arch,
                algo=args.algo,
                device=device,
                use_vae=args.use_vae,
                vae=vae_model,
                env_fn=env_factory,
                seed=int(seed),
            )
            learning_timesteps = int(timesteps)
        self.initial_timesteps = int(getattr(model, "num_timesteps", 0))
        self.optimizer_updates_before = int(getattr(model, "_n_updates", 0))
        stop_candidate_schema = build_stop_candidate_schema(cfg)
        checkpoint_stop_schema = getattr(model, "stop_candidate_schema", None)
        if args.resume_checkpoint and checkpoint_stop_schema != stop_candidate_schema:
            raise ValueError(
                "resume checkpoint stop-candidate schema is missing or differs from the current "
                "run config; do not resume under a silently changed stop menu"
            )
        model.stop_candidate_schema = stop_candidate_schema
        _log_effective_ppo(model, cfg, algo=args.algo)

        aux_cb = None
        aux_cfg = getattr(cfg, "auxiliary", None)
        if aux_cfg is not None and float(aux_cfg.get("aux_weight", 0.0)) > 0.0:
            aux_cb = AuxiliaryTrainerCallback(
                prediction_horizon=int(aux_cfg.get("prediction_horizon", 5)),
                aux_weight=float(aux_cfg.get("aux_weight", 0.1)),
                lr=float(aux_cfg.get("lr", 1e-4)),
                grad_steps=int(aux_cfg.get("grad_steps", 4)),
                batch_windows=int(aux_cfg.get("batch_windows", 256)),
            )
            log.info(
                "Auxiliary loss enabled: aux_weight=%.3f horizon=%d",
                aux_cb.aux_weight,
                aux_cb.prediction_horizon,
            )

        callbacks: list[
            PeriodicCheckpointCallback
            | AuxiliaryTrainerCallback
            | BestCheckpointEvalCallback
            | ProgressLoggerCallback
            | TrainingProgressCallback
            | LearningDiagnosticsCallback
            | LagrangianRiskCallback
            | ClipLogStdCallback
            | EpisodeEquityCallback
            | EarlyAbortCallback
            | TrainingDashboardCallback
        ] = [c for c in (lagrangian_cb, checkpoint_callback, aux_cb) if c is not None]

        progress_log_every = int(cfg.training.get("progress_log_every", 0))
        if progress_log_every > 0:
            callbacks.append(
                TrainingProgressCallback(
                    log_every=progress_log_every,
                    total_timesteps=timesteps,
                )
            )

        callbacks.append(EpisodeEquityCallback(log_path=seed_model_dir / "episode_equity.csv"))
        trade_setup_diagnostics_enabled = bool(cfg.env.get("trade_setup_actions", False))
        # Dead-rollout limits need PPO diagnostics, so they are attached here and other learners are rejected early.
        dead_limit = dead_rollout_limit(cfg.training.get("max_dead_rollout_fraction"))
        if dead_limit is not None and str(args.algo) != "ppo":
            raise ValueError("training.max_dead_rollout_fraction requires algo=ppo")
        if dead_limit is not None or _learning_diagnostics_enabled(
            str(args.algo),
            bool(cfg.get("quality_diagnostics", {}).get("enabled", False)),
            trade_setup_diagnostics_enabled,
        ):
            callbacks.append(
                LearningDiagnosticsCallback(log_path=seed_model_dir / "learning_diagnostics.csv")
            )
        abort_cb = _early_abort_callback(cfg)
        if abort_cb is not None and getattr(args, "registered_study_id", None):
            abort_cb.stop_marker = seed_dir / "fit_end_latch.json"
        if abort_cb is not None:
            callbacks.append(abort_cb)
        self.phase_timings_seconds = phase_timings_seconds
        self.seed_dir = seed_dir
        self.seed_model_dir = seed_model_dir
        self.train_env = train_env
        self.env_factory = env_factory
        self.timesteps = int(timesteps)
        self.model = model
        self.learning_timesteps = int(learning_timesteps)
        self.stop_candidate_schema = stop_candidate_schema
        self.callbacks = callbacks
        self.abort_cb = abort_cb
        return PreparedSeedRun(
            seed=seed,
            seed_dir=seed_dir,
            model_dir=seed_model_dir,
            environment=train_env,
            model=model,
            requested_timesteps=int(timesteps),
        )

    def train_model(self) -> TrainedSeedRun:
        """Fit the learner and retain the checkpoint, activity, and timing evidence.

        Returns:
            The trained seed run with the model path, fit result, and any abort reason.

        Raises:
            RuntimeError: When frame-based viability evaluation lacks training bars or features, or development checkpoint
                selection lacks a bounded validation environment.
        """
        ctx = self.context
        args = ctx.preparation.configuration.args
        cfg = ctx.preparation.configuration.cfg
        train_env = self.train_env
        model = self.model
        callbacks = self.callbacks
        seed_model_dir = self.seed_model_dir
        seed_dir = self.seed_dir
        timesteps = self.timesteps
        learning_timesteps = self.learning_timesteps
        abort_cb = self.abort_cb
        phase_timings_seconds = self.phase_timings_seconds
        train_bar_count = ctx.preparation.run_assets.train_bar_count
        best_bars = ctx.preparation.run_assets.best_bars
        best_features = ctx.preparation.run_assets.best_features
        train_bars = ctx.preparation.data.train_bars
        train_feat = ctx.preparation.data.train_feat
        test_bars = getattr(ctx.preparation.data, "test_bars", None)
        test_feat = getattr(ctx.preparation.data, "test_feat", None)
        obs_mmap = ctx.preparation.run_assets.obs_mmap
        bundle_path = ctx.preparation.run_assets.bundle_path
        train_env_spec = ctx.preparation.run_assets.train_env_spec
        train_eval_spec = ctx.preparation.run_assets.train_eval_spec
        cache_dir = ctx.preparation.data.cache_dir
        feat_cache = ctx.preparation.data.feat_cache
        primary_ticks = ctx.preparation.data.primary_ticks
        env_vae = ctx.preparation.data.env_vae
        pre_ny_by_date = ctx.preparation.data.pre_ny_by_date
        dashboard_bars = ctx.preparation.run_assets.dashboard_bars
        dashboard_features = ctx.preparation.run_assets.dashboard_features
        period_role = evaluation_period_role(cfg)
        development_checkpoint_selection = (
            period_role == "development_validation" and not self.development_only
        )
        survival_objective = str(cfg.env.get("reward_mode", "dsr")).strip().lower() == "survival"
        if development_checkpoint_selection:
            test_eval_spec = getattr(ctx.preparation.run_assets, "test_eval_spec", None)
            if test_eval_spec is not None:
                best_eval_factory = self._bundle_eval_factory(test_eval_spec)
            else:
                if test_bars is None or test_feat is None:
                    raise RuntimeError(
                        "development checkpoint selection requires a bounded validation environment"
                    )
                best_eval_factory = partial(
                    make_env,
                    test_bars,
                    test_feat,
                    cfg,
                    algo=args.algo,
                    reward=args.reward,
                    episodic=False,
                    use_vae=args.use_vae,
                    vae=env_vae,
                    pre_ny_by_date=pre_ny_by_date,
                    tickbook=ticks_covering(
                        primary_ticks,
                        test_bars,
                        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                    ),
                    arch=args.arch,
                )
            self.checkpoint_selection = {
                "scope": "development_validation",
                "metric": "mean_end_equity",
                "feasibility": "finite_end_equity_and_no_breach_events",
                "no_trade_eligible": not survival_objective,
                "tie_break": "earliest_checkpoint_with_maximum_score",
                "restores_selected_checkpoint": not survival_objective,
            }
        else:
            # Legacy training-prefix diagnostics; they never read report rows.
            short_n = min(20_000, train_bar_count)
            short_bars = best_bars if best_bars is not None else train_bars.iloc[:short_n]
            short_feat = best_features if best_features is not None else train_feat.iloc[:short_n]
            if bundle_path is not None and train_env_spec is not None:
                from simulation.environment.bundles import build_env_bundle
                from simulation.environment.spec import EnvSpec
                from simulation.environment.worker import make_bundle_env

                short_bundle = build_env_bundle(
                    cache_dir,
                    short_bars,
                    short_feat,
                    cfg,
                    raw_columns=list(strategy_from_cfg(cfg)[0].raw_columns),
                    feature_config_hash=feat_cache.stem,
                    tickbook=ticks_covering(
                        primary_ticks,
                        short_bars,
                        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                    ),
                    pre_ny_by_date=None,
                )
                best_eval_spec = EnvSpec.from_cfg(
                    cfg,
                    algo=args.algo,
                    reward=args.reward,
                    arch=args.arch,
                    bundle_dir=str(short_bundle),
                    episodic=False,
                    evaluation=True,
                )
                best_eval_factory = partial(make_bundle_env, best_eval_spec)
            else:
                best_eval_factory = partial(
                    make_env,
                    short_bars,
                    short_feat,
                    cfg,
                    algo=args.algo,
                    reward=args.reward,
                    episodic=False,
                    use_vae=args.use_vae,
                    vae=env_vae,
                    pre_ny_by_date=pre_ny_by_date,
                    tickbook=ticks_covering(
                        primary_ticks,
                        short_bars,
                        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                    ),
                    arch=args.arch,
                )
            self.checkpoint_selection = {
                "scope": "training_prefix_diagnostic",
                "metric": "mean_end_equity",
                "feasibility": "finite_end_equity_no_breach_and_at_least_one_trade",
                "no_trade_eligible": False,
                "tie_break": "earliest_checkpoint_with_maximum_score",
                "restores_selected_checkpoint": False,
            }
        if train_eval_spec is not None:
            viability_eval_factory = self._bundle_eval_factory(train_eval_spec)
        else:
            if train_bars is None or train_feat is None:
                raise RuntimeError(
                    "frame-based viability evaluation requires training bars and features"
                )
            viability_eval_factory = partial(
                make_env,
                train_bars,
                train_feat,
                cfg,
                algo=args.algo,
                reward=args.reward,
                episodic=False,
                use_vae=args.use_vae,
                vae=env_vae,
                pre_ny_by_date=pre_ny_by_date,
                obs_features_mmap=obs_mmap,
                tickbook=ticks_covering(
                    primary_ticks,
                    train_bars,
                    source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                ),
                arch=args.arch,
            )

        configured_eval_freq = int(cfg.ppo.get("checkpoint_freq", timesteps))
        best_eval_freq = max(1, min(max(1, configured_eval_freq), timesteps))
        best_cb = BestCheckpointEvalCallback(
            eval_env_factory=best_eval_factory,
            eval_freq=best_eval_freq,
            best_model_path=seed_model_dir / "ppo_best",
            viability_eval_env_factory=viability_eval_factory,
            viability_eval_freq=5_000_000,
            survival_objective=survival_objective,
            allow_no_trade=development_checkpoint_selection and not survival_objective,
            restore_best_model=development_checkpoint_selection and not survival_objective,
        )
        if getattr(args, "registered_study_id", None):
            best_cb.stop_marker = seed_dir / "fit_end_latch.json"
        self.best_checkpoint_callback = best_cb
        callbacks.append(best_cb)

        progress_log = seed_model_dir / "training_log.csv"
        callbacks.append(
            ProgressLoggerCallback(
                log_path=progress_log,
                live_seed=int(self.seed) if getattr(args, "registered_study_id", None) else None,
                target_steps=int(timesteps) if getattr(args, "registered_study_id", None) else None,
            )
        )
        if args.algo == "ppo" and is_sb3_box_model(model):
            callbacks.append(
                ClipLogStdCallback(
                    log_std_min=float(cfg.ppo.get("log_std_min", -0.7)),
                    log_std_max=float(cfg.ppo.get("log_std_max", 0.0)),
                )
            )

        eval_common, _strategy, _strategy_reward, _strategy_weight, strategy_actions = (
            build_eval_common(cfg, args, env_vae, pre_ny_by_date, arch=args.arch)
        )
        self.provider = build_sb3_provider(model, str(eval_common["observation_schema_version"]))
        dash = _dashboard_block(cfg)
        if bool(dash.get("enabled", True)):
            eval_bars = int(dash.get("eval_bars", 20_000))
            slice_n = min(eval_bars, train_bar_count)
            dash_bars = dashboard_bars if dashboard_bars is not None else train_bars.iloc[:slice_n]
            dash_feat = (
                dashboard_features if dashboard_features is not None else train_feat.iloc[:slice_n]
            )

            def _dashboard_eval() -> dict[str, Any]:
                """Evaluate the fitted provider on the training prefix for the dashboard.

                Returns:
                    Metrics mapping for the training-prefix monitor, labelled ``training_prefix_monitor``.

                Raises:
                    RuntimeError: When no decision provider exists for evaluation.
                """
                if self.provider is None:
                    raise RuntimeError("decision provider was not created for evaluation")
                result = evaluate_provider(
                    self.provider,
                    bars=dash_bars,
                    features=dash_feat,
                    max_episode_steps=None,
                    deterministic=False,
                    tickbook=ticks_covering(
                        primary_ticks,
                        dash_bars,
                        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
                    ),
                    **eval_common,
                )
                metrics = calculate_metrics(
                    result["equity"],
                    trades=result["trades"],
                    n_sessions=result.get("n_sessions", 1),
                    n_breach_sessions=result.get("n_breach_sessions", 0),
                    periods_per_year=evaluation_periods_per_year(cfg),
                    **account_path_metric_inputs(result),
                )
                n_steps = max(1, int(result.get("n_steps", 1)))
                from evaluation.metrics.decision_diversity import (
                    format_diversity_text,
                    thresholds_from_mapping,
                )

                diversity = format_diversity_text(
                    result["trades"],
                    thresholds_from_mapping(dash.get("diversity")),
                )
                return {
                    "evaluated_bars": int(len(dash_bars)),
                    "evaluation_split": "training_prefix_monitor",
                    "return_pct": float(metrics.total_return_pct),
                    "total_pnl": float(metrics.total_pnl),
                    "account_currency": str(cfg.account.currency),
                    "sharpe": metrics.sharpe,
                    "sharpe_availability": metrics.ratio_availability.get("sharpe"),
                    "sharpe_denominator": metrics.ratio_denominators.get("sharpe"),
                    "sharpe_sample_count": metrics.ratio_sample_counts.get("sharpe"),
                    "sortino": metrics.sortino,
                    "sortino_availability": metrics.ratio_availability.get("sortino"),
                    "sortino_denominator": metrics.ratio_denominators.get("sortino"),
                    "sortino_sample_count": metrics.ratio_sample_counts.get("sortino"),
                    "max_drawdown": float(metrics.max_drawdown),
                    "profit_factor": metrics.profit_factor,
                    "profit_factor_availability": metrics.ratio_availability.get("profit_factor"),
                    "profit_factor_denominator": metrics.ratio_denominators.get("profit_factor"),
                    "profit_factor_sample_count": metrics.ratio_sample_counts.get("profit_factor"),
                    "win_rate": float(metrics.win_rate),
                    "avg_trade": float(metrics.avg_trade),
                    "n_trades": float(metrics.n_trades),
                    "turnover": float(metrics.turnover),
                    "reward_mean": float(result.get("reward_sum", 0.0)) / n_steps,
                    "trading_policy_mode": result.get("trading_policy_mode", "legacy"),
                    "cumulative_payouts": float(result.get("cumulative_payouts", 0.0)),
                    "cycle_count": int(result.get("cycle_count", 0)),
                    "cycle_successes": int(result.get("cycle_successes", 0)),
                    "cycle_failures": int(result.get("cycle_failures", 0)),
                    "total_economic_value": float(result.get("total_economic_value", 0.0)),
                    "diversity_text": diversity,
                }

            callbacks.append(
                TrainingDashboardCallback(
                    total_timesteps=timesteps,
                    eval_every=int(dash.get("eval_every", 100_000)),
                    eval_fn=_dashboard_eval,
                    log_path=seed_model_dir / "dashboard_log.csv",
                    log_every=int(dash.get("log_every", 100_000)),
                    prior_every=int(dash.get("prior_every", 100_000)),
                    isolate_eval_rng=bool(dash.get("isolate_eval_rng", True)),
                )
            )

        log_every = int(dash.get("log_every", 100_000))
        if args.algo == "ppo":
            log_interval = ppo_log_interval(
                n_steps=int(model.n_steps),
                n_envs=int(model.n_envs),
                log_every=log_every,
            )
            log.info("SB3 log every %d rollouts (~%d env steps)", log_interval, log_every)
        else:
            log_interval = int(cfg.sac.get("log_interval", 4))
            log.info("SB3 off-policy episode log interval=%d", log_interval)
        if args.algo == "ppo" and is_sb3_box_model(model):
            install_post_update_std_clip(
                model,
                float(cfg.ppo.get("log_std_min", -0.7)),
                float(cfg.ppo.get("log_std_max", 0.0)),
            )
        debug_cfg = cfg.training.get("debug", {})
        if bool(debug_cfg.get("enabled", False)):
            install_flight_recorder(model, seed_dir, thresholds=debug_cfg)
        _initialize_value_head(model, resumed=bool(args.resume_checkpoint))
        phase_started = time.perf_counter()
        fit_request = build_fit_request(
            dataset_record=ctx.preparation.data.dataset_records["train_bars"],
            instrument_id=ctx.preparation.data.primary_sym,
            config=cfg,
            input_schema={
                "observation": observation_schema_manifest(train_env),
                "sequence": sequence_feature_schema_manifest(train_env),
            },
            seed=self.seed,
            requested_steps=int(learning_timesteps),
        )
        model_path = seed_model_dir / "ppo_final"
        learner = build_training_learner(
            model=model,
            callbacks=cast(Any, callbacks),
            checkpoint_path=model_path,
            log_interval=log_interval,
            reset_num_timesteps=not bool(args.resume_checkpoint),
        )
        from training.configuration.studio_checkpoint import registered_fit_lease

        with (
            registered_fit_lease(seed_dir)
            if getattr(args, "registered_study_id", None)
            else nullcontext()
        ):
            self.fit_result = learner.fit(fit_request)
        self.model_path = model_path
        if learning_timesteps == 0 and args.resume_checkpoint:
            best_cb.model = model
            best_cb._run_eval()
        phase_timings_seconds["ppo_learn"] = time.perf_counter() - phase_started
        diagnostics_path = seed_model_dir / "learning_diagnostics.csv"
        lineage_diagnostics = pd.read_csv(diagnostics_path) if diagnostics_path.is_file() else None
        if args.resume_checkpoint:
            earlier_path = Path(str(args.resume_checkpoint)).parent / "learning_diagnostics.csv"
            lineage_diagnostics = merge_resumed_diagnostics(
                pd.read_csv(earlier_path) if earlier_path.is_file() else None,
                lineage_diagnostics,
                resumed_at=int(getattr(self, "initial_timesteps", 0)),
            )
            if lineage_diagnostics is not None:
                lineage_diagnostics.to_csv(diagnostics_path, index=False)
        self.dead_rollouts = assess_dead_rollouts(
            lineage_diagnostics,
            max_fraction=cfg.training.get("max_dead_rollout_fraction"),
        )
        if not self.dead_rollouts["ok"]:
            log.error("TRAIN_DEAD_ROLLOUT_GATE FAIL %s", self.dead_rollouts["reason"])
        log.info("PHASE_TIMING ppo_learn_seconds=%.3f", phase_timings_seconds["ppo_learn"])
        abort_reason = abort_cb.reason if abort_cb is not None else None
        if best_cb.viability_failure_reason is not None:
            abort_reason = best_cb.viability_failure_reason
        if abort_reason:
            write_text_atomic(
                seed_dir / "early_abort.json",
                json.dumps(
                    {"reason": abort_reason, "timesteps": int(model.num_timesteps)},
                    indent=2,
                ),
            )
            log.error("EARLY_ABORT %s at timesteps=%s", abort_reason, model.num_timesteps)

        self.eval_common = eval_common
        self.strategy_actions = strategy_actions
        self.progress_log = progress_log
        self.abort_reason = abort_reason
        if self.fit_result is None:
            raise RuntimeError("learner did not return a fit result")
        return TrainedSeedRun(
            model_path=model_path,
            fit_result=self.fit_result,
            abort_reason=abort_reason,
        )

    def _write_training_progress_artifacts(self) -> None:
        """Write progress plots from learner logs without reading evaluation data."""
        ctx = self.context
        cfg = ctx.preparation.configuration.cfg
        seed_model_dir = self.seed_model_dir
        progress_log = self.progress_log
        try:
            from training.reporting.training_curves import (
                save_dashboard_plots,
                save_training_plots,
            )

            save_training_plots(
                progress_log,
                out_dir=seed_model_dir,
                dpi=getattr(cfg.output, "dpi", 150),
                save_html=getattr(cfg.output, "save_html", False),
            )
            if bool(cfg.env.get("trade_setup_actions", False)):
                from evaluation.reporting.trade_setup_plots import write_trade_setup_learning_plots

                trade_setup_plots = write_trade_setup_learning_plots(
                    seed_model_dir / "learning_diagnostics.csv",
                    seed_model_dir,
                    dpi=getattr(cfg.output, "dpi", 150),
                )
                if trade_setup_plots:
                    log.info("Saved trade-setup learning plots: %s", trade_setup_plots)
            save_dashboard_plots(
                seed_model_dir / "dashboard_log.csv",
                out_dir=seed_model_dir,
                dpi=getattr(cfg.output, "dpi", 150),
                save_html=getattr(cfg.output, "save_html", False),
            )
        except Exception as exc:
            log.warning("Training progress plots skipped: %s", exc)

    def evaluate_test_split(self) -> None:
        """Evaluate the fitted provider on the report-only test split.

        Raises:
            RuntimeError: When the seed is development-only, no decision provider exists, or the learner produced no final
                checkpoint path.
        """
        if self.development_only:
            raise RuntimeError("development-only runs must not evaluate the report-only split")
        ctx = self.context
        cfg = ctx.preparation.configuration.cfg
        seed = self.seed
        provider = self.provider
        if provider is None:
            raise RuntimeError("decision provider was not created for evaluation")
        phase_timings_seconds = self.phase_timings_seconds
        eval_common = self.eval_common
        test_eval_spec = ctx.preparation.run_assets.test_eval_spec
        test_bars = ctx.preparation.data.test_bars
        test_feat = ctx.preparation.data.test_feat
        primary_ticks = ctx.preparation.data.primary_ticks
        model_path = self.model_path
        if model_path is None:
            raise RuntimeError("learner did not produce a final checkpoint path")
        log.info("Model saved: %s", model_path)

        stages = evaluation_stages(cfg)
        if stages:
            self.evaluate_stages(stages)
            return

        if not stage_switch_enabled(cfg, "testing"):
            log.info("Skipping the single test replay: evaluation.run_stages.testing is false")
            return
        # Reseed stochastic evaluation so the report-only replay trajectory can be reproduced.
        deterministic_eval = self.final_eval_deterministic
        _setup_rngs(seed)
        phase_started = time.perf_counter()
        log.info("Evaluating trained model on test set...")
        if test_eval_spec is not None:
            from simulation.environment.worker import make_bundle_env

            test_eval_env = make_bundle_env(test_eval_spec)
            empty_bars = pd.DataFrame()
            empty_features = pd.DataFrame()
            test_ticks = None
        else:
            test_eval_env = None
            empty_bars = test_bars
            empty_features = test_feat
            test_ticks = ticks_covering(
                primary_ticks,
                test_bars,
                source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            )
        test_result = _evaluate_final_split(
            provider,
            bars=empty_bars,
            features=empty_features,
            max_episode_steps=None,
            tickbook=test_ticks,
            env=test_eval_env,
            deterministic=deterministic_eval,
            **eval_common,
        )
        test_result["policy_action_mode"] = "deterministic" if deterministic_eval else "stochastic"
        test_result["action_rng_seed"] = int(seed) if not deterministic_eval else None
        test_result["initial_balance"] = cfg.account.initial_balance
        test_m = calculate_metrics(
            test_result["equity"],
            trades=test_result["trades"],
            n_sessions=test_result.get("n_sessions", 1),
            n_breach_sessions=test_result.get("n_breach_sessions", 0),
            periods_per_year=evaluation_periods_per_year(cfg),
            **account_path_metric_inputs(test_result),
        )
        test_dir_sum = _direction_summary(test_result["trades"])
        log.info(
            "[test/report-only] NetPnL=%.2f %s  Return=%.2f%%  "
            "MaxDD=%.2f%%  Sharpe=%s  ProfitFactor=%s  WinRate=%.1f%%  Trades=%d  "
            "survived=%s  days=%d/%d  fail_time=%s  max_trailing_dd=%.2f%%  direction=%s  entry_diag=%s",
            test_m.total_pnl,
            str(cfg.account.currency),
            test_m.total_return_pct,
            test_m.max_drawdown * 100,
            ratio_metric_display(test_m, "sharpe"),
            ratio_metric_display(test_m, "profit_factor"),
            test_m.win_rate * 100,
            test_m.n_trades,
            test_result.get("survived_full_year"),
            test_result.get("days_traded", 0),
            test_result.get("n_sessions", 0),
            test_result.get("fail_time"),
            test_m.max_drawdown * 100,
            test_dir_sum,
            test_result.get("entry_diag", {}),
        )
        phase_timings_seconds["test_evaluation"] = time.perf_counter() - phase_started
        log.info(
            "PHASE_TIMING test_evaluation_seconds=%.3f",
            phase_timings_seconds["test_evaluation"],
        )

        self.model_path = model_path
        self.test_result = test_result
        self.test_m = test_m

    def _evaluate_stage_episodes(
        self, cfg: Any, provider: Any, spec: Any, stage_name: str
    ) -> dict[str, Any] | None:
        """Score one stage under the training episode protocol when ``evaluation.episode_eval`` is on.

        Args:
            cfg: Resolved run configuration.
            provider: Decision provider of the fitted checkpoint.
            spec: Evaluation spec of the stage window.
            stage_name: Stage name used in the episode file name.

        Returns:
            The episode summary, or ``None`` when the evaluation is off.
        """
        evaluation_cfg = getattr(cfg, "evaluation", None)
        episode_cfg = (
            evaluation_cfg.get("episode_eval") if evaluation_cfg is not None else None
        ) or {}
        if not bool(episode_cfg.get("enabled", False)):
            return None
        from evaluation.rollout.sampled_episodes import (
            evaluate_sampled_episodes,
            summarize_episodes,
        )

        episodes = evaluate_sampled_episodes(
            provider,
            spec,
            n_episodes=int(episode_cfg.get("n_episodes", 30)),
            base_seed=int(episode_cfg.get("base_seed", 20260101)),
            deterministic=self.final_eval_deterministic,
            periods_per_year=evaluation_periods_per_year(cfg),
            eval_kwargs=self.eval_common,
        )
        target = self.seed_dir / "evaluations"
        target.mkdir(parents=True, exist_ok=True)
        episodes.to_csv(target / f"episodes_{stage_name}.csv", index=False)
        summary = summarize_episodes(episodes)
        log.info(
            "[stage/%s episodes] n=%d mean=%.2f%% median=%.2f%% positive=%.0f%% breached=%.0f%%",
            stage_name,
            summary["n_episodes"],
            summary.get("mean_return_pct", float("nan")),
            summary.get("median_return_pct", float("nan")),
            100.0 * summary.get("share_positive", float("nan")),
            100.0 * summary.get("share_breached", float("nan")),
        )
        return summary

    def evaluate_stages(self, stages: tuple[Any, ...]) -> None:
        """Evaluate the fitted checkpoint on each configured stage window, in order.

        Every stage replays the same checkpoint on its own slice of the loaded test data, through
        its own evaluation bundle. The stage whose role is the final report sets ``test_result``
        for the existing report writers; all stages are written to ``evaluations/stages.json``.

        Args:
            stages: Ordered ``evaluation.stages`` windows validated by ``evaluation_stages``.

        Raises:
            RuntimeError: When no decision provider or final checkpoint path exists.
        """
        from simulation.environment.worker import make_bundle_env
        from training.runner.stage_evaluation import build_stage_eval_spec, stage_payload

        ctx = self.context
        cfg = ctx.preparation.configuration.cfg
        args = ctx.preparation.configuration.args
        seed = self.seed
        provider = self.provider
        if provider is None:
            raise RuntimeError("decision provider was not created for evaluation")
        if self.model_path is None:
            raise RuntimeError("learner did not produce a final checkpoint path")
        data = ctx.preparation.data
        deterministic_eval = self.final_eval_deterministic
        policy_mode = "deterministic" if deterministic_eval else "stochastic"
        feat_cache_stem = data.feat_cache.stem
        stage_payloads: list[dict[str, Any]] = []
        final_result = None
        final_metrics = None
        for stage in stages:
            _setup_rngs(seed)
            # Bundle mode: the stage bundle was built with the test frames (run_assets_stage),
            # which are released before this loop. Frames mode: build it from the slices here.
            spec = ctx.preparation.run_assets.stage_eval_specs.get(stage.name)
            if spec is None:
                spec = build_stage_eval_spec(
                    cfg,
                    algo=str(args.algo),
                    reward=str(args.reward),
                    arch=str(args.arch),
                    cache_dir=data.cache_dir,
                    feat_cache_stem=feat_cache_stem,
                    bars=slice_window(data.test_bars, stage.start, stage.end),
                    features=slice_window(data.test_feat, stage.start, stage.end),
                    primary_ticks=data.primary_ticks,
                )
            result = _evaluate_final_split(
                provider,
                bars=pd.DataFrame(),
                features=pd.DataFrame(),
                max_episode_steps=None,
                tickbook=None,
                env=make_bundle_env(spec),
                deterministic=deterministic_eval,
                **self.eval_common,
            )
            result["policy_action_mode"] = policy_mode
            result["action_rng_seed"] = int(seed) if not deterministic_eval else None
            result["initial_balance"] = cfg.account.initial_balance
            metrics = calculate_metrics(
                result["equity"],
                trades=result["trades"],
                n_sessions=result.get("n_sessions", 1),
                n_breach_sessions=result.get("n_breach_sessions", 0),
                periods_per_year=evaluation_periods_per_year(cfg),
                **account_path_metric_inputs(result),
            )
            episode_summary = self._evaluate_stage_episodes(cfg, provider, spec, stage.name)
            stage_payloads.append(
                stage_payload(
                    stage,
                    total_return_pct=metrics.total_return_pct,
                    n_trades=metrics.n_trades,
                    sharpe=metrics.sharpe,
                    max_drawdown=metrics.max_drawdown,
                    profit_factor=metrics.profit_factor,
                    policy_action_mode=policy_mode,
                    episodes=episode_summary,
                )
            )
            log.info(
                "[stage/%s %s..%s] Return=%.2f%%  MaxDD=%.2f%%  Trades=%d",
                stage.name,
                stage.start,
                stage.end,
                metrics.total_return_pct,
                metrics.max_drawdown * 100,
                metrics.n_trades,
            )
            if stage.role == "development_validation":
                from simulation.environment.bundles import bars_for_export

                # The stage bundle is the only bar source here: bundle mode releases the test frames.
                stage_bars = bars_for_export(spec.bundle_dir)
                stage_secondary = (
                    slice_window(data.test_sec, stage.start, stage.end)
                    if data.test_sec is not None
                    else None
                )
                self.validation_stage = (result, metrics, stage_bars, stage_secondary)
            if stage.role == "final_report_only":
                final_result = result
                final_metrics = metrics
        write_json_atomic(
            self.seed_dir / "evaluations" / "stages.json",
            {"schema_version": 1, "seed": int(seed), "stages": stage_payloads},
        )
        # The final-report stage is the scored test: its result and metrics feed the test artifacts.
        self.test_result = final_result
        self.test_m = final_metrics

    def evaluate_train_split(self) -> EvaluatedSeedRun:
        """Evaluate training viability and apply the configured in-sample gates.

        Returns:
            The evaluated seed run with train and test results and metrics.

        Raises:
            RuntimeError: When no decision provider exists for evaluation.
        """
        ctx = self.context
        cfg = ctx.preparation.configuration.cfg
        seed = self.seed
        deterministic_eval = self.final_eval_deterministic
        model = self.model
        provider = self.provider
        if provider is None:
            raise RuntimeError("decision provider was not created for evaluation")
        seed_dir = self.seed_dir
        phase_timings_seconds = self.phase_timings_seconds
        eval_common = self.eval_common
        test_result = self.test_result
        test_m = self.test_m
        train_eval_spec = ctx.preparation.run_assets.train_eval_spec
        train_bars = ctx.preparation.data.train_bars
        train_feat = ctx.preparation.data.train_feat
        primary_ticks = ctx.preparation.data.primary_ticks
        # In-sample evaluation keeps the training/ and testing/ artifact layout used by the baseline runners.
        phase_started = time.perf_counter()
        log.info("Evaluating trained model on training set (in-sample)...")
        if train_eval_spec is not None:
            from simulation.environment.worker import make_bundle_env

            train_eval_env = make_bundle_env(train_eval_spec)
            empty_bars = pd.DataFrame()
            empty_features = pd.DataFrame()
            train_ticks = None
        else:
            train_eval_env = None
            empty_bars = train_bars
            empty_features = train_feat
            train_ticks = ticks_covering(
                primary_ticks,
                train_bars,
                source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
            )
        _setup_rngs(seed)
        train_result = _evaluate_final_split(
            provider,
            bars=empty_bars,
            features=empty_features,
            max_episode_steps=None,
            tickbook=train_ticks,
            env=train_eval_env,
            deterministic=deterministic_eval,
            **eval_common,
        )
        train_result["policy_action_mode"] = "deterministic" if deterministic_eval else "stochastic"
        train_result["action_rng_seed"] = int(seed) if not deterministic_eval else None
        train_result["initial_balance"] = cfg.account.initial_balance
        train_m = calculate_metrics(
            train_result["equity"],
            trades=train_result["trades"],
            n_sessions=train_result.get("n_sessions", 1),
            n_breach_sessions=train_result.get("n_breach_sessions", 0),
            periods_per_year=evaluation_periods_per_year(cfg),
            **account_path_metric_inputs(train_result),
        )
        train_dir_sum = _direction_summary(train_result["trades"])
        train_gate = assess_train_equity(
            train_result["equity"],
            initial=float(cfg.account.initial_balance),
            breached=train_result.get("survived_full_year") is not True,
            peak_trailing_dd_limit=float(cfg.env.get("peak_trailing_dd_limit", 0.0)),
        )
        train_activity_gate = assess_train_activity(int(train_m.n_trades))
        write_text_atomic(seed_dir / "train_equity_gate.json", json.dumps(train_gate, indent=2))
        breach_reason_counts: dict[str, int] = {}
        for event in train_result.get("breach_events") or ():
            if isinstance(event, dict):
                reason_key = str(event.get("reason") or "unspecified").strip() or "unspecified"
                breach_reason_counts[reason_key] = breach_reason_counts.get(reason_key, 0) + 1
        write_text_atomic(
            seed_dir / "train_path_outcome.json",
            json.dumps(
                {
                    "survived_full_split": train_result.get("survived_full_year") is True,
                    "completed_data_split": train_result.get("completed_data_split") is True,
                    "n_breach_sessions": strict_nonnegative_int(
                        train_result.get("n_breach_sessions")
                    ),
                    "breach_reason_counts": dict(sorted(breach_reason_counts.items())),
                    "episode_end_reason": str(train_result.get("episode_end_reason", "")),
                    "fail_time": train_result.get("fail_time"),
                    "n_sessions": int(train_result.get("n_sessions", 0)),
                    "days_traded": int(train_result.get("days_traded", 0)),
                },
                indent=2,
                default=str,
            ),
        )
        write_text_atomic(
            seed_dir / "train_activity_gate.json",
            json.dumps(train_activity_gate, indent=2),
        )
        record_plot_sources(
            self.seed_model_dir,
            {
                "training_log": "training_log.csv",
                "learning_diagnostics": "learning_diagnostics.csv",
                "dashboard_log": "dashboard_log.csv",
                "episode_equity": "episode_equity.csv",
            },
            reasons={
                "training_log": "no SB3 progress log was written for this run",
                "learning_diagnostics": (
                    "PPO diagnostics callback not attached: needs algo=ppo and either "
                    "training.max_dead_rollout_fraction or quality/trade-setup diagnostics"
                ),
                "dashboard_log": "dashboard callback did not write a log for this run",
                "episode_equity": "episode equity callback not attached for this run",
            },
        )
        _log_train_survival_status(
            survival_objective=(
                str(cfg.env.get("reward_mode", "dsr")).strip().lower() == "survival"
            ),
            train_result=train_result,
            train_gate=train_gate,
            train_activity_gate=train_activity_gate,
            n_trades=int(train_m.n_trades),
        )
        log.info(
            "[train/in-sample] NetPnL=%.2f %s  Return=%.2f%%  "
            "MaxDD=%.2f%%  Sharpe=%s  ProfitFactor=%s  WinRate=%.1f%%  Trades=%d  "
            "survived=%s  days=%d/%d  fail_time=%s  max_trailing_dd=%.2f%%  direction=%s  entry_diag=%s",
            train_m.total_pnl,
            str(cfg.account.currency),
            train_m.total_return_pct,
            train_m.max_drawdown * 100,
            ratio_metric_display(train_m, "sharpe"),
            ratio_metric_display(train_m, "profit_factor"),
            train_m.win_rate * 100,
            train_m.n_trades,
            train_result.get("survived_full_year"),
            train_result.get("days_traded", 0),
            train_result.get("n_sessions", 0),
            train_result.get("fail_time"),
            train_m.max_drawdown * 100,
            train_dir_sum,
            train_result.get("entry_diag", {}),
        )
        phase_timings_seconds["train_evaluation"] = time.perf_counter() - phase_started
        log.info(
            "PHASE_TIMING train_evaluation_seconds=%.3f",
            phase_timings_seconds["train_evaluation"],
        )
        write_evaluation_artifacts(
            run_dir=seed_dir,
            seed=int(seed),
            completed_timesteps=int(model.num_timesteps),
            train_result=train_result,
            test_result=test_result,
            train_metrics=train_m,
            test_metrics=test_m,
            train_gate=train_gate,
            train_activity_gate=train_activity_gate,
            account_currency=str(cfg.account.currency),
            training_phase=self._training_phase(),
            evaluation_period_role=evaluation_period_role(cfg),
            survival_objective=(
                str(cfg.env.get("reward_mode", "dsr")).strip().lower() == "survival"
            ),
        )
        log.info(
            "Final evaluation report written: %s",
            seed_dir / "evaluations" / "summary.md",
        )

        self.train_result = train_result
        self.train_m = train_m
        self.train_gate = train_gate
        self.train_activity_gate = train_activity_gate
        return EvaluatedSeedRun(
            train_result=train_result,
            test_result=test_result,
            train_metrics=train_m,
            test_metrics=test_m,
            train_gate=train_gate,
            train_activity_gate=train_activity_gate,
        )

    def write_artifacts(self) -> PersistedSeedRun:
        """Write the split reports, curves, schemas, and the seed run manifest.

        Returns:
            The persisted seed run with the manifest path and the sequence feature schema.

        Raises:
            RuntimeError: When the learner produced no fit result or final checkpoint path, or the training provenance has
                no readable Git source identity.
            ValueError: When the fit step count differs from the saved model, the saved checkpoint differs from the fit result,
                or the feature build has no train-fitted normalization state.
            FileNotFoundError: When the feature build's normalization state file is missing.
        """
        ctx = self.context
        args = ctx.preparation.configuration.args
        cfg = ctx.preparation.configuration.cfg
        period_role = evaluation_period_role(cfg)
        seed = self.seed
        model = self.model
        seed_dir = self.seed_dir
        train_env = self.train_env
        timesteps = self.timesteps
        stop_candidate_schema = self.stop_candidate_schema
        model_path = self.model_path
        if model_path is None:
            raise RuntimeError("learner did not produce a final checkpoint path")
        test_result = self.test_result
        test_m = self.test_m
        train_result = self.train_result
        train_m = self.train_m
        phase_timings_seconds = self.phase_timings_seconds
        bundle_path = ctx.preparation.run_assets.bundle_path
        test_bundle_path = ctx.preparation.run_assets.test_bundle_path
        train_bars = ctx.preparation.data.train_bars
        test_bars = ctx.preparation.data.test_bars
        train_sec = ctx.preparation.data.train_sec
        test_sec = ctx.preparation.data.test_sec
        feat_cache = ctx.preparation.data.feat_cache
        dataset_records = ctx.preparation.data.dataset_records
        train_start = ctx.preparation.data.train_start
        train_end = ctx.preparation.data.train_end
        test_start = ctx.preparation.data.test_start
        data_source = ctx.preparation.run_assets.data_source
        primary_ticks = ctx.preparation.data.primary_ticks
        primary_sym = ctx.preparation.data.primary_sym
        schedule_path = ctx.preparation.data.schedule_path
        is_multi_seed = ctx.preparation.run_assets.is_multi_seed
        fit_result = self.fit_result
        if fit_result is None:
            raise RuntimeError("seed workflow has no learner fit result")
        best_checkpoint_callback = self.best_checkpoint_callback
        phase_started = time.perf_counter()
        validation_stage = self.validation_stage
        if bundle_path is not None:
            from simulation.environment.bundles import bars_for_export

            train_export_bars = bars_for_export(bundle_path)
            test_export_bars = bars_for_export(test_bundle_path) if test_bundle_path else None
        else:
            train_export_bars = train_bars
            test_export_bars = test_bars
        save_run(
            run_dir=seed_dir,
            train_result=train_result,
            train_metrics=train_m,
            train_bars=train_export_bars,
            train_secondary=train_sec,
            test_result=test_result,
            test_metrics=test_m,
            test_bars=test_export_bars,
            test_secondary=test_sec,
            validation_result=validation_stage[0] if validation_stage else None,
            validation_metrics=validation_stage[1] if validation_stage else None,
            validation_bars=validation_stage[2] if validation_stage else None,
            validation_secondary=validation_stage[3] if validation_stage else None,
            cfg=cfg,
            save_plots=getattr(cfg.output, "save_plots", True),
            save_html=getattr(cfg.output, "save_html", False),
            save_csv=getattr(cfg.output, "save_csv", True),
            dpi=getattr(cfg.output, "dpi", 150),
            max_order_charts=int(getattr(cfg.output, "max_order_charts", 0)),
            report_profile=str(getattr(cfg.output, "report_profile", "full")),
        )
        self.validation_stage = None
        if bundle_path is not None:
            del train_export_bars, test_export_bars

        write_run_config_snapshot(seed_dir, cfg)
        cache_hash = ctx.preparation.data.feature_cache_hash
        normalization_state = ctx.preparation.data.feature_normalization_state
        normalization_state_source = ctx.preparation.data.feature_normalization_state_path
        if not normalization_state and normalization_state_source is not None:
            if not normalization_state_source.is_file():
                raise FileNotFoundError(
                    "training feature build has no train-fitted normalization state: "
                    f"{normalization_state_source}"
                )
            normalization_state = json.loads(normalization_state_source.read_text(encoding="utf-8"))
        if not normalization_state:
            raise ValueError("training feature build has no train-fitted normalization state")
        normalization_state_path = seed_dir / "feature_normalization_state.json"
        write_json_atomic(normalization_state_path, normalization_state, default=None)
        checkpoint_path = Path(f"{model_path}.zip")
        if not checkpoint_path.is_file():
            checkpoint_path = model_path
        if file_sha256(checkpoint_path) != fit_result.artifact.sha256:
            raise ValueError("saved checkpoint content differs from the learner fit result")
        if fit_result.training_steps != int(model.num_timesteps):
            raise ValueError("learner fit-step count differs from the final model checkpoint")
        sequence_feature_schema = sequence_feature_schema_manifest(train_env)
        training_protocol = training_protocol_manifest(
            model=model,
            cfg=cfg,
            args=args,
            seed=int(seed),
            requested_steps=int(timesteps),
            algo=args.algo,
        )
        checkpoint_score = float(best_checkpoint_callback.best_end_equity)
        training_protocol["checkpoint_selection"] = {
            **getattr(self, "checkpoint_selection", {}),
            "status": best_checkpoint_callback.best_checkpoint_status,
            "selected_timestep": best_checkpoint_callback.best_checkpoint_timestep,
            "selected_mean_end_equity": (
                checkpoint_score if math.isfinite(checkpoint_score) else None
            ),
            "selected_completed_trades": best_checkpoint_callback.best_n_trades,
            "development_end": (
                str(cfg.evaluation.development_end)
                if evaluation_period_role(cfg) == "development_validation"
                and not self.development_only
                else None
            ),
        }
        if getattr(args, "survival_campaign_phase", None) == "train_seed":
            training_protocol["plan2_campaign_identity"] = build_checkpoint_identity(
                campaign_id=str(args.survival_campaign_id),
                arm=str(args.confirmatory_arm),
                source_commit=str(args.expected_source_commit),
                config_sha256=str(args.expected_config_sha256),
                data_manifest_sha256=str(args.expected_data_manifest_sha256),
                phase="train_seed",
                seed=int(seed),
                fold=None,
                requested_transitions=int(timesteps),
            )
        training_phase = self._training_phase()
        training_protocol["training_phase"] = training_phase
        if training_phase == "portfolio_after_survival":
            gate_path = (
                Path(str(cfg.training.survival_gate_manifest)).expanduser().resolve(strict=True)
            )
            resume_path = Path(str(args.resume_checkpoint)).expanduser().resolve(strict=True)
            training_protocol["training_phase"] = "portfolio_after_survival"
            training_protocol["survival_gate"] = {
                "path": str(gate_path),
                "sha256": file_sha256(gate_path),
            }
            training_protocol["resume_checkpoint"] = {
                "path": str(resume_path),
                "sha256": file_sha256(resume_path),
                "algorithm": str(args.algo),
                "transfer_semantics": (
                    "SB3 model and optimizer state resumed; SAC replay buffer starts empty"
                    if str(args.algo) == "sac"
                    else "SB3 model and optimizer state resumed"
                ),
            }
        elif training_phase == "direct_economic_optimization":
            training_protocol["survival_gate"] = {
                "status": "not_required_by_registered_protocol",
                "require_survival_gate_for_portfolio": False,
            }

        manifest = build_training_run_manifest(
            repository=repository_root(__file__),
            config_path=seed_dir / "config.yaml",
            datasets={},
            dataset_records=dataset_records,
            split={
                "train_start": str(train_start or ""),
                "train_end": str(train_end),
                "test_start": str(test_start),
                "test_end": str(cfg.data.split.test_end),
                "evaluation_start": str(ctx.preparation.data.evaluation_start),
                "evaluation_end": str(
                    cfg.evaluation.development_end
                    if period_role == "development_validation" and not self.development_only
                    else cfg.data.split.test_end
                ),
            },
            seed=int(seed),
            completed_steps=int(model.num_timesteps),
            action_schema=action_schema_manifest(train_env),
            observation_schema=observation_schema_manifest(train_env),
            sequence_feature_schema=sequence_feature_schema,
            stop_candidate_schema=stop_candidate_schema,
            feature_cache_path=(
                feat_cache
                if ctx.preparation.data.feature_cache_mode in {"read_write", "read_only"}
                else None
            ),
            feature_cache_hash=cache_hash,
            feature_cache_mode=ctx.preparation.data.feature_cache_mode,
            feature_cache_materialized=ctx.preparation.data.feature_cache_materialized,
            checkpoint_path=checkpoint_path,
            checkpoint_kind="full_resume" if str(args.algo) == "ppo" else "inference_only",
            execution_protocol={
                "data_source": data_source,
                "trading_policy": resolve_trading_policy(cfg).to_dict(),
                "costs": OmegaConf.to_container(cfg.costs, resolve=True) if "costs" in cfg else {},
                "execution": OmegaConf.to_container(cfg.execution, resolve=True)
                if "execution" in cfg
                else {},
                "fill_delay_ms": fill_delay_ms(cfg),
                "block_overnight": bool(cfg.env.get("block_overnight", True)),
                "tick_data_configured": bool(primary_ticks is not None),
                "primary_symbol": str(primary_sym),
                "policy_market_context": {
                    "version": POLICY_MARKET_CONTEXT_VERSION,
                    "schedule_file": str(schedule_path.resolve()),
                    "schedule_sha256": file_sha256(schedule_path),
                    "features": [
                        "ny_scheduled_short",
                        "ny_scheduled_close_fraction",
                        "ny_minutes_to_scheduled_close",
                        "tick_bid_offset_atr",
                        "tick_ask_offset_atr",
                        "tick_spread_atr",
                        "tick_quote_age_fraction",
                        "tick_quote_activity",
                        "tick_quote_available",
                    ],
                    "quote_interval": "completed M1 bar [open, next open)",
                    "observation_visibility": "feature row is available after its bar closes",
                },
            },
            training_architecture=_training_architecture_provenance(
                model, cfg, args.arch, algo=args.algo
            ),
            training_protocol=training_protocol,
            feature_normalization_state_path=normalization_state_path,
            metrics_protocol={
                "evaluation_scope": (
                    "development_only"
                    if self.development_only
                    else "development_validation"
                    if period_role == "development_validation"
                    else "all_configured_splits"
                ),
                "evaluation_period_role": period_role,
                "source_context": {
                    "training_source_start": str(cfg.data.datasets.training.start_date),
                    "validation_source_start": str(cfg.data.datasets.validation.start_date),
                    "loaded_data_end_inclusive": evaluation_input_end(cfg),
                    "validation_decision_start": str(ctx.preparation.data.evaluation_start),
                    "development_validation_end": (
                        str(cfg.evaluation.development_end)
                        if period_role == "development_validation" and not self.development_only
                        else None
                    ),
                },
                "report_only_test_evaluation": (
                    "not_run"
                    if self.development_only
                    else "not_applicable"
                    if period_role == "development_validation"
                    else "completed"
                ),
                "development_validation_evaluation": (
                    "completed"
                    if period_role == "development_validation" and not self.development_only
                    else "not_run"
                ),
                "annualization": {
                    "periods_per_year": evaluation_periods_per_year(cfg),
                    "convention": str(cfg.evaluation.annualization_convention),
                },
                "initial_balance": float(cfg.account.initial_balance),
                "execution_seed": int(seed),
                "historical_test_role": (
                    period_role
                    if period_role == "development_validation"
                    else "previously_inspected_holdout"
                ),
                "frequency": "bar_close_equity",
                "exposure_measure": BAR_CLOSE_EXPOSURE_MEASURE,
            },
            artifact_paths={
                "checkpoint": str(checkpoint_path.relative_to(seed_dir)),
                "training_log": str((seed_dir / "training_log.csv").relative_to(seed_dir)),
                "trade_log": str((seed_dir / "trade_log.json").relative_to(seed_dir)),
                "feature_normalization_state": str(normalization_state_path.relative_to(seed_dir)),
            },
        )
        if not manifest["source"]["available"] or not manifest["source"]["head"]:
            raise RuntimeError("training provenance requires a readable Git source identity")
        manifest["feature_cache"]["file_sha256"] = (
            file_sha256(feat_cache) if feat_cache.is_file() else None
        )
        manifest["learning_result"] = {
            "backend": "stable_baselines3",
            "paradigm": "reinforcement_learning",
            "dataset_id": fit_result.dataset.dataset_id,
            "dataset_provenance_id": fit_result.dataset.provenance_id,
            "config_identity": fit_result.config_identity,
            "input_schema_version": fit_result.input_schema_version,
            "requested_steps": fit_result.requested_steps,
            "training_steps": fit_result.training_steps,
            "artifact": {
                "key": fit_result.artifact.key,
                "media_type": fit_result.artifact.media_type,
                "sha256": fit_result.artifact.sha256,
            },
        }
        rollout_geometry = self._ppo_rollout_geometry()
        if rollout_geometry is not None:
            manifest["learning_result"]["rollout_geometry"] = rollout_geometry
        manifest_path = seed_dir / "run_manifest.json"
        write_run_manifest(manifest_path, manifest)
        from evaluation.reporting.evaluation_manifest import write_evaluation_manifest

        write_evaluation_manifest(seed_dir)
        phase_timings_seconds["report_export"] = time.perf_counter() - phase_started
        log.info("PHASE_TIMING report_export_seconds=%.3f", phase_timings_seconds["report_export"])

        if is_multi_seed:
            save_seed_artifacts(seed_dir, seed, cfg, train_result, test_result, train_m, test_m)

        self.sequence_feature_schema = sequence_feature_schema
        self.manifest_path = manifest_path
        return PersistedSeedRun(
            manifest_path=manifest_path,
            sequence_feature_schema=sequence_feature_schema,
        )

    def build_result(self) -> dict[str, Any]:
        """Assemble the per-seed metrics and provenance for aggregation.

        Returns:
            The per-seed result mapping, with the seed, train and test metrics, and train and test results.
        """
        ctx = self.context
        args = ctx.preparation.configuration.args
        cfg = ctx.preparation.configuration.cfg
        seed = self.seed
        train_env = self.train_env
        model = self.model
        test_result = self.test_result
        test_m = self.test_m
        train_result = self.train_result
        train_m = self.train_m
        train_gate = self.train_gate
        train_activity_gate = self.train_activity_gate
        best_checkpoint_callback = self.best_checkpoint_callback
        abort_reason = self.abort_reason
        sequence_feature_schema = self.sequence_feature_schema
        phase_timings_seconds = self.phase_timings_seconds
        manifest_path = self.manifest_path
        run_dir = ctx.preparation.run_assets.run_dir
        entry_diag = test_result.get("entry_diag", {}) if test_result is not None else {}
        entry_state_diag = (
            test_result.get("entry_state_diagnostics", {}) if test_result is not None else {}
        )
        action_space_width = get_action_space_width(train_env)
        action_schema = action_schema_manifest(train_env)
        account_dim = observation_account_dim(train_env)
        observation_shapes = observation_space_shapes(train_env)
        observation_schema = observation_schema_manifest(train_env)
        env_flags = {
            key: bool(cfg.env.get(key, False))
            for key in (
                "strategy_actions",
                "trade_setup_actions",
                "agent_entry_execution",
                "allow_agent_sl_mode",
                "allow_agent_tp_mode",
                "allow_multi_tp",
                "allow_simplex",
                "entry_state_machine",
                "entry_state_observation",
                "arm_requires_retest",
                "regime_observation",
                "feature_validity_channels",
            )
        }
        oos_role = (
            "development_only"
            if self.development_only
            else (
                "selection_acknowledged"
                if getattr(args, "allow_locked_oos_for_selection", False)
                else "final_report_only"
            )
        )
        return {
            "seed": seed,
            "train_m": train_m,
            "test_m": test_m,
            "train_result": train_result,
            "test_result": test_result,
            "train_gate": train_gate,
            "train_activity_gate": train_activity_gate,
            "dead_rollouts": self.dead_rollouts,
            "best_checkpoint_status": best_checkpoint_callback.best_checkpoint_status,
            "best_checkpoint_n_trades": best_checkpoint_callback.best_n_trades,
            "deterministic_viability_evaluations": (
                best_checkpoint_callback.viability_eval_history
            ),
            "abort_reason": abort_reason,
            "model_num_timesteps": int(model.num_timesteps),
            "entry_diag": entry_diag,
            "entry_state_diagnostics": entry_state_diag,
            "action_space_width": action_space_width,
            "action_schema": action_schema,
            "observation_account_dim": account_dim,
            "observation_space_shapes": observation_shapes,
            "observation_schema": observation_schema,
            "sequence_feature_schema": sequence_feature_schema,
            "env_flags": env_flags,
            "oos_role": oos_role,
            "phase_timings_seconds": phase_timings_seconds,
            "run_manifest": str(manifest_path.relative_to(run_dir)),
        }

    def run(self) -> dict[str, Any]:
        """Run preparation, fitting, evaluation, export, and result assembly for this seed.

        Returns:
            The per-seed result mapping built by ``build_result``.
        """
        self.prepared: PreparedSeedRun = self.prepare_training()
        self.trained: TrainedSeedRun = self.train_model()
        self._write_training_progress_artifacts()
        if self.development_only:
            log.info("Skipping report-only test evaluation: development_only=true")
        else:
            self.evaluate_test_split()
        self.evaluated: EvaluatedSeedRun = self.evaluate_train_split()
        self.persisted: PersistedSeedRun = self.write_artifacts()
        return self.build_result()


def run_seed_training(
    context: SeedRunContext, *, selected_seeds: list[int] | None = None
) -> tuple[list[dict[str, Any]], int]:
    """Run every configured seed, or the selected subset, and collect their aggregation payloads.

    Args:
        context: Preparation state shared by the configured seeds.
        selected_seeds: Subset of the configured seeds to run as one bounded campaign unit; ``None`` runs all of them.

    Returns:
        ``(results, timesteps)``: one aggregation payload per executed seed, and the requested timestep count.

    Raises:
        ValueError: When ``selected_seeds`` is empty or not a subset of the configured seeds.
    """
    results: list[dict[str, Any]] = []
    timesteps = 0
    seeds = context.preparation.run_assets.seeds
    if selected_seeds is not None:
        requested = set(map(int, selected_seeds))
        if not requested or requested - set(seeds):
            raise ValueError(
                "selected seed work must be a non-empty subset of the configured seeds"
            )
        seeds = [seed for seed in seeds if seed in requested]
    for seed in seeds:
        runner = SeedRunner(context, seed)
        results.append(runner.run())
        timesteps = runner.timesteps
    return results, timesteps
