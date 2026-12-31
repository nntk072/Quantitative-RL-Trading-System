"""Focused training configuration preparation stage."""

from __future__ import annotations

import logging
from typing import Any

from compute.environment.device import get_device, scale_training_cfg
from compute.environment.precision import configure_accelerator_for_training
from training.configuration.cli import load_merged_config, parse_train_args
from training.configuration.survival_gate import validate_portfolio_gate
from training.configuration.vae_admission import require_vae_candidate_admissible
from training.runner.seed import _setup_rngs
from training.setup.callbacks import (
    _build_lagrangian_callback,
)
from training.setup.model_state import _validate_q5_resume_state

from .stages import TrainingConfigurationStage

log = logging.getLogger(__name__)


def _prepare_training_configuration(args: Any | None = None) -> TrainingConfigurationStage:
    """Resolve the training configuration, device, and runtime settings from the parsed arguments.

    Args:
        args: Parsed training arguments; the process arguments are parsed when omitted.

    Returns:
        The configuration stage with the resolved configuration, device, and runtime settings.

    Raises:
        SystemExit: When an argument conflicts with the selected quality variant or the VAE options are incomplete.
    """
    args = args or parse_train_args()

    try:
        require_vae_candidate_admissible(bool(args.use_vae))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.use_vae and not args.vae_path:
        raise SystemExit("--use-vae requires --vae-path pointing at a trained VAE .pth")

    cfg = load_merged_config(args)
    configure_accelerator_for_training(
        cfg.get("device"),
        cudnn_benchmark=bool(cfg.get("compute", {}).get("cudnn_benchmark", True)),
    )
    _setup_rngs(args.seed)
    try:
        _validate_q5_resume_state(cfg, resume_checkpoint=args.resume_checkpoint)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.arch is None:
        args.arch = str(cfg.agent.get("arch", "tcn"))
    elif getattr(args, "quality_variant", None) and args.arch != str(cfg.agent.get("arch", "tcn")):
        raise SystemExit(
            f"--arch={args.arch} conflicts with the selected quality variant encoder "
            f"{cfg.agent.get('arch', 'tcn')}"
        )

    device = get_device(cfg.get("device"))
    if getattr(args, "registered_study_id", None):
        from training.configuration.studio_checkpoint import (
            studio_walk_forward_contract,
            validate_studio_fit_config,
        )

        validate_studio_fit_config(cfg, algo=args.algo)
        split_contract = studio_walk_forward_contract(args, cfg)
        if split_contract is not None:
            validate_studio_fit_config(cfg, algo=args.algo, budget=split_contract["fold_steps"])
        # Registered fits use the frozen geometry in the resolved configuration.
        # Hardware-dependent scaling would change the identity after admission.
        exact_n_envs = True
        quality_variant = ""
    else:
        requested_n_envs = int(cfg.env.n_envs)
        quality_variant = str(cfg.get("quality_variant_id", ""))
        exact_n_envs = bool(cfg.get("quality_execution", {}).get("exact_n_envs", False))
        preserve_ppo_geometry = exact_n_envs
        if quality_variant:
            from training.configuration.quality import quality_variant_resource_contract

            resource_contract = quality_variant_resource_contract(quality_variant)
            exact_n_envs = exact_n_envs or bool(resource_contract.get("exact_n_envs", False))
            preserve_ppo_geometry = exact_n_envs
        cfg.quality_execution.requested_n_envs = requested_n_envs
        cfg.quality_execution.exact_n_envs = exact_n_envs
        scale_training_cfg(
            cfg,
            device,
            args.arch,
            preserve_ppo_geometry=preserve_ppo_geometry,
        )
        cfg.quality_execution.effective_n_envs = int(cfg.env.n_envs)
    validate_portfolio_gate(cfg=cfg, args=args)
    if quality_variant and exact_n_envs:
        from training.configuration.quality import validate_quality_resource_shape

        try:
            validate_quality_resource_shape(
                quality_variant,
                requested_n_envs=requested_n_envs,
                effective_n_envs=int(cfg.env.n_envs),
                aggregate_rollout_steps=int(cfg.env.n_envs * cfg.ppo.n_steps),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    log.info(
        "Using device: %s  n_envs=%s  ppo.batch_size=%s  ppo.n_steps=%s  n_epochs=%s",
        device,
        cfg.env.n_envs,
        cfg.ppo.batch_size,
        cfg.ppo.n_steps,
        cfg.ppo.n_epochs,
    )

    if args.mvp:
        log.info("MVP mode: using first 30 days of training data")
        cfg.training.use_m1_only = True
        cfg.training.max_days = 30
    lagrangian_cb = _build_lagrangian_callback(cfg, algo=args.algo, mvp=args.mvp)
    if lagrangian_cb is not None:
        log.info(
            "Q5 primal-dual PPO enabled: episode_cost_budget_fraction_of_max_loss=%.4f "
            "cost_discount_gamma=%.4f dual_lr=%.4f lambda_max=%.3f",
            lagrangian_cb.episode_cost_budget,
            lagrangian_cb.cost_discount_gamma,
            lagrangian_cb.dual_learning_rate,
            lagrangian_cb.lambda_max,
        )
    return TrainingConfigurationStage(
        args=args, cfg=cfg, device=device, lagrangian_cb=lagrangian_cb
    )
