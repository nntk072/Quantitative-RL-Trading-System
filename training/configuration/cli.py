"""Training CLI parsing and resolved configuration loading."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from datetime import date
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from configuration import apply_overrides, load_config
from training.cli_arguments import build_train_parser
from training.configuration.research_protocol import (
    EXPECTED_EXPOSED,
    EXPECTED_SEEDS,
    load_research_protocol,
)
from training.configuration.strategy_overlays import (
    merge_strategy_config,
    strategy_overlay_path,
)
from training.configuration.variant_resolution import resolve_variant

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def _validate_confirmatory_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate that the campaign and confirmatory arguments form a consistent launch.

    Args:
        parser: Parser used to report invalid combinations.
        args: Parsed arguments for the requested training launch.

    Raises:
        SystemExit: Through ``parser.error`` on the first invalid combination, such as a campaign directory without
            a phase, a seed or fold that does not match its phase, or campaign identity without a bounded phase.
    """
    if bool(args.verified_input_manifest) != bool(args.verified_input_sha256):
        parser.error("verified input manifest and SHA-256 must be supplied together")
    if args.verified_input_sha256 is not None and (
        len(args.verified_input_sha256) != 64
        or any(c not in "0123456789abcdef" for c in args.verified_input_sha256)
    ):
        parser.error("verified input SHA-256 must be lowercase hex")
    if args.registered_study_id and not args.verified_input_manifest:
        parser.error("registered study requires verified inputs")
    if args.registered_study_id and args.resume_checkpoint:
        if not args.resume_checkpoint_sha256 or not args.resume_receipt_sha256:
            parser.error("registered resume requires pinned checkpoint and receipt hashes")
    elif args.resume_checkpoint_sha256 or args.resume_receipt_sha256:
        parser.error("resume hashes require a registered resume")
    for digest in (args.resume_checkpoint_sha256, args.resume_receipt_sha256):
        if digest is not None and (
            len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
        ):
            parser.error("resume hashes must be lowercase SHA-256")
    if not args.confirmatory:
        if (
            args.confirmatory_arm is not None
            or args.expected_config_sha256 is not None
            or args.expected_resolved_config_sha256 is not None
            or args.expected_source_commit is not None
            or args.survival_campaign_id is not None
            or args.expected_data_manifest_sha256 is not None
        ):
            parser.error("confirmatory arm and config hash require --confirmatory")
        return

    if tuple(args.seeds or ()) != EXPECTED_SEEDS:
        parser.error("confirmatory work requires protocol seeds 42..47 in order")
    if (
        args.config is None
        or args.confirmatory_arm is None
        or args.expected_config_sha256 is None
        or args.expected_resolved_config_sha256 is None
        or args.expected_source_commit is None
        or args.variant is not None
        or args.quality_variant is not None
        or args.overrides
        or args.mvp
        or args.allow_locked_oos_for_selection
        or args.use_vae
        or args.algo != "ppo"
        or args.reward != "dsr"
        or args.strategy != "baseline"
        or not args.walk_forward
    ):
        parser.error("confirmatory launch requires a frozen registered arm without overrides")

    protocol = load_research_protocol(ROOT / "config/research/prospective_research_protocol.yaml")
    policy = protocol["policy"]
    arm_configs = {
        "q0_control": policy["control_config"],
        "q0_canonical": policy["canonical_survival_config"],
        "q0_price_geometry": policy["price_geometry_config"],
        "representation_a": policy["gate_ii_ablation_configs"]["A"],
        "representation_b": policy["gate_ii_ablation_configs"]["B"],
        "representation_c": policy["gate_ii_ablation_configs"]["C"],
    }
    expected_config = (ROOT / arm_configs[args.confirmatory_arm]).resolve()
    supplied_config = Path(args.config).expanduser()
    supplied_config = (
        supplied_config if supplied_config.is_absolute() else ROOT / supplied_config
    ).resolve()
    if supplied_config != expected_config:
        parser.error("confirmatory arm config does not match the registered protocol config")
    if hashlib.sha256(expected_config.read_bytes()).hexdigest() != args.expected_config_sha256:
        parser.error("confirmatory config SHA-256 differs from the frozen launch plan")
    current_source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty_source = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip()
    if current_source != args.expected_source_commit or dirty_source:
        parser.error("confirmatory work requires the frozen, clean source commit")

    walk_forward = protocol["replication"]["walk_forward"]
    config = load_config(config_path=expected_config)
    resolved_config = OmegaConf.to_container(config, resolve=True)
    resolved_json = json.dumps(resolved_config, sort_keys=True, separators=(",", ":"), default=str)
    if (
        hashlib.sha256(resolved_json.encode("utf-8")).hexdigest()
        != args.expected_resolved_config_sha256
    ):
        parser.error("confirmatory resolved config SHA-256 differs from the frozen launch plan")
    if (
        args.arch != str(config.agent.arch)
        or args.wf_splits != int(walk_forward["splits"])
        or args.purge_bars != int(walk_forward["purge_bars"])
        or args.embargo_bars != int(walk_forward["embargo_bars"])
        or args.label_horizon_bars != int(walk_forward["label_horizon_bars"])
        or (args.wf_steps is not None and args.wf_steps != int(config.ppo.total_timesteps))
    ):
        parser.error("confirmatory architecture or walk-forward budget differs from protocol")


def parse_train_args() -> argparse.Namespace:
    """Parse the training command-line arguments and validate the campaign and confirmatory combinations.

    Returns:
        The parsed arguments.
    """
    parser = build_train_parser()
    args = parser.parse_args()
    _validate_confirmatory_args(parser, args)
    from training.configuration.studio_checkpoint import validate_studio_fold_resume_args

    try:
        validate_studio_fold_resume_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    campaign_phase = args.survival_campaign_phase
    if (args.survival_campaign_dir is None) != (campaign_phase is None):
        parser.error("--survival-campaign-dir and --survival-campaign-phase must be used together")
    if campaign_phase is not None and tuple(args.seeds or ()) != EXPECTED_SEEDS:
        parser.error("bounded confirmatory work requires protocol seeds 42..47 in order")
    if campaign_phase in {"train_seed", "walk_forward_fold"}:
        if args.survival_campaign_seed is None:
            parser.error(f"{campaign_phase} requires --survival-campaign-seed")
    elif args.survival_campaign_seed is not None:
        parser.error("--survival-campaign-seed is only valid for a seed or fold phase")
    if campaign_phase == "walk_forward_fold":
        if not args.walk_forward or args.wf_splits < 5:
            parser.error("walk_forward_fold requires at least five configured walk-forward splits")
        if args.survival_campaign_fold is None:
            parser.error("walk_forward_fold requires --survival-campaign-fold")
    elif args.survival_campaign_fold is not None:
        parser.error("--survival-campaign-fold is only valid for walk_forward_fold")
    if campaign_phase is not None:
        digest = str(args.expected_data_manifest_sha256 or "")
        if (
            not args.confirmatory
            or not args.survival_campaign_id
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            parser.error(
                "bounded confirmatory work requires a campaign ID and data manifest SHA-256"
            )
    elif args.survival_campaign_id is not None or args.expected_data_manifest_sha256 is not None:
        parser.error("campaign identity arguments require a bounded survival campaign phase")
    if args.variant:
        resolved = resolve_variant(args.variant, vae_path=args.vae_path)
        args.resolved_variant = resolved
        args.algo = args.algo or resolved["algo"]
        args.arch = args.arch or resolved["arch"]
        args.use_vae = resolved["use_vae"] if args.use_vae is None else args.use_vae
        args.strategy = resolved["strategy"]
    else:
        args.algo = args.algo or "ppo"
        args.use_vae = bool(args.use_vae)
    return args


def load_merged_config(args: argparse.Namespace) -> DictConfig:
    """Load the base configuration, then apply the strategy overlay, the resolved variant, and the CLI overrides.

    CLI ``overrides`` apply after the variant resolution, so an explicit command-line override remains the final value.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The resolved run configuration.

    Raises:
        ValueError: When a locked report-only period is requested for selection, or a quality variant is combined with a
            historical variant or a non-baseline strategy.
    """
    resolved = getattr(args, "resolved_variant", None)
    if getattr(args, "variant", None) and resolved is None:
        resolved = resolve_variant(args.variant, vae_path=getattr(args, "vae_path", None))
        args.algo = getattr(args, "algo", None) or resolved["algo"]
        args.arch = getattr(args, "arch", None) or resolved["arch"]
        args.use_vae = (
            resolved["use_vae"] if getattr(args, "use_vae", None) is None else args.use_vae
        )
        args.strategy = resolved["strategy"]
    config_path = args.config
    if config_path is None and resolved is not None:
        config_path = resolved["base_config"]
    cfg = load_config(None, config_path=config_path)
    selected_strategy = str(resolved["strategy"] if resolved is not None else args.strategy)

    # Baseline has no overlay, so cfg is returned unchanged.
    variant_path = strategy_overlay_path(selected_strategy)
    cfg = merge_strategy_config(cfg, selected_strategy)
    if variant_path is not None:
        log.info("Merged strategy config: %s", variant_path)

    # Same explicit override set as the experiment run launchers, so reward and risk settings are not interpreted twice.
    if resolved is not None:
        cfg = apply_overrides(cfg, list(resolved["overrides"]))
        log.info(
            "Resolved variant: %s (strategy=%s)",
            args.variant,
            selected_strategy,
        )

    quality_variant = getattr(args, "quality_variant", None)
    if quality_variant:
        if getattr(args, "variant", None) or args.strategy != "baseline":
            raise ValueError(
                "--quality-variant cannot be combined with historical --variant or a "
                "non-baseline --strategy"
            )
        from training.configuration.quality import apply_quality_variant

        cfg = apply_quality_variant(cfg, str(quality_variant))
        log.info("Applied learning-quality variant: %s", quality_variant)

    cfg = apply_overrides(cfg, args.overrides)
    if getattr(args, "allow_locked_oos_for_selection", False):
        split = cfg.data.split
        train_start_value = split.get("train_start")
        train_end_value = split.get("train_end")
        test_start_value = split.get("test_start")
        test_data_end_value = cfg.data.datasets.testing.get("end_date")
        train_start = (
            date.fromisoformat(str(train_start_value)[:10])
            if train_start_value is not None
            else date.min
        )
        train_end = (
            date.fromisoformat(str(train_end_value)[:10])
            if train_end_value is not None
            else date.max
        )
        test_start = (
            date.fromisoformat(str(test_start_value)[:10])
            if test_start_value is not None
            else date.min
        )
        test_data_end = (
            date.fromisoformat(str(test_data_end_value)[:10])
            if test_data_end_value is not None
            else date.max
        )
        exposed_start, exposed_end = map(date.fromisoformat, EXPECTED_EXPOSED)
        train_overlaps = train_start <= exposed_end and train_end >= exposed_start
        test_overlaps = test_start <= exposed_end and test_data_end >= exposed_start
        if train_overlaps or test_overlaps:
            raise ValueError("the exposed report-only period cannot be used for selection")
    return cfg
