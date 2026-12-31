"""Resolve the same registered fit identity at training and admission boundaries."""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from artifacts.checkpoint_resume import build_studio_checkpoint_identity
from artifacts.identity import file_sha256
from configuration.hashing import config_sha256, resolved_config_mapping
from evaluation.period_role import evaluation_input_end, evaluation_period_start


def studio_walk_forward_contract(args: Any, cfg: Any) -> dict[str, int] | None:
    """Resolve the complete walk-forward protocol for a registered training request.

    Args:
        args: Parsed training arguments containing the walk-forward settings.
        cfg: Resolved configuration supplying the default fold budget.

    Returns:
        Split and transition limits, or ``None`` for a non-walk-forward fit.
    """
    if not args.walk_forward:
        return None
    values = {
        "n_splits": args.wf_splits,
        "purge_bars": args.purge_bars,
        "embargo_bars": args.embargo_bars,
        "label_horizon_bars": args.label_horizon_bars,
        "fold_steps": args.wf_steps if args.wf_steps is not None else int(cfg.ppo.total_timesteps),
    }
    if (
        any(type(value) is not int or value < 0 for value in values.values())
        or not 1 <= values["n_splits"] <= 20
        or values["fold_steps"] < 1
    ):
        raise ValueError("invalid registered walk-forward contract")
    return values


def validate_studio_fold_resume_args(args: Any) -> None:
    """Require a single registered seed and a configured fold for fold resume.

    Args:
        args: Parsed training arguments, including any requested resume fold.
    """
    fold = getattr(args, "studio_resume_fold", None)
    if fold is None:
        return
    if (
        not args.registered_study_id
        or not args.walk_forward
        or not args.resume_checkpoint
        or args.seeds
        or type(fold) is not int
        or not 0 <= fold < args.wf_splits
    ):
        raise ValueError(
            "fold resume requires one registered seed and a configured walk-forward fold"
        )


def registered_checkpoint_identity(
    *, root: Path, run: Path, cfg: Any, args: Any, seed: int, source_commit: str
) -> dict[str, Any]:
    """Derive identity from current configuration and the owning run snapshot.

    Args:
        root: Repository root containing the registered run.
        run: Directory owning the checkpoint and resolved config snapshot.
        cfg: Resolved training configuration.
        args: Parsed training arguments identifying the study and data manifest.
        seed: Seed for this fit.
        source_commit: Independently required source revision.

    Returns:
        Checkpoint identity bound to source, config, data and development window.
    """
    root, run = root.resolve(), run.resolve()
    snapshot = run / "config.yaml"
    if snapshot.is_symlink() or not snapshot.is_file():
        raise ValueError("checkpoint run snapshot must be a regular file")
    resolved = resolved_config_mapping(OmegaConf.to_container(cfg, resolve=True))
    snapshot_cfg = resolved_config_mapping(
        OmegaConf.to_container(OmegaConf.load(snapshot), resolve=True)
    )
    if not isinstance(resolved, dict) or not isinstance(snapshot_cfg, dict):
        raise ValueError("registered configuration must be a mapping")
    if not all(isinstance(key, str) for key in (*resolved, *snapshot_cfg)):
        raise ValueError("registered configuration keys must be strings")
    if not isinstance(resolved, dict) or not isinstance(snapshot_cfg, dict):
        raise ValueError("checkpoint configuration must be a mapping")
    if config_sha256(resolved) != config_sha256(snapshot_cfg):
        raise ValueError("checkpoint run snapshot differs from the resolved configuration")
    start, end = evaluation_period_start(cfg), evaluation_input_end(cfg)
    if not start or not end:
        raise ValueError("registered checkpoint requires a development window")
    return build_studio_checkpoint_identity(
        campaign_id=str(args.registered_study_id),
        arm=str(args.variant or "baseline"),
        source_commit=source_commit,
        config_sha256=file_sha256(Path(args.config)),
        data_manifest_sha256=str(args.verified_input_sha256),
        seed=seed,
        requested_transitions=int(cfg.ppo.total_timesteps),
        run_relative_path=run.relative_to(root).as_posix(),
        resolved_config_sha256=config_sha256(resolved),
        snapshot_sha256=file_sha256(snapshot),
        algorithm=str(args.algo or "ppo"),
        architecture=str(args.arch or cfg.agent.get("arch", "tcn")),
        variant=str(args.variant) if args.variant else None,
        development_start=start,
        development_end=end,
    )


def registered_fit_lease(run: Path) -> AbstractContextManager[None]:
    """Hold the run's advisory lock while its registered learner is active.

    Args:
        run: Directory owning the registered fit.

    Returns:
        Nonblocking exclusive lock context manager for the run.
    """
    from artifacts.atomic import exclusive_file_lock

    return exclusive_file_lock(run / ".fit.lock", non_blocking=True)


def registered_fold_checkpoint_identity(
    *,
    root: Path,
    run: Path,
    cfg: Any,
    args: Any,
    seed: int,
    source_commit: str,
    fold: int,
    split_sha256: str,
) -> dict[str, Any]:
    """Bind a fold checkpoint to its seed manifest, split and registered protocol.

    Args:
        root: Repository root containing the registered run.
        run: Directory owning the seed manifest and fold.
        cfg: Resolved training configuration.
        args: Parsed training arguments defining the fold protocol.
        seed: Seed for this fit.
        source_commit: Independently required source revision.
        fold: Zero-based walk-forward fold index.
        split_sha256: Digest of the verified fold split.

    Returns:
        Checkpoint identity including fold and split bindings.
    """
    import json

    from training.artifacts.walk_forward import build_walk_forward_identity, fold_identity_sha256

    contract = studio_walk_forward_contract(args, cfg)
    if (
        contract is None
        or type(fold) is not int
        or not 0 <= fold < contract["n_splits"]
        or len(split_sha256) != 64
        or any(c not in "0123456789abcdef" for c in split_sha256)
    ):
        raise ValueError("invalid registered fold identity")
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    source = manifest.get("source") or {}
    if source.get("head") != source_commit or source.get("dirty_files") != []:
        raise ValueError("registered fold seed source differs from the current revision")
    protocol = build_walk_forward_identity(
        run_manifest_path=run / "run_manifest.json",
        seed=seed,
        wf_splits=contract["n_splits"],
        purge_bars=contract["purge_bars"],
        embargo_bars=contract["embargo_bars"],
        label_horizon_bars=contract["label_horizon_bars"],
        wf_steps=contract["fold_steps"],
    )
    identity = registered_checkpoint_identity(
        root=root, run=run, cfg=cfg, args=args, seed=seed, source_commit=source_commit
    )
    identity.update(
        phase="walk_forward_fold", fold=fold, requested_transitions=contract["fold_steps"]
    )
    identity["studio_scope"].update(
        split_sha256=split_sha256,
        fold_identity_sha256=fold_identity_sha256(protocol, fold, split_sha256),
    )
    return identity


def _require_inactive_fit(lock_path: Path) -> None:
    """Require an existing lease that can be acquired without waiting.

    Args:
        lock_path: Registered fit's existing lock file.
    """
    from artifacts.atomic import lock_file_handle, unlock_file_handle

    if not lock_path.is_file() or lock_path.is_symlink():
        raise ValueError("resume requires a registered fit lease")
    try:
        with lock_path.open("r+b") as handle:
            lock_file_handle(handle, non_blocking=True)
            unlock_file_handle(handle)
    except BlockingIOError as exc:
        raise ValueError("the source fit is still active") from exc


def interrupted_studio_fold(root: Path, checkpoint: Path, run: Path, fold: int) -> Path:
    """Validate the location and unfinished state of a registered fold checkpoint.

    Args:
        root: Repository root containing the run outputs.
        checkpoint: Numbered checkpoint file to resume.
        run: Registered seed-run directory.
        fold: Zero-based walk-forward fold index.

    Returns:
        Directory owning the interrupted fold checkpoint.
    """
    import re

    root, checkpoint, run = root.resolve(), checkpoint.resolve(), run.resolve()
    folder = run / "walk_forward_checkpoints" / f"fold_{fold}"
    if (
        not run.is_relative_to(root / "outputs")
        or checkpoint.parent != folder
        or not re.fullmatch(r"ppo_ckpt_(\d+)_steps\.zip", checkpoint.name)
        or not (run / "run_manifest.json").is_file()
        or (folder / "fit_end_latch.json").exists()
        or (run / "walk_forward_folds" / f"fold_{fold}.json").exists()
    ):
        raise ValueError("resume requires an interrupted registered fold")
    _require_inactive_fit(folder / ".fit.lock")
    return folder


def interrupted_studio_run(root: Path, checkpoint: Path) -> Path:
    """Identify an unfinished run from a numbered checkpoint without accepting completed fits.

    Args:
        root: Repository root containing the run outputs.
        checkpoint: Numbered checkpoint file to resume.

    Returns:
        Owning run directory after checking that its fit is inactive.
    """
    import re

    root, checkpoint = root.resolve(), checkpoint.resolve()
    run = checkpoint.parent.parent
    if (
        not run.is_relative_to(root / "outputs")
        or checkpoint.parent != run / "model"
        or not re.fullmatch(r"ppo_ckpt_(\d+)_steps\.zip", checkpoint.name)
        or (run / "run_manifest.json").exists()
        or (run / "early_abort.json").exists()
        or (run / "fit_end_latch.json").exists()
        or (run / "model/ppo_final.zip").exists()
    ):
        raise ValueError("resume requires an interrupted numbered checkpoint")
    from artifacts.atomic import lock_file_handle, unlock_file_handle

    lock_path = run / ".fit.lock"
    if not lock_path.is_file() or lock_path.is_symlink():
        raise ValueError("resume requires a registered fit lease")
    try:
        with lock_path.open("r+b") as handle:
            lock_file_handle(handle, non_blocking=True)
            try:
                if any(
                    (run / name).exists()
                    for name in (
                        "run_manifest.json",
                        "early_abort.json",
                        "fit_end_latch.json",
                        "model/ppo_final.zip",
                    )
                ):
                    raise ValueError("the source fit has ended")
            finally:
                unlock_file_handle(handle)
    except BlockingIOError as exc:
        raise ValueError("the source fit is still active") from exc
    return run


def studio_checkpoint_boundary(
    cfg: Any, step: int, *, algo: str = "ppo", budget: int | None = None
) -> bool:
    """Check that a checkpoint falls on a scheduled, completed collection cycle.

    Args:
        cfg: Resolved training configuration with checkpoint frequency.
        step: Completed environment transitions at the checkpoint.
        algo: Registered learner algorithm.
        budget: Fold transition limit, or ``None`` for the configured fit limit.

    Returns:
        Whether the checkpoint is a scheduled boundary before the budget ends.
    """
    rollout = studio_collection_steps(cfg, algo)
    frequency = int(cfg.ppo.get("checkpoint_freq", 0))
    budget = int(cfg.ppo.total_timesteps) if budget is None else budget
    return (
        frequency > 0
        and 0 < step < budget
        and step % rollout == 0
        and step // frequency > (step - rollout) // frequency
    )


def studio_collection_steps(cfg: Any, algo: str) -> int:
    """Resolve the collection geometry used by the registered learner.

    Args:
        cfg: Resolved training configuration.
        algo: Registered learner algorithm, ``ppo`` or ``sac``.

    Returns:
        Environment transitions collected per learner cycle.
    """
    n_envs = max(1, int(cfg.env.n_envs))
    if algo == "ppo":
        return max(1, int(cfg.ppo.n_steps) // n_envs) * n_envs
    if algo == "sac":
        frequency = getattr(cfg.sac, "train_freq", None)
        if type(frequency) is not int or frequency < 1:
            raise ValueError("registered SAC requires a positive step-based train frequency")
        return frequency * n_envs
    raise ValueError("unsupported registered learner")


def validate_studio_fit_config(cfg: Any, *, algo: str = "ppo", budget: int | None = None) -> None:
    """Require a checkpoint-capable frozen environment for registered fits.

    Args:
        cfg: Resolved training configuration with development-only evaluation.
        algo: Registered learner algorithm.
        budget: Optional fold transition limit instead of the full fit limit.
    """
    from evaluation.period_role import validate_development_reanalysis

    validate_development_reanalysis(cfg)
    if int(cfg.env.n_envs) > 1 and str(cfg.env.get("vector_backend", "subproc")) != "serial":
        raise ValueError("registered resumable fits require a serial vector environment")
    frequency = int(cfg.ppo.get("checkpoint_freq", 0))
    rollout = studio_collection_steps(cfg, algo)
    first_boundary = ((frequency + rollout - 1) // rollout) * rollout
    budget = int(cfg.ppo.total_timesteps) if budget is None else budget
    if frequency <= 0 or first_boundary >= budget:
        raise ValueError("registered fits require a checkpoint before the training budget ends")
