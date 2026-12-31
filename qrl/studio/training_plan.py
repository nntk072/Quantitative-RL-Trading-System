"""Non-executing training drafts using the actual CLI and configuration parser."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from artifacts.identity import file_sha256
from artifacts.invariants import require
from configuration.hashing import config_sha256, resolved_config_mapping
from training.cli_arguments import build_train_parser
from training.configuration.cli import load_merged_config
from training.configuration.studio_checkpoint import studio_walk_forward_contract

from .governance import _load_study_catalog_cached


def preview_training_plan(root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve a bounded draft and seed matrix without authorizing or launching work.

    Args:
        root: Repository root containing the registered artifacts.
        payload: Validated request or serialized state to process.

    Returns:
        Resolved draft and bounded seed matrix.
    """
    root = root.resolve()
    study = str(payload["study_id"])
    matches = [s for s in _load_study_catalog_cached(root)["studies"] if s["id"] == study]
    require(len(matches) == 1, "unique study required")
    require(matches[0].get("type") == "empirical", "empirical study required")
    config = (root / str(payload.get("config", "config/base/default.yaml"))).resolve()
    require(
        config.is_relative_to(root / "config") and config.is_file(), "select a repository config"
    )
    algo = str(payload.get("algorithm", "ppo"))
    seeds = payload.get("seeds", [42])
    require(
        algo in {"ppo", "sac"}
        and isinstance(seeds, list)
        and 0 < len(seeds) <= 100
        and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
        and len(set(seeds)) == len(seeds),
        "invalid algorithm or seeds",
    )
    folds = payload.get("folds", [])
    require(
        isinstance(folds, list)
        and len(folds) <= 20
        and all(type(f) is int for f in folds)
        and folds == list(range(len(folds))),
        "walk-forward folds must be the complete ordered split set",
    )
    cli = ["--config", str(config), "--algo", algo, "--seeds", *map(str, seeds)]
    split_fields = {"purge_bars", "embargo_bars", "label_horizon_bars", "fold_steps"}
    require(
        bool(folds) or not split_fields.intersection(payload),
        "split settings require walk-forward folds",
    )
    if folds:
        cli.extend(["--walk-forward", "--wf-splits", str(len(folds))])
        for field, flag in (
            ("purge_bars", "--purge-bars"),
            ("embargo_bars", "--embargo-bars"),
            ("label_horizon_bars", "--label-horizon-bars"),
            ("fold_steps", "--wf-steps"),
        ):
            if field in payload:
                require(
                    type(payload[field]) is int
                    and payload[field] >= (1 if field == "fold_steps" else 0),
                    f"invalid {field}",
                )
                cli.extend([flag, str(payload[field])])
    args = build_train_parser().parse_args(cli)
    cfg = load_merged_config(args)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise ValueError("invalid resolved configuration")
    identity = config_sha256(resolved_config_mapping(resolved))
    split_contract = studio_walk_forward_contract(args, cfg)
    baseline = _matched_baseline(
        root,
        study,
        config,
        cfg,
        algo,
        seeds,
        folds,
        split_contract,
        study_revision=matches[0].get("revision"),
    )
    registration = _registered_plan(root, study, config, identity, algo, seeds, split_contract)
    settings = cfg[algo]
    return {
        "status": "draft_only",
        "study_id": study,
        "study_revision": matches[0].get("revision"),
        "algorithm": algo,
        "config_sha256": identity,
        "device_requested": str(cfg.get("device", "auto")),
        "device_actual": None,
        "rollout_steps": settings.get("n_steps") if algo == "ppo" else None,
        "batch_size": settings.get("batch_size"),
        "environments": cfg.env.get("n_envs"),
        "training_steps": int(cfg.ppo.total_timesteps),
        "checkpoint_frequency": int(cfg.ppo.checkpoint_freq),
        "split_contract": split_contract,
        "matrix": [
            item
            for s in seeds
            for item in (
                [{"seed": s, "phase": "main", "fold": None}]
                + [{"seed": s, "phase": "walk_forward", "fold": f} for f in folds]
            )
        ],
        "evaluation": "separate, subject to period and artifact admission",
        "execution": "requires registered admission",
        "baseline": baseline,
        "registration": registration,
        "admission": "required separately",
    }


def _registered_plan(
    root: Path,
    study: str,
    config: Path,
    identity: str,
    algorithm: str,
    seeds: list[int],
    split: dict[str, int] | None,
) -> dict[str, Any]:
    """Describe matching registered actions without granting execution authority.

    Args:
        root: Repository root containing the registered artifacts.
        study: Registered study whose actions are being resolved.
        config: Registered configuration identity for the plan.
        identity: Content identity or revision identifying the requested artifact.
        algorithm: Algorithm recorded in the resolved run configuration.
        seeds: Ordered registered seeds for the study.
        split: Registered chronological split settings.

    Returns:
        Matching registered actions and their identities.
    """
    from .admission import _registry

    matches = []
    for action in _registry(root).get("actions", []):
        if (
            not isinstance(action, dict)
            or action.get("action") != "train"
            or action.get("study_id") != study
        ):
            continue
        args = action.get("args")
        require(
            isinstance(args, list) and bool(args) and args[0] == "train",
            "invalid registered training command",
        )
        if not isinstance(args, list):
            raise ValueError("invalid registered training command")
        try:
            parsed = build_train_parser().parse_args(args[1:])
        except (SystemExit, TypeError) as exc:
            raise ValueError("invalid registered training command") from exc
        if not parsed.config or (root / parsed.config).resolve() != config:
            continue
        parsed.config = str(config)
        action_seeds = parsed.seeds or [parsed.seed]
        action_split = studio_walk_forward_contract(parsed, load_merged_config(parsed))
        if (parsed.algo or "ppo") != algorithm or action_seeds != seeds or action_split != split:
            continue
        require(
            action.get("walk_forward_contract") == action_split,
            "registered walk-forward contract differs",
        )
        require(
            parsed.registered_study_id == study
            and bool(action.get("revision"))
            and not parsed.overrides
            and not parsed.force
            and not parsed.mvp
            and not parsed.allow_locked_oos_for_selection,
            "registered training command contains unsafe overrides",
        )
        resolved = OmegaConf.to_container(load_merged_config(parsed), resolve=True)
        require(
            action.get("config_file_sha256") == file_sha256(config)
            and action.get("resolved_config_sha256") == identity
            and config_sha256(resolved_config_mapping(resolved)) == identity,
            "registered training configuration changed",
        )
        resources = action.get("resource_context") or {}
        require(
            resources.get("mode") in {"local", "slurm"}
            and bool(resources.get("host"))
            and (resources["mode"] != "slurm" or bool(resources.get("job_id")))
            and all(
                type(resources.get(k)) is int and resources[k] >= 0
                for k in ("minimum_cpus", "minimum_memory_bytes", "minimum_gpu_free_bytes")
            )
            and resources["minimum_cpus"] > 0,
            "registered training resource contract is incomplete",
        )
        matches.append(
            {
                "revision": action.get("revision"),
                "resource_mode": resources["mode"],
                "minimum_cpus": resources["minimum_cpus"],
                "minimum_memory_bytes": resources["minimum_memory_bytes"],
                "minimum_gpu_free_bytes": resources["minimum_gpu_free_bytes"],
            }
        )
    require(len(matches) <= 1, "ambiguous registered training plan")
    return {"status": "matched_draft", **matches[0]} if matches else {"status": "unregistered"}


def _matched_baseline(
    root: Path,
    study: str,
    config: Path,
    cfg: Any,
    algo: str,
    seeds: list[int],
    folds: list[int],
    split_contract: dict[str, int] | None = None,
    *,
    study_revision: str | None,
) -> dict[str, Any]:
    """Resolve an independently registered baseline under identical shared conditions.

    Args:
        root: Repository root containing the registered artifacts.
        study: Registered study whose actions are being resolved.
        config: Configuration or configuration path for the registered operation.
        cfg: Resolved configuration used by the caller.
        algo: Algorithm selected for the study.
        seeds: Ordered registered seeds for the study.
        folds: Registered walk-forward folds for the comparison.
        split_contract: Frozen chronological split contract.
        study_revision: Immutable revision of the registered study design.

    Returns:
        Independently registered baseline under the shared conditions.
    """
    from .admission import _registry

    records = [
        r for r in _registry(root).get("training_baselines", []) if r.get("study_id") == study
    ]
    if not records:
        return {"status": "unregistered"}
    require(len(records) == 1, "ambiguous baseline registration")
    record = records[0]
    require(not folds or split_contract is not None, "walk-forward split contract is required")
    path = (root / str(record.get("baseline_config_path", ""))).resolve()
    require(
        path.is_relative_to(root / "config")
        and path.is_file()
        and file_sha256(config) == record.get("candidate_config_sha256")
        and file_sha256(path) == record.get("baseline_config_sha256")
        and record.get("seeds") == seeds
        and record.get("folds") == folds
        and record.get("split_contract") == split_contract
        and bool(study_revision)
        and record.get("study_revision") == study_revision
        and record.get("algorithm") == algo,
        "baseline registration differs from the draft",
    )
    args = build_train_parser().parse_args(
        ["--config", str(path), "--algo", algo, "--seeds", *map(str, seeds)]
    )
    baseline = load_merged_config(args)
    candidate_values = resolved_config_mapping(OmegaConf.to_container(cfg, resolve=True))
    baseline_values = resolved_config_mapping(OmegaConf.to_container(baseline, resolve=True))
    # Only independently registered model/feature changes may differ. Training,
    # environment, agent geometry and all resource budgets remain matched.
    allowed = record.get("allowed_config_differences", [])
    require(
        isinstance(allowed, list)
        and all(
            isinstance(k, str)
            and k.split(".")[0] in {"model", "features"}
            and len(k.split(".")) == 2
            for k in allowed
        ),
        "invalid baseline difference contract",
    )
    for key in sorted(set(candidate_values) | set(baseline_values)):
        left, right = candidate_values.get(key), baseline_values.get(key)
        if isinstance(left, dict) and isinstance(right, dict):
            for field in sorted(set(left) | set(right)):
                require(
                    left.get(field) == right.get(field) or f"{key}.{field}" in allowed,
                    f"baseline {key}.{field} differs from candidate",
                )
        else:
            require(left == right, f"baseline {key} differs from candidate")
    require(
        config_sha256(candidate_values) == record.get("candidate_resolved_config_sha256")
        and config_sha256(baseline_values) == record.get("baseline_resolved_config_sha256"),
        "baseline resolved configuration identity changed",
    )
    return {
        "status": "matched_draft",
        "config": path.relative_to(root).as_posix(),
        "config_file_sha256": file_sha256(path),
        "seeds": seeds,
        "folds": folds,
        "split_contract": split_contract,
        "shared_conditions": sorted(set(candidate_values) - {k.split(".")[0] for k in allowed}),
        "allowed_config_differences": allowed,
    }
