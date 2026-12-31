"""Resolve Studio actions against an operator-controlled local admission registry."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
from collections.abc import Mapping
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Any, cast

from artifacts.identity import file_sha256
from artifacts.invariants import InvariantViolationError, require, require_present
from evaluation.metrics.study_design import DateWindow
from evaluation.period_role import (
    evaluation_input_end,
    evaluation_period_role,
    evaluation_period_start,
)
from training.configuration.research_protocol import EXPECTED_EXPOSED

from .jobs import AdmittedJob, command_identity


def _local_file(root: Path, value: Any) -> Path:
    """Resolve a registered file within the workspace.

    Args:
        root: Resolved workspace root.
        value: Path stored in the operator's registration record.

    Returns:
        Existing absolute file path within the workspace.
    """
    if not isinstance(value, str) or not value:
        raise InvariantViolationError("registered path is missing")
    path = (root / value).resolve()
    require(path.is_relative_to(root) and path.is_file(), "registered file is unavailable")
    return path


def _source_commit(root: Path) -> str:
    """Return the current revision only when the checkout is clean.

    Args:
        root: Checkout in which Git resolves the revision.

    Returns:
        Full commit identifier used to compare against the registration.
    """

    def git(*args: str) -> str:
        """Read Git output from the checkout with a bounded wait.

        Args:
            *args: Git arguments for a read-only repository query.

        Returns:
            Standard output with surrounding whitespace removed.
        """
        try:
            return subprocess.run(
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("source revision is unavailable") from exc

    require(
        not git("status", "--porcelain", "--untracked-files=normal"), "source checkout is dirty"
    )
    return git("rev-parse", "HEAD")


def _digest(value: Any) -> str:
    """Hash the canonical JSON representation used by admission identities.

    Args:
        value: JSON-serializable registration value without non-finite numbers.

    Returns:
        Hexadecimal SHA-256 digest of the canonical encoding.
    """
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _registry(root: Path) -> dict[str, Any]:
    """Read the workspace's operator-controlled admission registry.

    Args:
        root: Resolved workspace root containing protected Studio logs.

    Returns:
        Registry document, or an empty v1 registry when none exists.
    """
    path = (root / "logs/studio/admissions.json").resolve()
    require(
        path.is_relative_to(root / "logs/studio"), "admission registry escapes protected storage"
    )
    if not path.is_file():
        return {"schema_version": "studio-admissions-v1", "actions": []}
    registry = json.loads(path.read_text(encoding="utf-8"))
    require(
        registry.get("schema_version") == "studio-admissions-v1", "unsupported admission registry"
    )
    return cast(dict[str, Any], registry)


def list_registered_actions(root: Path) -> list[dict[str, str]]:
    """List local registration identifiers without exposing commands or evidence paths.

    Args:
        root: Workspace containing the admission registry.

    Returns:
        Action, study and revision identifiers for complete records.
    """
    registry = _registry(root.resolve())
    return [
        {key: str(record[key]) for key in ("action", "study_id", "revision")}
        for record in registry.get("actions", [])
        if isinstance(record, dict)
        and all(key in record for key in ("action", "study_id", "revision"))
    ]


def _development_window(cfg: Any) -> tuple[str, str]:
    """Validate that development selection follows training and avoids the report period.

    Args:
        cfg: Resolved configuration containing the data split and evaluation role.

    Returns:
        Start and end dates of the development input window as ISO strings.
    """
    require(
        evaluation_period_role(cfg) == "development_validation", "report-only action is blocked"
    )
    start = evaluation_period_start(cfg)
    end = evaluation_input_end(cfg)
    require(start is not None and end is not None, "development evaluation is unavailable")
    split = cfg.data.split
    training = DateWindow(
        "training",
        date.fromisoformat(str(split.train_start)),
        date.fromisoformat(str(split.train_end)),
    )
    start = require_present(start, "development evaluation is unavailable")
    end = require_present(end, "development evaluation is unavailable")
    development = DateWindow("development", date.fromisoformat(start), date.fromisoformat(end))
    exposed = DateWindow("exposed", *(date.fromisoformat(x) for x in EXPECTED_EXPOSED))
    require(
        training.start <= training.end < development.start <= development.end
        and not training.overlaps(exposed)
        and not development.overlaps(exposed),
        "selection overlaps the exposed report period",
    )
    return start, end


def _validate_resources(root: Path, contract: Mapping[str, Any]) -> None:
    """Verify the current execution host and capacity against the registered resource contract.

    Args:
        root: Resolved workspace root used to determine local execution eligibility.
        contract: Registered host, execution mode and minimum resource limits.
    """
    from compute.slurm.worker_resources import available_resources, gpu_memory_inventory

    require(contract.get("host") == socket.gethostname(), "execution host differs")
    mode = contract.get("mode")
    if mode == "slurm":
        require(
            bool(contract.get("job_id"))
            and os.environ.get("SLURM_JOB_ID") == str(contract["job_id"])
            and bool(os.environ.get("SLURM_STEP_ID"))
            and bool(os.environ.get("SLURMD_NODENAME")),
            "an active compute step is required",
        )
    else:
        require(
            mode == "local" and not root.is_relative_to(Path("/scratch/work")),
            "local execution is unavailable here",
        )
    resources = available_resources()
    cpu = contract.get("minimum_cpus")
    memory = contract.get("minimum_memory_bytes")
    gpu = contract.get("minimum_gpu_free_bytes")
    require(
        all(type(value) is int and value >= 0 for value in (cpu, memory, gpu))
        and isinstance(cpu, int)
        and cpu > 0,
        "resource contract is incomplete",
    )
    require(resources["cpu_affinity"] >= cpu, "CPU capacity is insufficient")
    if memory:
        require(
            resources["memory_limit_bytes"] is not None
            and resources["memory_limit_bytes"] >= memory,
            "memory capacity is unverified",
        )
    if gpu:
        require(
            any(device["free_bytes"] >= gpu for device in gpu_memory_inventory()),
            "GPU capacity is unverified",
        )


def _verified_source_run(
    root: Path,
    run: Path,
    checkpoint: Path,
    record: Mapping[str, Any],
    *,
    study: str,
    source_commit: str,
) -> dict[str, Any]:
    """Bind the owning run and checkpoint to independently pinned registry identities.

    Args:
        root: Resolved workspace root.
        run: Resolved run directory under the workspace's outputs.
        checkpoint: Resolved checkpoint within the run.
        record: Admission record containing expected artifact digests.
        study: Registered empirical study identifier.
        source_commit: Clean checkout revision required by the registration.

    Returns:
        Validated run manifest after checking source, data, config and checkpoint identities.
    """
    from artifacts.typed_manifests import RunManifest, validate_run_document

    require(
        run.is_relative_to(root / "outputs") and checkpoint.is_relative_to(run),
        "checkpoint is outside its registered run",
    )
    manifest_path = run / "run_manifest.json"
    require(
        manifest_path.is_file() and file_sha256(manifest_path) == record.get("run_manifest_sha256"),
        "registered run manifest changed",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_run_document(manifest)
    owning = RunManifest.from_document(manifest)
    source = manifest.get("source", {})
    protocol = manifest.get("training_protocol", {})
    campaign = protocol.get("plan2_campaign_identity") or {}
    require(
        source.get("available") is True
        and source.get("head") == source_commit
        and source.get("dirty_files") == [],
        "source run revision is unverified",
    )
    require(
        (protocol.get("study_id") or campaign.get("campaign_id")) == study,
        "source run study differs",
    )
    require(
        (protocol.get("verified_input_manifest_sha256") or campaign.get("data_manifest_sha256"))
        == record["data_manifest_sha256"],
        "source run data identity differs",
    )
    datasets = manifest.get("datasets", {})
    for name in ("train_bars", "train_features", "test_bars", "test_features"):
        digest = (datasets.get(name) or {}).get("sha256")
        require(
            isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest),
            "source run dataset identity is unverified",
        )
    config = run / "config.yaml"
    require(
        config.is_file() and (manifest.get("config") or {}).get("sha256") == file_sha256(config),
        "source run config differs",
    )
    require(
        owning.checkpoint_path is not None
        and (root / owning.checkpoint_path).resolve() == checkpoint
        and checkpoint.is_file()
        and file_sha256(checkpoint) == owning.checkpoint_sha256 == record.get("checkpoint_sha256"),
        "registered checkpoint changed",
    )
    return cast(dict[str, Any], manifest)


def resolve_registered_action(
    root: Path, request: Mapping[str, Any]
) -> tuple[AdmittedJob, str, str]:
    """Resolve a registered action without accepting paths, commands or gates from HTTP.

    Args:
        root: Workspace containing the operator's registry and referenced artifacts.
        request: Action, study ID and revision identifying one registered record.

    Returns:
        Admitted job, request digest and resolved configuration digest.
    """
    from omegaconf import OmegaConf

    from .governance import _load_study_catalog_cached

    root = root.resolve()
    require(set(request) == {"action", "study_id", "revision"}, "invalid registered action request")
    action, study, revision = (request[key] for key in ("action", "study_id", "revision"))
    require(action in {"train", "evaluate", "resume"}, "unsupported registered action")
    registry = _registry(root)
    records = [
        item
        for item in registry.get("actions", [])
        if isinstance(item, dict)
        and (item.get("action"), item.get("study_id"), item.get("revision"))
        == (action, study, revision)
    ]
    require(len(records) == 1, "registered action revision is missing or ambiguous")
    record = records[0]
    catalog = _load_study_catalog_cached(root)["studies"]
    require(
        any(s["id"] == study and s["type"] == "empirical" for s in catalog),
        "empirical study is not registered",
    )
    source_commit = _source_commit(root)
    require(source_commit == record["source_commit"], "source revision changed")
    resources = record["resource_context"]
    _validate_resources(root, resources)
    data = _local_file(root, record["data_manifest_path"])
    require(file_sha256(data) == record["data_manifest_sha256"], "data manifest changed")
    config_path = _local_file(root, record["config_path"])
    require(file_sha256(config_path) == record["config_file_sha256"], "registered config changed")
    args = record["args"]
    require(
        isinstance(args, list) and all(isinstance(arg, str) for arg in args),
        "invalid registered command",
    )
    output = (root / record["output"]).resolve()
    require(
        output != root / "outputs" and output.is_relative_to(root / "outputs"),
        "output must be inside outputs",
    )
    gpu_interval = None
    if action in {"train", "resume"}:
        from training.cli_arguments import build_train_parser
        from training.configuration.cli import load_merged_config
        from training.configuration.survival_gate import validate_portfolio_gate

        require(args[:1] == ["train"], "invalid training command")
        allowed = {
            "--config",
            "--algo",
            "--arch",
            "--seed",
            "--seeds",
            "--variant",
            "--out",
            "--resume-checkpoint",
            "--verified-input-manifest",
            "--verified-input-sha256",
            "--registered-study-id",
            "--resume-checkpoint-sha256",
            "--resume-receipt-sha256",
            "--studio-resume-fold",
        }
        split_flags = {
            "--walk-forward",
            "--wf-splits",
            "--purge-bars",
            "--embargo-bars",
            "--label-horizon-bars",
            "--wf-steps",
        }
        if action == "train" or "--studio-resume-fold" in args:
            allowed.update(split_flags)
        require(
            all(not arg.startswith("-") or arg in allowed for arg in args[1:]),
            "unsafe training flags",
        )
        try:
            parsed = build_train_parser().parse_args(args[1:])
        except SystemExit as exc:
            raise ValueError("invalid registered training arguments") from exc
        require(
            parsed.config and (root / parsed.config).resolve() == config_path,
            "training config differs",
        )
        require(
            config_path.is_relative_to(root / "config"),
            "training config must be registered under config",
        )
        parsed.config = str(config_path)
        require((root / parsed.out).resolve() == output, "training output differs")
        require(
            not parsed.overrides
            and not parsed.force
            and not parsed.mvp
            and not parsed.allow_locked_oos_for_selection,
            "unsafe training flags",
        )
        require(bool(parsed.resume_checkpoint) == (action == "resume"), "resume action mismatch")
        require(
            (bool(parsed.resume_checkpoint_sha256) and bool(parsed.resume_receipt_sha256))
            if action == "resume"
            else not (parsed.resume_checkpoint_sha256 or parsed.resume_receipt_sha256),
            "resume hash binding differs",
        )
        require(
            parsed.registered_study_id == study
            and parsed.verified_input_sha256 == record["data_manifest_sha256"]
            and parsed.verified_input_manifest
            and (root / parsed.verified_input_manifest).resolve() == data,
            "training input or study binding differs",
        )
        cfg = load_merged_config(parsed)
        if OmegaConf.select(cfg, "resources.enabled", default=False):
            interval = OmegaConf.select(cfg, "resources.sample_interval_seconds")
            require(
                type(interval) in (int, float) and isfinite(interval) and interval > 0,
                "GPU sampling interval must be positive and finite",
            )
            gpu_interval = float(interval)
        parsed.algo = parsed.algo or "ppo"
        parsed.arch = parsed.arch or str(cfg.agent.get("arch", "tcn"))
        require(str(parsed.algo).lower() in {"ppo", "sac"}, "unsupported registered learner")
        _development_window(cfg)
        from market_data.loading.verified_sources import verify_configured_sources
        from training.configuration.studio_checkpoint import (
            studio_walk_forward_contract,
            validate_studio_fit_config,
            validate_studio_fold_resume_args,
        )

        validate_studio_fold_resume_args(parsed)
        require(
            parsed.studio_resume_fold is None or action == "resume",
            "fold resume requires a resume action",
        )
        validate_studio_fit_config(cfg, algo=str(parsed.algo).lower())
        require(
            parsed.walk_forward or not any(arg in split_flags for arg in args[1:]),
            "walk-forward flags require a walk-forward request",
        )
        split_contract = studio_walk_forward_contract(parsed, cfg)
        require(
            record.get("walk_forward_contract") == split_contract,
            "registered walk-forward contract differs",
        )
        if split_contract is not None:
            validate_studio_fit_config(
                cfg, algo=str(parsed.algo).lower(), budget=split_contract["fold_steps"]
            )
        verify_configured_sources(cfg, root, data, record["data_manifest_sha256"])
        try:
            validate_portfolio_gate(cfg=cfg, args=parsed)
        except SystemExit as exc:
            raise ValueError("portfolio admission failed") from exc
        kind = "train"
    else:
        from evaluation.reanalysis.cli import build_reanalysis_parser

        require(args[:1] == ["reanalyze"], "invalid evaluation command")
        allowed = {
            "--run",
            "--output",
            "--checkpoint",
            "--development-validation",
            "--verified-input-manifest",
            "--verified-input-sha256",
        }
        require(
            all(not arg.startswith("--") or arg in allowed for arg in args[1:]),
            "unsafe evaluation flags",
        )
        try:
            parsed = build_reanalysis_parser().parse_args(args[1:])
        except SystemExit as exc:
            raise ValueError("invalid registered evaluation arguments") from exc
        run = (root / parsed.run).resolve()
        require(
            run.is_relative_to(root / "outputs") and run.is_dir(), "evaluation run is unavailable"
        )
        require(
            (root / parsed.output).resolve() == output and not output.is_relative_to(run),
            "invalid evaluation output",
        )
        checkpoint = (run / (parsed.checkpoint or "")).resolve()
        require(bool(parsed.checkpoint), "checkpoint is required")
        manifest = _verified_source_run(
            root, run, checkpoint, record, study=study, source_commit=source_commit
        )
        from evaluation.period_role import validate_development_reanalysis
        from market_data.loading.verified_sources import verify_configured_sources

        from .governance import _development_selection_errors

        require(
            not _development_selection_errors(root, run, manifest),
            "source run is not verified development evidence",
        )
        require(config_path == (run / "config.yaml").resolve(), "evaluation config differs")
        from omegaconf import DictConfig

        loaded = OmegaConf.load(config_path)
        if not isinstance(loaded, DictConfig):
            raise ValueError("invalid registered configuration")
        cfg = loaded
        _development_window(cfg)
        validate_development_reanalysis(cfg)
        require(
            parsed.development_validation
            and not parsed.allow_historical
            and parsed.test_window is None
            and parsed.verified_input_sha256 == record["data_manifest_sha256"]
            and parsed.verified_input_manifest
            and (root / parsed.verified_input_manifest).resolve() == data,
            "evaluation input binding differs",
        )
        verify_configured_sources(cfg, root, data, record["data_manifest_sha256"])
        kind = "evaluate"
    if action == "resume":
        import re

        from artifacts.checkpoint_resume import checkpoint_receipt_path, validate_checkpoint_receipt
        from training.configuration.studio_checkpoint import (
            interrupted_studio_fold,
            interrupted_studio_run,
            registered_checkpoint_identity,
            registered_fold_checkpoint_identity,
            studio_checkpoint_boundary,
        )
        from training.setup.model_state import _validate_q5_resume_state

        _validate_q5_resume_state(cfg, resume_checkpoint=parsed.resume_checkpoint)
        checkpoint = (root / parsed.resume_checkpoint).resolve()
        run = (root / record["checkpoint_run"]).resolve()
        match = re.fullmatch(r"ppo_ckpt_(\d+)_steps\.zip", checkpoint.name)
        fold = parsed.studio_resume_fold
        if fold is None:
            require(interrupted_studio_run(root, checkpoint) == run, "resume run differs")
            expected = registered_checkpoint_identity(
                root=root,
                run=run,
                cfg=cfg,
                args=parsed,
                seed=int(parsed.seed),
                source_commit=source_commit,
            )
            budget = int(cfg.ppo.total_timesteps)
        else:
            interrupted_studio_fold(root, checkpoint, run, fold)
            expected = registered_fold_checkpoint_identity(
                root=root,
                run=run,
                cfg=cfg,
                args=parsed,
                seed=int(parsed.seed),
                source_commit=source_commit,
                fold=fold,
                split_sha256=str(record.get("fold_split_sha256", "")),
            )
            budget = int(expected["requested_transitions"])
        require(
            match is not None and not output.is_relative_to(run),
            "resume requires an interrupted checkpoint and a separate output",
        )
        require(
            not parsed.seeds and record.get("checkpoint_identity") == expected,
            "resume identity differs from the registered fit",
        )
        receipt_path = checkpoint_receipt_path(checkpoint)
        require(
            checkpoint.is_file()
            and receipt_path.is_file()
            and file_sha256(checkpoint)
            == record.get("checkpoint_sha256")
            == parsed.resume_checkpoint_sha256
            and file_sha256(receipt_path)
            == record.get("checkpoint_receipt_sha256")
            == parsed.resume_receipt_sha256,
            "resume checkpoint or receipt changed",
        )
        match = require_present(match, "checkpoint name is invalid")
        receipt = validate_checkpoint_receipt(
            checkpoint,
            expected_identity=expected,
            maximum_timesteps=budget,
            require_training_runtime=True,
        )
        require(
            int(receipt["num_timesteps"]) == int(match.group(1))
            and studio_checkpoint_boundary(
                cfg, int(receipt["num_timesteps"]), algo=str(parsed.algo).lower(), budget=budget
            ),
            "resume checkpoint is outside a scheduled completed rollout or fit budget",
        )
        require(record.get("maximum_timesteps") == budget, "resume budget differs")
    if OmegaConf.select(cfg, "features.expressions", default=[]):
        from evaluation.promoted_feature_admission import verify_promoted_bindings

        verify_promoted_bindings(
            root, cfg, manifest_path=str(data), manifest_sha256=record["data_manifest_sha256"]
        )
    resolved = OmegaConf.to_container(cfg, resolve=True)
    from configuration.hashing import config_sha256, resolved_config_mapping

    config_hash = config_sha256(resolved_config_mapping(resolved))
    require(config_hash == record["resolved_config_sha256"], "resolved config changed")
    draft_hash = _digest(request)
    outputs = (output,)
    identity = {
        "action": action,
        "study_id": study,
        "revision": revision,
        "source_commit": source_commit,
        "data_manifest_sha256": record["data_manifest_sha256"],
        "period_role": "development_validation",
        "draft_sha256": draft_hash,
        "config_sha256": config_hash,
        "resource_context_sha256": _digest(resources),
        "command_sha256": command_identity(kind, args, outputs),
    }
    if action == "evaluate":
        identity["run_manifest_sha256"] = record["run_manifest_sha256"]
        identity["checkpoint_sha256"] = record["checkpoint_sha256"]
    if action == "resume":
        identity["checkpoint_identity"] = expected
        identity["checkpoint_sha256"] = record["checkpoint_sha256"]
        identity["checkpoint_receipt_sha256"] = record["checkpoint_receipt_sha256"]
    receipt_path = _local_file(root, record["receipt_path"])
    require(file_sha256(receipt_path) == record["receipt_sha256"], "admission receipt changed")
    gates = {
        key: "PASS" for key in ("study", "data", "period", "risk", "resources", "source", "output")
    }
    if action in {"resume", "evaluate"}:
        gates["checkpoint"] = "PASS"
    seeds = tuple(parsed.seeds or [parsed.seed]) if action in {"train", "resume"} else ()
    require(len(set(seeds)) == len(seeds), "duplicate training seeds")
    target = int(cfg.ppo.total_timesteps) if seeds else None
    return (
        AdmittedJob(
            kind,
            tuple(args),
            outputs,
            receipt_path,
            identity,
            gates,
            target,
            seeds,
            {
                key: resources[key]
                for key in (
                    "mode",
                    "minimum_cpus",
                    "minimum_memory_bytes",
                    "minimum_gpu_free_bytes",
                )
            },
            gpu_interval,
        ),
        draft_hash,
        config_hash,
    )
