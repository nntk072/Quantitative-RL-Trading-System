"""Reproducibility manifest helpers for immutable training artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from artifacts.atomic import write_json_atomic
from artifacts.identity import file_sha256 as file_sha256
from artifacts.typed_manifests import RunManifest, validate_run_document
from features.pipeline.normalization import apply_rolling_zscore_state

STOP_CANDIDATE_SCHEMA_VERSION = "rq1-stop-menu-v1"
SEQUENCE_FEATURE_SCHEMA_VERSION = "sequence-feature-columns-v1"
SEQUENCE_FEATURE_VALIDITY_SCHEMA_VERSION = "sequence-feature-validity-channels-v1"
# Python's hash secret is fixed before module import. Capture the startup
# environment once so later mutation of os.environ cannot misreport it.
_PYTHONHASHSEED_ENV_AT_STARTUP = os.environ.get("PYTHONHASHSEED")


def build_sequence_feature_schema(
    columns: list[str] | tuple[str, ...], *, include_validity_channels: bool = False
) -> dict[str, Any]:
    """Describe the ordered numeric feature coordinates supplied to the policy.

    Args:
        columns: Column names in output order.
        include_validity_channels: Whether a finite-value mask channel follows each feature block.

    Returns:
        Ordered numeric feature coordinates supplied to the policy, as a schema record.

    Raises:
        ValueError: If the column names are empty or not unique.
    """
    names = [str(column) for column in columns]
    if not names or len(names) != len(set(names)):
        raise ValueError("sequence feature schema requires non-empty unique column names")
    if include_validity_channels:
        layout = {
            "base_version": SEQUENCE_FEATURE_SCHEMA_VERSION,
            "channel_order": "feature_values_then_finite_masks",
            "validity_definition": "finite_after_float32_conversion",
            "columns": names,
        }
        payload = json.dumps(layout, separators=(",", ":")).encode("utf-8")
        return {
            "version": SEQUENCE_FEATURE_VALIDITY_SCHEMA_VERSION,
            "width": len(names) * 2,
            "value_width": len(names),
            "validity_width": len(names),
            "columns": names,
            "channel_order": layout["channel_order"],
            "validity_definition": layout["validity_definition"],
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    payload = json.dumps(names, separators=(",", ":")).encode("utf-8")
    return {
        "version": SEQUENCE_FEATURE_SCHEMA_VERSION,
        "width": len(names),
        "columns": names,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def validate_sequence_feature_schema(
    actual: dict[str, Any] | None,
    expected: dict[str, Any],
    *,
    allow_legacy: bool = False,
) -> str:
    """Fail closed on missing or reordered model sequence coordinates.

    Args:
        actual: Key-value data used for the actual.
        expected: Key-value data used for the expected.
        allow_legacy: Whether to enable or require the allow legacy.

    Returns:
        Schema identity string once ``actual`` matches ``expected``.

    Raises:
        ValueError: If the training manifest lacks a sequence feature schema without the legacy opt-
            in, or the evaluated schema differs from it.
    """
    if actual is None:
        if allow_legacy:
            return "legacy_unverified"
        raise ValueError(
            "source run manifest lacks the sequence feature schema; pass "
            "--allow-legacy-sequence-schema only for an explicitly unverified replay"
        )
    if actual != expected:
        raise ValueError("evaluated sequence feature schema differs from the training manifest")
    return "verified"


def build_stop_candidate_schema(cfg: DictConfig) -> dict[str, Any]:
    """Describe the effective structural stop-candidate contract in a run.

    This is stored both in the run manifest and the SB3 checkpoint. The feature
    cache identity still carries the full feature configuration and data hash;
    this compact record makes the stop-menu compatibility boundary explicit.

    Args:
        cfg: Run configuration used by this operation.

    Returns:
        Structural stop-candidate contract recorded in the run.

    Raises:
        ValueError: If the swing candidate count is not between 1 and 3, or the target timeframes
            are empty or contain duplicates.
    """
    structure = OmegaConf.select(cfg, "features.structure", default={})
    if not isinstance(structure, (DictConfig, dict)):
        structure = {}
    enabled = bool(structure.get("enabled", False))
    count = int(structure.get("swing_candidate_count", 1)) if enabled else 1
    if not 1 <= count <= 3:
        raise ValueError("features.structure.swing_candidate_count must be between 1 and 3")
    timeframes = structure.get(
        "timeframes",
        OmegaConf.select(cfg, "features.structure_timeframes", default=("M5", "M15", "H1")),
    )
    if isinstance(timeframes, str):
        timeframes = (timeframes,)
    if not timeframes:
        timeframes = ("M5", "M15", "H1")
    point_size = OmegaConf.select(cfg, "costs.point_size", default=None)
    price_increment = structure.get("candidate_price_increment")
    if price_increment is None:
        price_increment = point_size
    resolved_features_raw = OmegaConf.to_container(cfg.features, resolve=True)
    resolved_features: dict[str, Any] = {}
    if isinstance(resolved_features_raw, dict):
        resolved_features = {str(key): value for key, value in resolved_features_raw.items()}
    resolved_strategy = OmegaConf.to_container(cfg.strategy, resolve=True)
    feature_source_keys = (
        "structure",
        "htf_timeframes",
        "include_pd_context",
        "include_po3",
        "include_fvg_ifvg",
        "fvg_timeframes",
        "ifvg_mtf",
        "include_po3_full",
        "include_strategy_state",
        "include_session_ohlc",
        "po3_htf",
        "po3_ltf",
        "po3_reference_timeframes",
    )
    feature_stop_sources = {
        key: resolved_features.get(key) for key in feature_source_keys if key in resolved_features
    }
    # Stop/target selection consumes risk.target_timeframes. Observation MTF
    # windows are an independent model-input setting and must not alter the
    # recorded execution menu. Keep the same fallback used by environment and
    # backtest factories for older run snapshots that predate this config key.
    stop_menu_timeframes = OmegaConf.select(
        cfg, "risk.target_timeframes", default=("M5", "M15", "H1")
    )
    if isinstance(stop_menu_timeframes, str):
        stop_menu_timeframes = (stop_menu_timeframes,)
    stop_menu_timeframes = [str(tf).upper() for tf in stop_menu_timeframes]
    if not stop_menu_timeframes or len(stop_menu_timeframes) != len(set(stop_menu_timeframes)):
        raise ValueError("risk.target_timeframes must be non-empty and contain no duplicates")

    return {
        "schema_version": STOP_CANDIDATE_SCHEMA_VERSION,
        "strategy_name": str(OmegaConf.select(cfg, "strategy.name", default="baseline")),
        "menu": (
            "recent_confirmed_unswept_mtf_swings_v1"
            if count > 1
            else "legacy_last_accepted_swing_v1"
        ),
        "enabled": enabled,
        "candidate_count_per_side_per_timeframe": count,
        "timeframes": [str(tf).upper() for tf in timeframes],
        "stop_menu_timeframes": stop_menu_timeframes,
        "confirmation": "completed_source_bar_close",
        "staleness": "drop_swept_or_after_count_newer_distinct_confirmations",
        "candidate_families": [
            "strategy_specific_ifvg_fvg",
            "multi_htf_confirmed_swings",
            "prior_day_week_levels",
            "deviation_levels",
        ],
        "ifvg_candidate_sources": [
            "ifvg_far_edge",
            "ifvg_through_zone_extreme_when_observed",
        ],
        "feature_stop_sources": feature_stop_sources,
        "strategy_config": resolved_strategy,
        "deduplication": {
            "rule": "newest_confirmed_price_level_per_side",
            "price_increment": None if price_increment is None else float(price_increment),
        },
        "stop_buffer_points": float(OmegaConf.select(cfg, "env.sl_buffer_pts", default=0.0)),
        "minimum_distance": {
            "absolute_points": float(OmegaConf.select(cfg, "risk.min_sl_points", default=0.0)),
            "round_trip_cost_multiple": float(
                OmegaConf.select(cfg, "risk.min_sl_cost_mult", default=0.0)
            ),
            "atr_multiple": float(OmegaConf.select(cfg, "risk.min_sl_atr_mult", default=0.0)),
        },
        "manipulation_filter": str(
            OmegaConf.select(cfg, "strategy.manipulation_filter", default="against")
        ),
        "menu_order": "ascending_distance_stable_source_insertion_ties",
        "selection_rule": "policy_fraction_selects_candidate_by_distance_with_stable_ties",
    }


def dataframe_sha256(frame: pd.DataFrame) -> str:
    """Hash column names, index and typed cell values deterministically.

    Args:
        frame: Table of rows with the columns this helper reads.

    Returns:
        SHA-256 hex digest of the frame's contents.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps([str(column) for column in frame.columns]).encode())
    row_hashes = pd.util.hash_pandas_object(frame, index=True, categorize=True).to_numpy(
        dtype=np.uint64
    )
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def dataset_record(frame: pd.DataFrame) -> dict[str, Any]:
    """Describe and fingerprint one concrete dataset split.

    Args:
        frame: Table of rows with the columns this helper reads.

    Returns:
        Description and fingerprint of one dataset split.
    """
    return {
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "start": str(frame.index.min()) if len(frame) else None,
        "end": str(frame.index.max()) if len(frame) else None,
        "sha256": dataframe_sha256(frame),
    }


def array_sha256(array: np.ndarray[Any, Any]) -> str:
    """Hash an array with its dtype and shape included.

    Args:
        array: Array to hash.

    Returns:
        SHA-256 hex digest of the array's bytes.
    """
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(json.dumps(list(contiguous.shape)).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _source_state(repository: Path) -> dict[str, Any]:
    """Capture the source commit and dirty path list when Git is available.

    Args:
        repository: Repository root directory.

    Returns:
        Source commit and dirty-path list, when Git is available.
    """
    try:
        head = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repository), "status", "--porcelain=v1"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "head": None, "dirty_paths": []}
    dirty_files: list[dict[str, Any]] = []
    for line in status:
        relative = line[3:] if len(line) >= 4 else ""
        path = repository / relative
        if path.is_dir():
            listing = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "--",
                    relative,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.splitlines()
            relatives = sorted(listing)
        else:
            relatives = [relative]
        for dirty_relative in relatives:
            dirty_path = repository / dirty_relative
            record: dict[str, Any] = {"path": dirty_relative}
            if dirty_path.is_file():
                record["sha256"] = file_sha256(dirty_path)
            dirty_files.append(record)
    return {
        "available": True,
        "head": head,
        "dirty_files": sorted(dirty_files, key=lambda item: str(item["path"])),
    }


def source_state(repository: Path) -> dict[str, Any]:
    """Return source commit and dirty-file provenance for a repository.

    Args:
        repository: Repository root whose Git state should be captured.

    Returns:
        Git availability, current commit, and dirty relative file records.
    """
    return _source_state(repository)


def _runtime_versions() -> dict[str, str | None]:
    """Return the versions of the runtime libraries that produced the run.

    Returns:
        Versions of the runtime libraries that produced the run, keyed by library name.
    """
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "python_hash_seed_env": _PYTHONHASHSEED_ENV_AT_STARTUP,
    }
    for distribution in ("numpy", "pandas", "torch", "stable-baselines3", "gymnasium"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    try:
        import torch

        versions["cuda_available"] = str(bool(torch.cuda.is_available()))
        if torch.cuda.is_available():
            versions["cuda_device"] = torch.cuda.get_device_name(0)
    except ImportError:
        versions["cuda_available"] = "unknown"
    versions["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return versions


def build_evaluation_provenance(repository: Path) -> dict[str, Any]:
    """Capture the code tree and runtime that produced a deterministic replay.

    Args:
        repository: Repository root directory.

    Returns:
        Code-tree and runtime provenance of the deterministic replay.
    """
    return {
        "source": _source_state(repository.resolve()),
        "runtime": _runtime_versions(),
        "python_executable": sys.executable,
    }


def build_training_run_manifest(
    *,
    repository: Path,
    config_path: Path,
    datasets: dict[str, pd.DataFrame],
    dataset_records: dict[str, dict[str, Any]] | None = None,
    split: dict[str, str],
    seed: int,
    completed_steps: int,
    action_schema: dict[str, Any] | None,
    observation_schema: dict[str, Any] | None = None,
    sequence_feature_schema: dict[str, Any] | None = None,
    stop_candidate_schema: dict[str, Any] | None = None,
    feature_cache_path: Path | None,
    feature_cache_hash: str | None,
    feature_cache_mode: str | None = None,
    feature_cache_materialized: bool = True,
    checkpoint_path: Path | None,
    checkpoint_kind: str | None = None,
    execution_protocol: dict[str, Any],
    metrics_protocol: dict[str, Any],
    artifact_paths: dict[str, str],
    training_architecture: dict[str, Any] | None = None,
    training_protocol: dict[str, Any] | None = None,
    feature_normalization_state_path: Path | None = None,
) -> dict[str, Any]:
    """Build a source/data/config/checkpoint/runtime manifest for one trial.

    Args:
        repository: Repository root directory.
        config_path: Path to the configuration file.
        datasets: Dataset tables keyed by split name.
        dataset_records: Key-value data used for the dataset records.
        split: Key-value data used for the split.
        seed: Random seed used to make sampling reproducible.
        completed_steps: Number specifying the completed steps for this operation.
        action_schema: Key-value data used for the action schema.
        observation_schema: Key-value data used for the observation schema.
        sequence_feature_schema: Key-value data used for the sequence feature schema.
        stop_candidate_schema: Key-value data used for the stop candidate schema.
        feature_cache_path: Path of the feature cache file.
        feature_cache_hash: Content hash of the feature cache.
        feature_cache_mode: Whether the matrix was built, reused, or held in memory.
        feature_cache_materialized: Whether a feature matrix cache was written to disk.
        checkpoint_path: Path of the checkpoint file.
        checkpoint_kind: ``full_resume`` or ``inference_only``; required with a checkpoint path.
        execution_protocol: Key-value data used for the execution protocol.
        metrics_protocol: Key-value data used for the metrics protocol.
        artifact_paths: Key-value data used for the artifact paths.
        training_architecture: Key-value data used for the training architecture.
        training_protocol: Key-value data used for the training protocol.
        feature_normalization_state_path: Train-fitted source-timeframe and matrix statistics.

    Returns:
        Training run manifest covering the source, data, config, checkpoint and runtime of one trial.

    Raises:
        ValueError: If a required manifest section is missing or inconsistent: the action or entry-
            execution schema, split dates, dataset identities, feature-cache mode, feature build
            identity, normalization state, or stop and sequence schemas.
        FileNotFoundError: If the required feature cache, checkpoint, or normalization state file is
            missing.
    """
    action_schema = _validate_named_schema(
        action_schema,
        label="action",
        coordinate_key="coordinates",
        width_key="width",
        identity_key="key",
    )
    action_flags = (
        "has_direction",
        "has_sl_mode",
        "has_tp_mode",
        "has_multi_tp",
        "has_simplex",
    )
    if any(type(action_schema.get(flag)) is not bool for flag in action_flags):
        raise ValueError("run manifest action schema requires explicit action flags")
    action_coordinates = action_schema.get("coordinates", [])
    has_entry_execution = action_schema.get("has_entry_execution")
    entry_execution_coordinates = {"entry_execution", "limit_offset_atr", "limit_ttl_bars"}
    declares_entry_execution = bool(
        isinstance(action_coordinates, list)
        and entry_execution_coordinates.intersection(action_coordinates)
    )
    if declares_entry_execution and type(has_entry_execution) is not bool:
        raise ValueError("run manifest entry-execution schema requires an explicit action flag")
    if declares_entry_execution and has_entry_execution is not True:
        raise ValueError(
            "run manifest entry-execution coordinates require has_entry_execution=true"
        )
    if has_entry_execution is True and not entry_execution_coordinates.issubset(
        set(action_coordinates) if isinstance(action_coordinates, list) else set()
    ):
        raise ValueError("run manifest entry-execution schema requires all conditional coordinates")
    observation_schema = _validate_named_schema(
        observation_schema,
        label="observation",
        coordinate_key="observation_coordinates",
        width_key="observation_width",
    )
    if type(observation_schema.get("entry_state_visibility")) is not bool:
        raise ValueError("run manifest observation schema requires entry_state_visibility")

    resolved_dataset_records = dict(dataset_records or {})
    for name, frame in sorted(datasets.items()):
        resolved_dataset_records[name] = dataset_record(frame)
    required_split = {"train_start", "train_end", "test_start"}
    if not required_split.issubset(split):
        raise ValueError(
            "run manifest split must include train_start, train_end, and test_start; "
            f"missing {sorted(required_split.difference(split))}"
        )
    required_datasets = {"train_bars", "train_features", "test_bars", "test_features"}
    missing_datasets = required_datasets.difference(resolved_dataset_records)
    if missing_datasets:
        raise ValueError(
            "run manifest requires exact train/test bars and feature identities; "
            f"missing {sorted(missing_datasets)}"
        )
    for name in sorted(required_datasets):
        record = resolved_dataset_records[name]
        digest = record.get("sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest.lower())
        ):
            raise ValueError(f"run manifest dataset {name} requires a SHA-256 identity")
    cache_mode = feature_cache_mode or (
        "read_write" if feature_cache_materialized else "memory_only"
    )
    if cache_mode not in {"read_write", "read_only", "memory_only"}:
        raise ValueError("feature cache mode must be read_write, read_only, or memory_only")
    expected_materialized = cache_mode == "read_write"
    if feature_cache_materialized != expected_materialized:
        raise ValueError("feature cache mode and materialized status are inconsistent")
    if not feature_cache_hash:
        raise ValueError("run manifest requires a feature build identity")
    cache_file_required = cache_mode in {"read_write", "read_only"}
    if cache_file_required and (feature_cache_path is None or not feature_cache_path.is_file()):
        raise FileNotFoundError(
            f"feature cache required by {cache_mode} mode is missing: {feature_cache_path}"
        )
    if not cache_file_required and feature_cache_path is not None:
        raise ValueError("memory-only feature builds cannot claim a materialized cache path")
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint required for manifest is missing: {checkpoint_path}")
    if feature_normalization_state_path is None or not feature_normalization_state_path.is_file():
        raise FileNotFoundError(
            "train-fitted feature normalization state required for manifest is missing: "
            f"{feature_normalization_state_path}"
        )
    try:
        normalization_state = json.loads(
            feature_normalization_state_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("feature normalization state is not valid JSON") from exc
    normalization_config = OmegaConf.load(config_path)
    normalization_mode = (
        normalization_state.get("mode") if isinstance(normalization_state, dict) else None
    )
    normalization_window = (
        normalization_state.get("window") if isinstance(normalization_state, dict) else None
    )
    stages = normalization_state.get("stages") if isinstance(normalization_state, dict) else None
    source_fit_required = bool(
        OmegaConf.select(
            normalization_config,
            "features.normalize_d1_technical_on_source",
            default=False,
        )
    )
    if (
        not isinstance(normalization_state, dict)
        or normalization_state.get("schema") != "feature-normalization-v1"
        or normalization_state.get("feature_cache_hash") != feature_cache_hash
        or not isinstance(normalization_state.get("configuration_sha256"), str)
        or not isinstance(stages, dict)
        or not isinstance(stages.get("matrix"), dict)
        or (source_fit_required and not isinstance(stages.get("source:D1"), dict))
    ):
        raise ValueError("feature normalization state does not match the run feature cache")
    if (
        normalization_mode not in {"legacy_masked_window", "frozen_fold"}
        or isinstance(normalization_window, bool)
        or not isinstance(normalization_window, int)
        or normalization_window <= 0
    ):
        raise ValueError("feature normalization state has an invalid fit contract")
    for stage_name, stage_state in stages.items():
        if not isinstance(stage_state, dict):
            raise ValueError(f"feature normalization stage {stage_name!r} is malformed")
        if (
            stage_state.get("mode") != normalization_mode
            or stage_state.get("window") != normalization_window
        ):
            raise ValueError(
                f"feature normalization stage {stage_name!r} differs from the run fit contract"
            )
        columns = stage_state.get("columns")
        if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
            raise ValueError(f"feature normalization stage {stage_name!r} has invalid columns")
        try:
            apply_rolling_zscore_state(pd.DataFrame(columns=columns), stage_state)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"feature normalization stage {stage_name!r} has invalid fit statistics"
            ) from exc
    required_artifacts = {
        "checkpoint",
        "training_log",
        "trade_log",
        "feature_normalization_state",
    }
    missing_artifacts = required_artifacts.difference(artifact_paths)
    if missing_artifacts:
        raise ValueError(
            "run manifest requires checkpoint, training-log, trade-log, and "
            "feature-normalization-state paths; "
            f"missing {sorted(missing_artifacts)}"
        )
    if not stop_candidate_schema:
        raise ValueError("run manifest requires an explicit stop-candidate schema")
    if checkpoint_path is not None and checkpoint_kind not in {"full_resume", "inference_only"}:
        raise ValueError(
            "run manifest with a checkpoint must declare checkpoint_kind full_resume or inference_only"
        )
    if checkpoint_path is None and checkpoint_kind is not None:
        raise ValueError("checkpoint_kind is given without a checkpoint_path")
    if not isinstance(sequence_feature_schema, dict):
        raise ValueError("run manifest requires an explicit sequence feature schema")
    sequence_schema_version = sequence_feature_schema.get("version")
    if sequence_schema_version not in {
        SEQUENCE_FEATURE_SCHEMA_VERSION,
        SEQUENCE_FEATURE_VALIDITY_SCHEMA_VERSION,
    }:
        raise ValueError("run manifest requires a supported sequence feature schema")
    rebuilt_sequence_schema = build_sequence_feature_schema(
        sequence_feature_schema.get("columns", []),
        include_validity_channels=(
            sequence_schema_version == SEQUENCE_FEATURE_VALIDITY_SCHEMA_VERSION
        ),
    )
    if sequence_feature_schema != rebuilt_sequence_schema:
        raise ValueError("run manifest sequence feature schema is internally inconsistent")
    sequence_feature_schema = rebuilt_sequence_schema
    return {
        "manifest_version": 7,
        "repository": str(repository.resolve()),
        "source": _source_state(repository),
        "config": {
            "path": str(config_path.resolve()),
            "sha256": file_sha256(config_path),
        },
        "datasets": resolved_dataset_records,
        "split": dict(split),
        "seed": int(seed),
        "completed_steps": int(completed_steps),
        "action_schema": action_schema,
        "observation_schema": observation_schema,
        "sequence_feature_schema": sequence_feature_schema,
        "stop_candidate_schema": stop_candidate_schema,
        "training_architecture": dict(training_architecture or {}),
        "training_protocol": dict(training_protocol or {}),
        "feature_fit_scope": "train_mask_only",
        "feature_cache": {
            "path": None if feature_cache_path is None else str(feature_cache_path.resolve()),
            "identity": (
                feature_cache_path.name if feature_cache_path is not None else feature_cache_hash
            ),
            "sha256": feature_cache_hash,
            "file_sha256": (
                file_sha256(feature_cache_path) if feature_cache_path is not None else None
            ),
            "mode": cache_mode,
            "materialized": feature_cache_materialized,
        },
        "feature_normalization": {
            "schema": "feature-normalization-v1",
            "path": feature_normalization_state_path.name,
            "sha256": file_sha256(feature_normalization_state_path),
            "feature_cache_hash": feature_cache_hash,
        },
        "checkpoint": {
            "path": None if checkpoint_path is None else str(checkpoint_path.resolve()),
            "sha256": (file_sha256(checkpoint_path) if checkpoint_path is not None else None),
            "kind": checkpoint_kind,
        },
        "execution_protocol": dict(execution_protocol),
        "metrics_protocol": dict(metrics_protocol),
        "runtime": {
            "versions": _runtime_versions(),
            "python_executable": sys.executable,
        },
        "artifact_paths": dict(artifact_paths),
    }


def _validate_named_schema(
    schema: dict[str, Any] | None,
    *,
    label: str,
    coordinate_key: str,
    width_key: str,
    identity_key: str | None = None,
) -> dict[str, Any]:
    """Require a complete named coordinate contract in each training manifest.

    Args:
        schema: Key-value data used for the schema.
        label: Display label.
        coordinate_key: Key of the coordinate field.
        width_key: Key of the width field.
        identity_key: Key of the identity field, or ``None``.

    Returns:
        Validated named schema record.
    """
    if not isinstance(schema, dict):
        raise ValueError(f"run manifest requires an explicit {label} schema")
    if not isinstance(schema.get("version"), str) or not schema["version"]:
        raise ValueError(f"run manifest {label} schema requires a version")
    if identity_key is not None and (
        not isinstance(schema.get(identity_key), str) or not schema[identity_key]
    ):
        raise ValueError(f"run manifest {label} schema requires {identity_key}")
    coordinates = schema.get(coordinate_key)
    width = schema.get(width_key)
    if (
        not isinstance(coordinates, list)
        or not coordinates
        or any(not isinstance(coordinate, str) or not coordinate for coordinate in coordinates)
        or len(coordinates) != len(set(coordinates))
        or type(width) is not int
        or width != len(coordinates)
    ):
        raise ValueError(
            f"run manifest {label} schema requires unique named coordinates matching {width_key}"
        )
    return schema


def write_run_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Atomically write a JSON manifest so interrupted writes are not valid artifacts.

    The whole v7 document is validated first (exact fields and types); then the identity fields
    (manifest version, seed, step count and checkpoint kind, hash and path) are checked by the typed
    run record. A document the registry cannot read is never written.

    Args:
        path: Destination file path.
        manifest: Key-value data used for the manifest.

    Raises:
        ManifestError: If an identity field is missing, inconsistent or out of range.
    """
    validate_run_document(manifest)
    RunManifest.from_document(manifest)
    write_json_atomic(path, manifest, default=None)
