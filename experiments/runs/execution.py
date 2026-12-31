#!/usr/bin/env python3
"""Durable, allocation-bounded launcher for configured experiment run variants.

Does not create or cancel Slurm allocations. Runs in an existing compute-node job.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Any, TextIO

from artifacts.layout import ArtifactLayout
from compute.slurm.worker_resources import (
    WORKER_MEMORY_SAFETY_FACTOR,
    worker_memory_request_bytes,
)
from compute.slurm.worker_resources import (
    available_resources as available_resources,
)
from compute.slurm.worker_resources import (
    cgroup_memory_file as cgroup_memory_file,
)
from compute.slurm.worker_resources import (
    cpu_mask_for_range as cpu_mask_for_range,
)
from compute.slurm.worker_resources import (
    cpu_mask_for_slot as cpu_mask_for_slot,
)
from compute.slurm.worker_resources import (
    expand_slurm_hosts as expand_slurm_hosts,
)
from compute.slurm.worker_resources import (
    gpu_memory_inventory as gpu_memory_inventory,
)
from compute.slurm.worker_resources import (
    plan_worker_capacity as plan_worker_capacity,
)
from compute.slurm.worker_resources import (
    resolve_worker_nodes as resolve_worker_nodes,
)
from compute.slurm.worker_resources import (
    sample_resources as sample_resources,
)
from compute.slurm.worker_resources import (
    worker_command as worker_command,
)
from compute.slurm.worker_resources import (
    worker_node_cpu_ids as worker_node_cpu_ids,
)
from compute.slurm.worker_resources import (
    worker_node_resources as worker_node_resources,
)
from compute.slurm.worker_resources import (
    write_resource_summary as write_resource_summary,
)
from experiments.registry.records import RegistryLayout
from experiments.registry.run_completion import record_run_completion
from experiments.runs.artifact_validation import (
    hash_run_artifacts as hash_run_artifacts,
)
from experiments.runs.artifact_validation import (
    validate_experiment_run_evaluation as validate_experiment_run_evaluation,
)
from experiments.runs.artifact_validation import (
    verify_run_artifacts as verify_run_artifacts,
)
from experiments.runs.checkpoint_lineage import (
    archive_initial_checkpoints as archive_initial_checkpoints,
)
from experiments.runs.checkpoint_lineage import (
    build_initial_checkpoint_map as build_initial_checkpoint_map,
)
from experiments.runs.checkpoint_lineage import (
    choose_resume_checkpoint as choose_resume_checkpoint,
)
from experiments.runs.checkpoint_lineage import (
    latest_resumable_checkpoint as latest_resumable_checkpoint,
)
from experiments.runs.checkpoint_lineage import (
    validate_initial_checkpoints as validate_initial_checkpoints,
)
from experiments.runs.checkpoint_lineage import (
    verify_initial_checkpoint_models as verify_initial_checkpoint_models,
)
from experiments.runs.constants import DEFAULT_VARIANTS, ROOT
from experiments.runs.dag_bridge import DagBridge
from experiments.runs.resume_identity import job_effective_variant
from experiments.runs.runtime_metadata import (
    runtime_metadata as runtime_metadata,
)
from experiments.runs.source_snapshot import (
    action_space_matches_width as action_space_matches_width,
)
from experiments.runs.source_snapshot import (
    cached_sha256_file as cached_sha256_file,
)
from experiments.runs.source_snapshot import (
    experiment_run_data_inputs as experiment_run_data_inputs,
)
from experiments.runs.source_snapshot import (
    experiment_run_source_files as experiment_run_source_files,
)
from experiments.runs.source_snapshot import (
    sha256_file as sha256_file,
)
from experiments.runs.source_snapshot import (
    verify_experiment_run_source_snapshot as verify_experiment_run_source_snapshot,
)
from experiments.runs.source_snapshot import (
    write_experiment_run_source_snapshot as write_experiment_run_source_snapshot,
)
from experiments.runs.state_store import (
    atomic_json as atomic_json,
)
from experiments.runs.state_store import (
    read_manifest as read_manifest,
)
from experiments.runs.state_store import (
    record as record,
)
from experiments.runs.state_store import (
    utc as utc,
)
from experiments.runs.state_store import (
    validate_inputs as validate_inputs,
)
from experiments.tracking.errors import TrackingError
from experiments.tracking.mlflow_adapter import MlflowProjectionClient, project_run
from training.configuration.variant_registry import EffectiveVariant, attempt_key

VARIANT_WORKER_MODULE = "experiments.runs.variant_worker"
RESOURCE_SAMPLER_SCRIPT = ROOT / "compute" / "slurm" / "resources.py"

__all__ = [
    "DEFAULT_VARIANTS",
    "RESOURCE_SAMPLER_SCRIPT",
    "ROOT",
    "VARIANT_WORKER_MODULE",
    "action_space_matches_width",
    "archive_initial_checkpoints",
    "atomic_json",
    "available_resources",
    "build_initial_checkpoint_map",
    "cached_sha256_file",
    "experiment_run_data_inputs",
    "experiment_run_source_files",
    "choose_resume_checkpoint",
    "cpu_mask_for_slot",
    "cpu_mask_for_range",
    "gpu_memory_inventory",
    "expand_slurm_hosts",
    "hash_run_artifacts",
    "latest_resumable_checkpoint",
    "main",
    "normalize_experiment_run_config_overrides",
    "normalize_experiment_run_split",
    "resolve_run_n_envs",
    "load_experiment_run_data_profile",
    "experiment_run_config_override_lines",
    "signal_stop",
    "read_manifest",
    "record",
    "resolve_worker_nodes",
    "runtime_metadata",
    "sample_resources",
    "plan_worker_capacity",
    "project_run",
    "sha256_file",
    "STOP",
    "utc",
    "validate_experiment_run_evaluation",
    "validate_initial_checkpoints",
    "validate_inputs",
    "verify_experiment_run_source_snapshot",
    "verify_initial_checkpoint_models",
    "verify_run_artifacts",
    "worker_command",
    "worker_node_cpu_ids",
    "worker_node_resources",
    "write_experiment_run_source_snapshot",
]

STOP = False
_CACHE_FILE_HASHES: dict[tuple[str, int, int, int], str] = {}
ExperimentRunOverride = (
    bool | int | float | str | list[bool | int | float | str] | dict[str, list[str]]
)


def normalize_experiment_run_config_overrides(value: Any) -> dict[str, ExperimentRunOverride]:
    """Validate and normalize the ``config_overrides`` mapping of an experiment run spec.

    Keys are dotted identifiers. Values must be finite numbers, booleans, strings, or flat lists of those primitives,
    except for the dedicated split, date, timestamp, and digest fields, which have their own format checks.

    Args:
        value: Raw ``config_overrides`` mapping from the run spec, or ``None``.

    Returns:
        Mapping from override key to validated value, sorted by key; empty for ``None``.

    Raises:
        ValueError: When the mapping is not a mapping, a key is invalid, a value has an unsupported type, or a
            dedicated field (dates, timestamps, digests, paths, rounding) fails its format check.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("experiment run config_overrides must be a mapping")
    normalized: dict[str, ExperimentRunOverride] = {}
    for raw_key, raw_value in value.items():
        key = str(raw_key).strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", key):
            raise ValueError(f"invalid experiment run config override key: {raw_key!r}")
        if (
            isinstance(raw_value, (bool, int))
            or isinstance(raw_value, float)
            and math.isfinite(raw_value)
        ):
            normalized[key] = raw_value
        elif isinstance(raw_value, list) and all(
            isinstance(item, (bool, int, str)) or (isinstance(item, float) and math.isfinite(item))
            for item in raw_value
        ):
            normalized[key] = list(raw_value)
        elif key == "execution.approved_no_fill_quote_anchors" and isinstance(raw_value, dict):
            anchors: dict[str, list[str]] = {}
            for symbol, values in raw_value.items():
                if (
                    not isinstance(symbol, str)
                    or not symbol.strip()
                    or not isinstance(values, list)
                ):
                    raise ValueError(f"experiment run {key} must map symbols to timestamp lists")
                timestamps: list[str] = []
                for value in values:
                    if not isinstance(value, str):
                        raise ValueError(f"experiment run {key} timestamps must be strings")
                    try:
                        parsed = dt.datetime.fromisoformat(value)
                    except ValueError:
                        raise ValueError(
                            f"experiment run {key} timestamps must be ISO datetimes"
                        ) from None
                    if parsed.tzinfo is None:
                        raise ValueError(f"experiment run {key} timestamps must include a timezone")
                    timestamps.append(value)
                anchors[symbol] = timestamps
            normalized[key] = anchors
        elif isinstance(raw_value, str) and key in {
            "data.prebuilt_feature_cache_sha256",
            "data.prebuilt_feature_normalization_sha256",
        }:
            if not re.fullmatch(r"[0-9a-f]{64}", raw_value):
                raise ValueError(f"experiment run {key} must be a lowercase SHA-256 digest")
            normalized[key] = raw_value
        elif isinstance(raw_value, str) and key in {
            "data.cache_dir",
            "data.datasets.training.raw_dir",
            "data.datasets.testing.raw_dir",
            "data.prebuilt_feature_cache",
            "data.price_discretization.rounding",
        }:
            relative_path = pathlib.PurePosixPath(raw_value)
            if key != "data.price_discretization.rounding" and (
                not raw_value.strip() or relative_path.is_absolute() or ".." in relative_path.parts
            ):
                raise ValueError(f"experiment run {key} must be a non-empty relative path")
            if key == "data.price_discretization.rounding" and not raw_value.strip():
                raise ValueError(
                    "experiment run data.price_discretization.rounding must not be empty"
                )
            normalized[key] = raw_value
        elif isinstance(raw_value, str) and key in {
            "data.datasets.training.start_date",
            "data.datasets.validation.start_date",
            "data.datasets.testing.start_date",
            "data.split.train_start",
            "data.split.train_end",
            "data.split.test_start",
            "data.split.test_end",
            "data.split.validation_start",
            "data.split.validation_end",
            "evaluation.development_start",
            "evaluation.development_end",
        }:
            try:
                parsed_date = dt.date.fromisoformat(raw_value)
            except ValueError:
                raise ValueError(f"experiment run {key} must use YYYY-MM-DD") from None
            if parsed_date.isoformat() != raw_value:
                raise ValueError(f"experiment run {key} must use YYYY-MM-DD")
            normalized[key] = raw_value
        elif isinstance(raw_value, str) and (
            key == "data.feature_cache_mode"
            and raw_value in {"read_write", "read_only", "memory_only"}
            or key == "env.data_source"
            and raw_value in {"frames", "bundle"}
            or key == "env.reward_mode"
            and raw_value
            in {
                "dsr",
                "rr",
                "pnl",
                "equity_delta_r",
                "equity_log_growth",
                "equity_log_growth_drawdown",
                "survival",
            }
            or key == "env.vector_backend"
            and raw_value in {"subproc", "serial", "sharded_bundle"}
            or key == "env.reset_start_mode"
            and raw_value in {"first_bar", "random_session"}
            or key == "training.episode_mode"
            and raw_value in {"full_split", "risk_terminated"}
            or key == "evaluation.period_role"
            and raw_value in {"development_validation", "final_report_only"}
        ):
            normalized[key] = raw_value
        else:
            raise ValueError(
                f"experiment run config override {key!r} must be a finite number, boolean, "
                "a flat list of primitive values, or supported relative data path/string"
            )
    return dict(sorted(normalized.items()))


def resolve_run_n_envs(
    requested_n_envs: int | None,
    config_overrides: dict[str, ExperimentRunOverride],
) -> int:
    """Resolve the number of vectorized environments used for resource planning.

    The registered ``env.n_envs`` override, when present, must agree with the command-line value.

    Args:
        requested_n_envs: Environment count from the command line, or ``None``.
        config_overrides: Normalized overrides from the registered run spec.

    Returns:
        The positive environment count.

    Raises:
        ValueError: When the registered count is not a positive integer, the command-line value conflicts with it,
            or the resolved count is not positive.
    """
    registered_n_envs = config_overrides.get("env.n_envs")
    if registered_n_envs is not None:
        if isinstance(registered_n_envs, bool) or not isinstance(registered_n_envs, int):
            raise ValueError("registered env.n_envs must be a positive integer")
        if registered_n_envs <= 0:
            raise ValueError("registered env.n_envs must be a positive integer")
        if requested_n_envs is not None and requested_n_envs != registered_n_envs:
            raise ValueError(
                "CLI --n-envs conflicts with registered env.n_envs: "
                f"{requested_n_envs} != {registered_n_envs}"
            )
        return registered_n_envs
    resolved = 8 if requested_n_envs is None else requested_n_envs
    if isinstance(resolved, bool) or resolved <= 0:
        raise ValueError("n_envs must be a positive integer")
    return resolved


def load_experiment_run_data_profile(profile: Any) -> dict[str, ExperimentRunOverride]:
    """Load a reusable data mode from ``config/data_modes`` and normalize its overrides.

    Args:
        profile: Repository-relative YAML path under ``config/data_modes``, or ``None`` for no profile.

    Returns:
        Normalized overrides from the profile; empty when ``profile`` is ``None``.

    Raises:
        ValueError: When the path is not a YAML file under ``config/data_modes`` inside the repository, the file cannot
            be loaded, it does not declare a matching ``data`` mapping, or it contains unsupported settings.
    """
    if profile is None:
        return {}
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("experiment run data_profile must be a relative YAML path")
    profile_path = (ROOT / profile).resolve()
    try:
        relative = profile_path.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError("experiment run data_profile must stay inside the repository") from None
    if relative.parts[:2] != ("config", "data_modes") or profile_path.suffix not in {
        ".yaml",
        ".yml",
    }:
        raise ValueError("experiment run data_profile must be a YAML file under config/data_modes")
    import yaml

    try:
        raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot load experiment run data profile {relative}: {exc}") from exc
    if (
        not isinstance(raw, dict)
        or raw.get("profile") != profile_path.stem
        or not isinstance(raw.get("data"), dict)
    ):
        raise ValueError(f"{relative} must contain a data mapping")

    flattened: dict[str, Any] = {}

    def visit(prefix: str, value: Any) -> None:
        """Flatten a profile value into dotted-key override entries.

        Mappings are recursed into; any other value is recorded under its dotted key.

        Args:
            prefix: Dotted key path of ``value``.
            value: Profile value to flatten.
        """
        if isinstance(value, dict):
            for key, child in value.items():
                visit(f"{prefix}.{key}" if prefix else str(key), child)
        else:
            flattened[prefix] = value

    visit("data", raw["data"])
    allowed = {
        "data.cache_dir",
        "data.datasets.training.raw_dir",
        "data.feature_cache_mode",
        "data.datasets.testing.raw_dir",
        "data.datasets.testing.start_date",
        "data.price_discretization.enabled",
        "data.price_discretization.increment",
        "data.price_discretization.rounding",
    }
    unexpected = set(flattened) - allowed
    if unexpected:
        raise ValueError(f"{relative} contains unsupported data settings: {sorted(unexpected)}")
    return normalize_experiment_run_config_overrides(flattened)


# Validation-section window: null keeps the run to its testing window only.
_OPTIONAL_SPLIT_KEYS = frozenset({"validation_start", "validation_end"})


def normalize_experiment_run_split(value: Any, base_split: Any) -> dict[str, str | None]:
    """Validate the run-specific train and test dates against the base split schema.

    Args:
        value: Split mapping registered by the experiment run specification.
        base_split: Split mapping of the canonical base configuration; its keys define the allowed fields.

    Returns:
        The validated date mapping, ordered chronologically.

    Raises:
        ValueError: When either argument is not a mapping, the field set differs from the base split, a date is not an
            ISO ``YYYY-MM-DD`` string, a window starts after it ends, or the train and test windows overlap.
    """
    if not isinstance(value, dict) or not isinstance(base_split, dict):
        raise ValueError("experiment run split and base split must be mappings")
    if set(value) != set(base_split):
        raise ValueError("experiment run split must use exactly the base configuration fields")

    parsed: dict[str, dt.date] = {}
    normalized: dict[str, str | None] = {}
    for key in base_split:
        raw_date = value[key]
        if raw_date is None and key in _OPTIONAL_SPLIT_KEYS:
            normalized[key] = None
            continue
        if not isinstance(raw_date, str):
            raise ValueError("invalid chronological experiment run split: dates must be ISO text")
        try:
            parsed[key] = dt.date.fromisoformat(raw_date)
        except ValueError:
            raise ValueError(
                "invalid chronological experiment run split: dates must use YYYY-MM-DD"
            ) from None
        if parsed[key].isoformat() != raw_date:
            raise ValueError(
                "invalid chronological experiment run split: dates must use YYYY-MM-DD"
            )
        normalized[key] = raw_date

    for start_key, end_key in (("train_start", "train_end"), ("test_start", "test_end")):
        if start_key in parsed and end_key in parsed and parsed[start_key] > parsed[end_key]:
            raise ValueError("invalid chronological experiment run split: start follows end")
    if (
        "train_end" in parsed
        and "test_start" in parsed
        and parsed["train_end"] >= parsed["test_start"]
    ):
        raise ValueError("invalid chronological experiment run split: windows overlap")
    return normalized


def experiment_run_config_override_lines(values: dict[str, ExperimentRunOverride]) -> str:
    """Serialize validated overrides as newline-separated lines for the isolated trainer process.

    Args:
        values: Validated overrides from ``normalize_experiment_run_config_overrides``.

    Returns:
        The newline-joined override lines.
    """
    lines = []
    for key, value in values.items():
        if isinstance(value, bool):
            rendered = str(value).lower()
        elif isinstance(value, (list, dict)):
            rendered = json.dumps(value, allow_nan=False, separators=(",", ":"))
        else:
            rendered = str(value)
        lines.append(f"{key}={rendered}")
    return "\n".join(lines)


def signal_stop(_sig: int, _frame: object) -> None:
    """Record a termination signal so the scheduler stops admitting new attempts.

    Args:
        _sig: Signal number received; not used.
        _frame: Interrupted stack frame; not used.
    """
    global STOP
    STOP = True


def distribute_worker_slots(total: int, capacities: dict[str, int]) -> dict[str, int]:
    """Spread worker slots across nodes without exceeding any node's resource-derived capacity.

    Args:
        total: Number of worker slots to distribute.
        capacities: Resource-derived worker capacity per node name.

    Returns:
        Slot count per node name, summing to ``total``.

    Raises:
        ValueError: When ``total`` exceeds the sum of the node capacities.
    """
    targets = {node: 0 for node in sorted(capacities)}
    for _ in range(total):
        eligible = [node for node, capacity in capacities.items() if targets[node] < capacity]
        if not eligible:
            raise ValueError("requested worker count exceeds the resource-derived capacity")
        node = min(
            eligible,
            key=lambda candidate: (
                targets[candidate] / capacities[candidate],
                targets[candidate],
                candidate,
            ),
        )
        targets[node] += 1
    return targets


def _parse_execution_args() -> argparse.Namespace:
    """Parse and validate CLI flags for the experiment-run launcher.

    Returns:
        Parsed namespace with ``workers``, ``workers_auto``, ``worker_cpus``, and
        ``worker_cpus_auto`` normalized.

    Raises:
        ValueError: If ``--workers`` or ``--worker-cpus`` is neither ``auto`` nor
            a valid integer literal.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-run-spec", type=pathlib.Path)
    parser.add_argument("--variant-file", type=pathlib.Path)
    parser.add_argument("--seeds")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument(
        "--workers",
        default="1",
        help="concurrent variants; use auto to fill CPU, RAM, and GPU capacity safely",
    )
    parser.add_argument("--n-envs", type=int)
    parser.add_argument(
        "--worker-nodes",
        help="comma-separated nodes inside the current allocation; workers are load-balanced across them",
    )
    parser.add_argument(
        "--worker-cpus",
        default="8",
        help="CPUs per variant worker; use auto to divide each node among its worker slots",
    )
    parser.add_argument("--worker-gpu-type", default="gh200")
    parser.add_argument("--worker-gpus-per-node", type=int, default=1)
    parser.add_argument("--max-workers-per-gpu", type=int, default=9)
    parser.add_argument("--gpu-memory-per-worker-gib", type=float, default=8.0)
    parser.add_argument(
        "--launch-engine",
        choices=("dag", "legacy"),
        default="legacy",
        help="legacy (default): the original flat launch loop; "
        "dag: the task controller schedules, retries and commits every job (opt-in until the GPU end-to-end check passes)",
    )
    parser.add_argument(
        "--dag-max-attempts",
        type=int,
        default=2,
        help="attempts per job under the dag engine, after an interruption",
    )
    parser.add_argument("--data-source", choices=("frames", "bundle"))
    parser.add_argument("--experiment-run-id")
    parser.add_argument(
        "--initial-checkpoints",
        type=pathlib.Path,
        help="lineage map for checkpoints migrated from a prior experiment run",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resume-fingerprint-override-reason",
        help=(
            "explicitly continue an existing experiment run when its current identity fingerprint "
            "differs; the original fingerprint remains the artifact/checkpoint lineage"
        ),
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--fast-reports",
        action="store_true",
        help="Skip per-trade PNGs during training; keep summary plots, metrics, JSON, CSV, and checkpoints",
    )
    parser.add_argument("--test-worker", type=pathlib.Path, help="inject mock worker for CI only")
    args = parser.parse_args()
    args.workers_auto = str(args.workers).lower() == "auto"
    args.worker_cpus_auto = str(args.worker_cpus).lower() == "auto"
    if not args.workers_auto:
        try:
            args.workers = int(args.workers)
        except (TypeError, ValueError):
            raise ValueError("--workers must be a positive integer or 'auto'") from None
    else:
        # Placeholder; the resource-derived count replaces it after input validation.
        args.workers = 1
    if not args.worker_cpus_auto:
        try:
            args.worker_cpus = int(args.worker_cpus)
        except (TypeError, ValueError):
            raise ValueError("--worker-cpus must be a positive integer or 'auto'") from None
    else:
        # Placeholder; the per-node CPU share replaces it after capacity planning.
        args.worker_cpus = 1
    return args


def _resolve_experiment_run_inputs(
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    dict[str, ExperimentRunOverride],
    list[dict[str, Any]],
    list[str] | None,
]:
    """Resolve ``--experiment-run-spec`` or fallback CLI run settings on ``args``.

    Args:
        args: Parsed CLI namespace whose variant, seed, step, data-source, and
            run-ID attributes are populated in place.

    Returns:
        Tuple ``(evaluation, config_overrides, family_selections, selected_variants)``.

    Raises:
        ValueError: If the experiment run spec conflicts with CLI flags, lies outside the
            repository, or fails family/variant/split contract checks.
    """
    import yaml

    evaluation: dict[str, Any] = {"locked_oos_role": "unspecified", "deterministic": False}
    config_overrides: dict[str, ExperimentRunOverride] = {}
    family_selections: list[dict[str, Any]] = []
    selected_variants: list[str] | None = None
    if args.experiment_run_spec:
        if any(
            value is not None
            for value in (
                args.variant_file,
                args.seeds,
                args.timesteps,
                args.data_source,
                args.experiment_run_id,
            )
        ):
            raise ValueError(
                "--experiment-run-spec cannot be combined with experiment run identity overrides"
            )
        args.experiment_run_spec = args.experiment_run_spec.resolve()
        try:
            args.experiment_run_spec.relative_to(ROOT)
        except ValueError:
            raise ValueError("experiment run spec must be stored inside this repository") from None
        spec = yaml.safe_load(args.experiment_run_spec.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("experiment run spec must be a YAML mapping")
        spec_variants = spec.get("variants")
        family_id = spec.get("variant_family")
        family_ids = spec.get("comparison_families")
        if family_id is not None and family_ids is not None:
            raise ValueError("use either variant_family or comparison_families, not both")
        if family_id is not None or family_ids is not None:
            if family_id is not None:
                if not isinstance(family_id, str) or not family_id.strip():
                    raise ValueError("experiment run variant_family must be non-empty text")
                family_ids = [family_id.strip()]
            if (
                not isinstance(family_ids, list)
                or not family_ids
                or any(not isinstance(item, str) or not item.strip() for item in family_ids)
            ):
                raise ValueError("comparison_families must be a nonempty list of family names")
            normalized_family_ids = [str(item).strip() for item in family_ids]
            if len(normalized_family_ids) != len(set(normalized_family_ids)):
                raise ValueError("comparison_families must not contain duplicate names")
            from experiments.variants.catalog import resolve_family

            family_selections = [resolve_family(item) for item in normalized_family_ids]
            selected_variants = list(
                dict.fromkeys(
                    str(arm["variant"]) for family in family_selections for arm in family["entries"]
                )
            )
            if spec_variants is not None and spec_variants != selected_variants:
                raise ValueError(
                    "experiment run variants must match the configured comparison family order"
                )
            if spec.get("variant_file") is not None:
                raise ValueError("comparison families cannot be combined with variant_file")
            args.variant_file = None
        else:
            if not isinstance(spec_variants, list) or not spec_variants:
                raise ValueError("experiment run spec must contain variants or comparison families")
            spec_variant_file = (
                ROOT / str(spec.get("variant_file", "config/experiment_runs/variant_list.txt"))
            ).resolve()
            listed = [
                line.strip()
                for line in spec_variant_file.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            if listed != [str(name) for name in spec_variants]:
                raise ValueError(
                    "experiment run spec variants do not match its authoritative variant file"
                )
            selected_variants = [str(name) for name in spec_variants]
            args.variant_file = spec_variant_file
        evaluation = validate_experiment_run_evaluation(spec.get("evaluation", {}))
        profile_overrides = load_experiment_run_data_profile(spec.get("data_profile"))
        experiment_run_overrides = normalize_experiment_run_config_overrides(
            spec.get("config_overrides", {})
        )
        default_config = yaml.safe_load(
            (ROOT / "config" / "base" / "default.yaml").read_text(encoding="utf-8")
        )
        split = normalize_experiment_run_split(
            spec.get("split"), default_config["data"].get("split")
        )
        split_overrides = {f"data.split.{key}": value for key, value in split.items()}
        for key, value in split_overrides.items():
            if key in experiment_run_overrides and experiment_run_overrides[key] != value:
                raise ValueError(f"experiment run split conflicts with config override: {key}")
        config_overrides = normalize_experiment_run_config_overrides(
            {**profile_overrides, **split_overrides, **experiment_run_overrides}
        )
        args.seeds = " ".join(str(seed) for seed in spec.get("seeds", []))
        args.timesteps = int(spec["timesteps"])
        args.data_source = str(spec.get("data_source", "frames"))
        args.experiment_run_id = str(spec["experiment_run_id"])
    else:
        args.variant_file = args.variant_file or DEFAULT_VARIANTS
        args.seeds = args.seeds or "42 43 44 45 46"
        args.timesteps = args.timesteps or 20_000_000
        args.data_source = args.data_source or "frames"
        args.experiment_run_id = args.experiment_run_id or "core-18x5"
    return evaluation, config_overrides, family_selections, selected_variants


def _print_dry_run_summary(
    args: argparse.Namespace,
    *,
    jobs: list[dict[str, Any]],
    family_selections: list[dict[str, Any]],
    worker_nodes: list[str],
    config_overrides: dict[str, ExperimentRunOverride],
    initial_checkpoints: dict[str, dict[str, Any]],
) -> None:
    """Format and print the resolved ``--dry-run`` experiment run plan.

    Args:
        args: Parsed CLI namespace with resolved schedule options.
        jobs: Planned job specifications for the campaign.
        family_selections: Resolved variant family selections.
        worker_nodes: Target Slurm hostnames, or empty for single-host launch.
        config_overrides: Normalized dotted configuration overrides.
        initial_checkpoints: Validated lineage mapping for migrated checkpoints.
    """
    print(
        json.dumps(
            {
                "experiment_run_id": args.experiment_run_id,
                "output_root": str(
                    ArtifactLayout(ROOT / "outputs").gpu_experiment_run(args.experiment_run_id).root
                ),
                "variant_file": str(args.variant_file) if args.variant_file else None,
                "variant_family": family_selections[0] if len(family_selections) == 1 else None,
                "comparison_families": family_selections,
                "seeds": [int(seed) for seed in args.seeds.replace(",", " ").split()],
                "steps_per_run": args.timesteps,
                "runs": len(jobs),
                "total_timesteps": len(jobs) * args.timesteps,
                "workers": "auto (resolved inside allocation)"
                if args.workers_auto
                else args.workers,
                "n_envs": args.n_envs,
                "worker_nodes": worker_nodes,
                "worker_cpus": (
                    "auto (resolved per node)"
                    if args.worker_cpus_auto and worker_nodes
                    else args.worker_cpus
                    if worker_nodes
                    else None
                ),
                "worker_gpu_type": args.worker_gpu_type if worker_nodes else None,
                "worker_gpus_per_node": (args.worker_gpus_per_node if worker_nodes else None),
                "data_source": args.data_source,
                "config_overrides": config_overrides,
                "fast_reports": args.fast_reports,
                "initial_checkpoints": len(initial_checkpoints),
                "keys": [j["key"] for j in jobs],
            },
            indent=2,
        )
    )


def main(*, tracking_client: MlflowProjectionClient | None = None) -> int:
    """Parse the experiment-run command line, validate the schedule, and run its worker jobs.

    With ``--dry-run``, the resolved plan is printed and the function returns before any worker starts.

    Args:
        tracking_client: Optional caller-provided metadata projection client. The canonical local registry is
            published first; projection failures are logged without changing the run outcome.

    Returns:
        ``1`` when the run was stopped or any job did not succeed; otherwise ``0``.

    Raises:
        ValueError: When command-line or spec values are invalid, including unknown variants, conflicting identity or
            split overrides, unsafe run IDs, invalid worker or GPU counts, or a benchmark request outside its limits.
        RuntimeError: When the run cannot be resumed or started safely, such as an existing run without ``--resume``,
            a fingerprint or source-snapshot mismatch, completed artifacts that changed or are invalid, missing market-data
            inputs, insufficient CPU, RAM, or GPU capacity, or a request outside an existing Slurm allocation.
    """
    import yaml

    args = _parse_execution_args()
    evaluation, config_overrides, family_selections, selected_variants = (
        _resolve_experiment_run_inputs(args)
    )
    args.n_envs = resolve_run_n_envs(args.n_envs, config_overrides)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", args.experiment_run_id):
        raise ValueError("unsafe experiment run id")
    if (
        args.worker_cpus <= 0
        or args.worker_gpus_per_node <= 0
        or args.max_workers_per_gpu <= 0
        or args.gpu_memory_per_worker_gib <= 0
        or not re.fullmatch(r"[A-Za-z0-9]+", args.worker_gpu_type)
    ):
        raise ValueError("worker CPU/GPU count or GPU type is invalid")
    worker_nodes = resolve_worker_nodes(
        args.worker_nodes, dry_run=args.dry_run or bool(args.test_worker)
    )
    if worker_nodes and len(worker_nodes) > args.workers and not args.workers_auto:
        raise ValueError("worker count must be at least the number of worker nodes")
    jobs = validate_inputs(args, selected_variants)
    initial_checkpoints: dict[str, dict[str, Any]] = {}
    if args.initial_checkpoints is not None:
        args.initial_checkpoints = args.initial_checkpoints.resolve()
        try:
            args.initial_checkpoints.relative_to(ROOT.resolve())
        except ValueError:
            raise ValueError(
                "initial checkpoint map must be stored inside this repository"
            ) from None
        initial_checkpoints = validate_initial_checkpoints(
            args.initial_checkpoints, jobs, args.timesteps
        )
    config = yaml.safe_load((ROOT / "config" / "experiments.yaml").read_text())
    known = {str(item["name"]) for item in config["variants"]}
    unknown = {str(j["variant"]) for j in jobs} - known
    if unknown:
        raise ValueError(f"unknown variants: {sorted(unknown)}")
    if args.benchmark and (len(jobs) != 1 or args.timesteps > 100_000):
        raise ValueError("benchmark requires one run and <=100000 training steps")
    if args.dry_run:
        _print_dry_run_summary(
            args,
            jobs=jobs,
            family_selections=family_selections,
            worker_nodes=worker_nodes,
            config_overrides=config_overrides,
            initial_checkpoints=initial_checkpoints,
        )
        return 0
    if not os.getenv("SLURM_JOB_ID") and not args.test_worker:
        raise RuntimeError("must run inside an existing Slurm compute allocation")
    resources = available_resources()
    cpus = resources["cpu_affinity"]
    memory_limit_bytes = int(resources["memory_limit_bytes"])
    if not memory_limit_bytes:
        memory_per_node_mib = os.getenv("SLURM_MEM_PER_NODE", "")
        if memory_per_node_mib.isdigit():
            memory_limit_bytes = int(memory_per_node_mib) * 1024**2
    worker_node_cpu_sets: dict[str, list[int]] = {}
    node_resources: dict[str, dict[str, Any]] = {}
    node_worker_capacity: dict[str, int] = {}
    node_worker_targets: dict[str, int] = {}
    worker_cpus_by_node: dict[str, int] = {}
    worker_cpu_counts_by_node: dict[str, list[int]] = {}
    worker_allocation_plan: dict[str, Any] | None = None
    if worker_nodes:
        queue_root = pathlib.Path(os.environ["EXPERIMENT_RUN_WORKER_QUEUE"])
        allocation_job_id = os.environ["SLURM_JOB_ID"]
        for node in worker_nodes:
            advertised = worker_node_resources(queue_root, allocation_job_id, node)
            worker_node_cpu_sets[node] = list(advertised["cpu_ids"])
            if not int(advertised["memory_limit_bytes"]):
                advertised["memory_limit_bytes"] = memory_limit_bytes
            if (
                not advertised["gpu_memory"]
                and node.split(".", maxsplit=1)[0] == socket.gethostname().split(".", maxsplit=1)[0]
            ):
                advertised["gpu_memory"] = gpu_memory_inventory()
            advertised["gpu_type"] = args.worker_gpu_type
            node_resources[node] = advertised
        worker_allocation_plan = plan_worker_capacity(
            node_resources,
            n_envs=args.n_envs,
            data_source=args.data_source,
            gpus_per_node=args.worker_gpus_per_node,
            max_workers_per_gpu=args.max_workers_per_gpu,
            gpu_memory_per_worker_gib=args.gpu_memory_per_worker_gib,
        )
        node_worker_capacity = {
            node: int(values["workers"]) for node, values in worker_allocation_plan["nodes"].items()
        }
        if not args.worker_cpus_auto:
            for node in worker_nodes:
                cpu_limited = max(
                    0,
                    (len(worker_node_cpu_sets[node]) - 1) // args.worker_cpus,
                )
                node_worker_capacity[node] = min(node_worker_capacity[node], cpu_limited)
                worker_allocation_plan["nodes"][node]["workers"] = node_worker_capacity[node]
        worker_allocation_plan["workers"] = sum(node_worker_capacity.values())
        if args.workers_auto:
            if sum(node_worker_capacity.values()) <= 0:
                raise RuntimeError("the current allocation has no safe experiment worker capacity")
            args.workers = min(len(jobs), sum(node_worker_capacity.values()))
        if args.workers < len(worker_nodes):
            raise ValueError("worker count must be at least the number of worker nodes")
        if args.workers > sum(node_worker_capacity.values()):
            raise RuntimeError(
                f"requested {args.workers} workers, but CPU/RAM/GPU capacity supports at most "
                f"{sum(node_worker_capacity.values())}; use --workers auto to fit the allocation"
            )
        node_worker_targets = distribute_worker_slots(args.workers, node_worker_capacity)
        worker_allocation_plan["workers_selected"] = args.workers
        for node, target in node_worker_targets.items():
            worker_allocation_plan["nodes"][node]["assigned_workers"] = target
        if args.worker_cpus_auto:
            for node, target in node_worker_targets.items():
                if target <= 0:
                    continue
                base, extra = divmod(len(worker_node_cpu_sets[node]) - 1, target)
                worker_cpu_counts_by_node[node] = [
                    base + (1 if index < extra else 0) for index in range(target)
                ]
                worker_cpus_by_node[node] = min(worker_cpu_counts_by_node[node])
        else:
            worker_cpus_by_node = {node: args.worker_cpus for node in worker_nodes}
            worker_cpu_counts_by_node = {
                node: [args.worker_cpus] * target
                for node, target in node_worker_targets.items()
                if target > 0
            }
        for node, target in node_worker_targets.items():
            if target <= 0:
                continue
            needed = sum(worker_cpu_counts_by_node[node]) + 1
            if needed > len(worker_node_cpu_sets[node]):
                raise RuntimeError(
                    f"worker plan needs {needed} CPUs on {node} including the sampler; "
                    f"manager exposes {len(worker_node_cpu_sets[node])}"
                )
        args.worker_cpus = min(worker_cpus_by_node.values()) if worker_cpus_by_node else 1
    else:
        # Local subprocess mode keeps its explicit default; auto requires per-node worker managers in the allocation.
        if args.workers_auto:
            raise ValueError("--workers auto requires --worker-nodes inside a Slurm allocation")
        worker_cpus_by_node = {}
        node_worker_targets = {}

    if not args.workers_auto and not worker_nodes:
        worker_nodes = []
    workers_per_node = max(node_worker_targets.values(), default=args.workers)
    envs_per_cpu = 12 if args.data_source == "bundle" else 2
    if workers_per_node * args.n_envs > cpus * envs_per_cpu:
        raise RuntimeError(f"requested vector environments exceed {envs_per_cpu} per available CPU")
    estimated_per_worker = {4: 12, 8: 19, 16: 35, 32: 67, 64: 132}.get(args.n_envs)
    if args.data_source == "bundle" and args.n_envs == 64:
        estimated_per_worker = 30
    # shortcut: measured 3-worker job RAM peak was 38 GiB (about 8 GiB per added worker), so 8 GiB
    # per worker allows five workers in a 128 GiB job; re-measure from resources.csv before raising.
    if args.data_source == "bundle" and args.n_envs == 16:
        estimated_per_worker = 8
    if estimated_per_worker is None and not args.test_worker:
        raise ValueError("n-envs not benchmarked for memory: choose 4,8,16,32,64")
    if not worker_nodes and memory_limit_bytes and estimated_per_worker and not args.test_worker:
        recommended_bytes = int((workers_per_node * estimated_per_worker * 1.35 + 64) * 1024**3)
        if recommended_bytes > memory_limit_bytes:
            raise RuntimeError(
                f"insufficient cgroup RAM: needs >= {recommended_bytes // 1024**3} GiB"
            )
    experiment_run_artifacts = ArtifactLayout(ROOT / "outputs").gpu_experiment_run(
        args.experiment_run_id
    )
    out = experiment_run_artifacts.root
    experiment_run_artifacts.ensure_controller_directories()
    from artifacts.atomic import lock_file_handle

    lock = experiment_run_artifacts.controller_lock.open("w")
    try:
        lock_file_handle(lock, non_blocking=True)
    except BlockingIOError:
        raise RuntimeError("another controller owns this experiment run") from None
    archived_bootstrap = archive_initial_checkpoints(out, initial_checkpoints)
    manifest_path = experiment_run_artifacts.manifest
    started_time = time.monotonic()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    runtime = runtime_metadata()
    source_files = experiment_run_source_files(ROOT, args.experiment_run_spec)
    if args.initial_checkpoints is not None:
        source_files.append(args.initial_checkpoints)
    source_files = sorted(set(source_files))
    source_hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in source_files}
    raw_config = yaml.safe_load((ROOT / "config" / "base" / "default.yaml").read_text())
    data_config = raw_config["data"]
    for override_key, override_value in config_overrides.items():
        if not override_key.startswith("data."):
            continue
        cursor = data_config
        parts = override_key.split(".")[1:]
        for part in parts[:-1]:
            child = cursor.get(part)
            if not isinstance(child, dict):
                raise ValueError(
                    f"experiment run override {override_key!r} does not match the base data YAML"
                )
            cursor = child
        if parts[-1] not in cursor:
            raise ValueError(
                f"experiment run override {override_key!r} is not declared in the base data YAML"
            )
        cursor[parts[-1]] = override_value
    data_inputs = experiment_run_data_inputs(data_config)
    missing_inputs = [path for path, digest in data_inputs.items() if digest == "MISSING"]
    if missing_inputs and not args.test_worker:
        raise RuntimeError(f"configured market-data inputs missing: {missing_inputs}")
    identity = {
        "comparison_families": family_selections,
        "jobs": [x["key"] for x in jobs],
        "steps": args.timesteps,
        "workers_requested": "auto" if args.workers_auto else args.workers,
        "data_source": args.data_source,
        "workers": args.workers,
        "n_envs": args.n_envs,
        "worker_placement": {
            "mode": "slurm-node-steps" if worker_nodes else "local-subprocesses",
            "node_count": len(worker_nodes) if worker_nodes else 1,
            "gpu_type": args.worker_gpu_type if worker_nodes else "allocation-default",
            "gpus_per_node": args.worker_gpus_per_node if worker_nodes else None,
            "gpu_binding": "least-loaded-map_gpu" if worker_nodes else None,
            "cpus_per_worker": args.worker_cpus if worker_nodes else None,
            "cpus_per_node": worker_cpus_by_node if worker_nodes else None,
            "worker_cpu_counts_by_node": worker_cpu_counts_by_node if worker_nodes else None,
            "worker_allocation_plan": worker_allocation_plan,
            "cpu_binding": "unique-mask-per-worker" if worker_nodes else None,
        },
        "fast_reports": args.fast_reports,
        "evaluation": evaluation,
        "config_overrides": config_overrides,
        "runtime_compatibility": {
            "python": runtime["python"],
            "machine": runtime["machine"],
            "packages": runtime["packages"],
        },
        "git_sha": git_sha,
        "source_hashes": source_hashes,
        "data_inputs": data_inputs,
        "initial_checkpoint_lineage": {
            key: {name: value for name, value in checkpoint.items() if name != "checkpoint_path"}
            for key, checkpoint in initial_checkpoints.items()
        },
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if initial_checkpoints:
        verify_initial_checkpoint_models(archived_bootstrap, initial_checkpoints)
    effective_identity = identity
    fingerprint_override: dict[str, Any] | None = None
    if manifest_path.exists():
        manifest = read_manifest(manifest_path)
        if not args.resume:
            raise RuntimeError("experiment run exists: use --resume")
        if manifest["fingerprint"] != fingerprint:
            reason = (args.resume_fingerprint_override_reason or "").strip()
            if not reason:
                raise RuntimeError("resume fingerprint mismatch")
            if len(reason) < 12:
                raise ValueError(
                    "resume fingerprint override reason must be at least 12 characters"
                )
            canonical_fingerprint = str(manifest.get("fingerprint", ""))
            canonical_identity: dict[str, Any] | None = None
            for item in manifest.get("jobs", []):
                attempts = int(item.get("attempts", 0))
                for attempt in range(attempts, 0, -1):
                    provenance_path = (
                        experiment_run_artifacts.attempt(str(item.get("key", "")), attempt)
                        / "attempt_provenance.json"
                    )
                    try:
                        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    candidate = provenance.get("identity") if isinstance(provenance, dict) else None
                    if (
                        isinstance(provenance, dict)
                        and provenance.get("experiment_run_fingerprint") == canonical_fingerprint
                        and isinstance(candidate, dict)
                        and hashlib.sha256(
                            json.dumps(candidate, sort_keys=True).encode()
                        ).hexdigest()
                        == canonical_fingerprint
                    ):
                        canonical_identity = candidate
                        break
                if canonical_identity is not None:
                    break
            if canonical_identity is None:
                raise RuntimeError(
                    "cannot override resume fingerprint: no attempt contains the original "
                    "fingerprint identity"
                )
            if manifest.get("initial_checkpoint_lineage", {}) != canonical_identity.get(
                "initial_checkpoint_lineage", {}
            ):
                raise RuntimeError(
                    "cannot override resume fingerprint: original checkpoint lineage does "
                    "not match the experiment run manifest"
                )
            required_matches = {
                "jobs": [job["key"] for job in jobs],
                "steps": args.timesteps,
                "data_source": args.data_source,
                "n_envs": args.n_envs,
                "fast_reports": args.fast_reports,
                "evaluation": evaluation,
            }
            changed_required = [
                name
                for name, value in required_matches.items()
                if canonical_identity.get(name) != value
            ]
            if changed_required:
                raise RuntimeError(
                    "resume fingerprint override rejected; continuation-critical identity "
                    f"changed: {', '.join(changed_required)}"
                )
            effective_identity = identity
            identity = canonical_identity
            fingerprint_override = {
                "reason": reason,
                "canonical_fingerprint": canonical_fingerprint,
                "effective_fingerprint": fingerprint,
                "effective_identity": effective_identity,
                "continuation_critical_fields_verified": sorted(required_matches),
                "canonical_checkpoint_lineage_sha256": hashlib.sha256(
                    json.dumps(
                        canonical_identity.get("initial_checkpoint_lineage", {}), sort_keys=True
                    ).encode()
                ).hexdigest(),
                "effective_checkpoint_lineage_sha256": hashlib.sha256(
                    json.dumps(
                        effective_identity.get("initial_checkpoint_lineage", {}), sort_keys=True
                    ).encode()
                ).hexdigest(),
                "training_evidence_status": "exploratory_after_fingerprint_override",
                "recorded_at": utc(),
            }
            fingerprint = canonical_fingerprint
        if manifest.get("initial_checkpoint_lineage", {}) != identity["initial_checkpoint_lineage"]:
            raise RuntimeError("resume initial checkpoint lineage mismatch")
        snapshot_record = manifest.get("source_snapshot")
        if snapshot_record is not None:
            if not isinstance(snapshot_record, dict) or not isinstance(
                snapshot_record.get("path"), str
            ):
                raise RuntimeError("experiment run source snapshot record is invalid")
            snapshot_path = experiment_run_artifacts.resolve_recorded_path(snapshot_record["path"])
            if snapshot_path.parent != out.resolve():
                raise RuntimeError(
                    "experiment run source snapshot path escapes experiment run directory"
                )
            snapshot_valid, snapshot_reason = verify_experiment_run_source_snapshot(
                snapshot_path, snapshot_record
            )
            if not snapshot_valid:
                raise RuntimeError(f"experiment run source snapshot invalid: {snapshot_reason}")
        if manifest.get("data_source", "frames") != args.data_source:
            raise RuntimeError("resume data-source mismatch")
        if manifest.get("n_envs") != args.n_envs:
            raise RuntimeError("resume n-envs mismatch")
        if fingerprint_override is not None:
            manifest.setdefault("resume_fingerprint_overrides", []).append(
                {
                    key: value
                    for key, value in fingerprint_override.items()
                    if key != "effective_identity"
                }
            )
            override_path = experiment_run_artifacts.report(
                f"resume_fingerprint_override_{fingerprint_override['effective_fingerprint']}.json"
            )
            atomic_json(override_path, fingerprint_override)
            record(
                experiment_run_artifacts.report("resume_fingerprint_overrides.jsonl"),
                {
                    key: value
                    for key, value in fingerprint_override.items()
                    if key != "effective_identity"
                },
            )
        manifest.pop("stopping", None)
        jobs = manifest["jobs"]
        for item in jobs:
            if (
                item["status"] == "succeeded"
                and not experiment_run_artifacts.completion_marker(item["key"]).is_file()
            ):
                raise RuntimeError(f"completed marker missing for {item['key']}")
            if item["status"] == "succeeded":
                attempt_out = experiment_run_artifacts.attempt(item["key"], int(item["attempts"]))
                verified, reason = verify_run_artifacts(
                    attempt_out,
                    item["key"],
                    args.timesteps,
                    expected_fingerprint=fingerprint,
                    expected_attempt=int(item["attempts"]),
                )
                if not verified:
                    raise RuntimeError(f"completed artifacts invalid for {item['key']}: {reason}")
                if not args.test_worker and item.get("artifact_hashes") != hash_run_artifacts(
                    attempt_out
                ):
                    raise RuntimeError(f"completed artifacts changed for {item['key']}")
            if item["status"] == "running":
                item.update(
                    status="interrupted",
                    failure_reason="controller ended while the worker was active",
                    interrupted_at=utc(),
                )
            if item["status"] == "interrupted":
                item["resume_from_attempt"] = int(item["attempts"])
                item["status"] = "pending"
    else:
        source_snapshot = write_experiment_run_source_snapshot(
            ROOT,
            source_files,
            experiment_run_artifacts.source_snapshot,
            git_sha=git_sha,
            expected_source_hashes=source_hashes,
        )
        manifest = {
            "experiment_run_id": args.experiment_run_id,
            "created": utc(),
            "hostname": socket.gethostname(),
            "job_id": os.getenv("SLURM_JOB_ID", "test"),
            "git_sha": git_sha,
            "source_hashes": source_hashes,
            "source_snapshot": source_snapshot,
            "data_inputs": data_inputs,
            "runtime": runtime,
            "fingerprint": fingerprint,
            "timesteps": args.timesteps,
            "n_envs": args.n_envs,
            "data_source": args.data_source,
            "fast_reports": args.fast_reports,
            "workers": args.workers,
            "worker_nodes": worker_nodes,
            "worker_cpus": args.worker_cpus if worker_nodes else None,
            "worker_cpus_by_node": worker_cpus_by_node if worker_nodes else None,
            "worker_cpu_counts_by_node": worker_cpu_counts_by_node if worker_nodes else None,
            "workers_requested": "auto" if args.workers_auto else args.workers,
            "worker_allocation_plan": worker_allocation_plan,
            "worker_gpu_type": args.worker_gpu_type if worker_nodes else None,
            "worker_gpus_per_node": args.worker_gpus_per_node if worker_nodes else None,
            "gpu_binding": "least-loaded-map_gpu" if worker_nodes else None,
            "evaluation": evaluation,
            "config_overrides": config_overrides,
            "variant_family": family_selections[0] if len(family_selections) == 1 else None,
            "comparison_families": family_selections,
            "initial_checkpoint_lineage": identity["initial_checkpoint_lineage"],
            "jobs": jobs,
            "resources": available_resources(),
        }
        atomic_json(manifest_path, manifest)
    events = experiment_run_artifacts.queue
    scheduler = experiment_run_artifacts.log("scheduler.jsonl")
    running: dict[str, tuple[subprocess.Popen[bytes], TextIO, dict[str, Any]]] = {}
    registry_variants: dict[str, EffectiveVariant] = {}
    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    print(
        f"experiment run={args.experiment_run_id} runs={len(jobs)} workers={args.workers} "
        f"host={socket.gethostname()}",
        flush=True,
    )
    if worker_allocation_plan is not None:
        print(
            "worker resource plan=" + json.dumps(worker_allocation_plan, sort_keys=True),
            flush=True,
        )

    def snapshot() -> None:
        """Persist the current run manifest and aggregate job-state counts."""
        atomic_json(manifest_path, manifest)
        atomic_json(
            experiment_run_artifacts.report("experiment_run_status.json"),
            {
                "timestamp": utc(),
                "statuses": {
                    state: sum(j["status"] == state for j in jobs)
                    for state in ("pending", "running", "succeeded", "failed", "interrupted")
                },
            },
        )

    resource_samplers: list[tuple[subprocess.Popen[bytes], TextIO]] = []
    if worker_nodes:
        for node in worker_nodes:
            sampler_log = experiment_run_artifacts.log(f"resource_sampler_{node}.log").open(
                "a", encoding="utf-8"
            )
            sampler_cpu_mask, sampler_cpu_ids = cpu_mask_for_slot(
                worker_node_cpu_sets[node],
                sum(worker_cpu_counts_by_node[node]),
                1,
            )
            sampler_cmd = worker_command(
                [
                    sys.executable,
                    str(RESOURCE_SAMPLER_SCRIPT),
                    "--experiment-run",
                    str(manifest_path),
                    "--out",
                    str(experiment_run_artifacts.log(f"resources_{node}.csv")),
                ],
                node=node,
                gpu_type=args.worker_gpu_type,
                cpus=1,
                gpu_count=0,
                cpu_mask=sampler_cpu_mask,
                expected_cpu_ids=sampler_cpu_ids,
                step_cpus=cpus,
            )
            sampler_env = dict(os.environ)
            sampler_env.pop("CUDA_VISIBLE_DEVICES", None)
            sampler_proc = subprocess.Popen(
                sampler_cmd,
                cwd=ROOT,
                env=sampler_env,
                stdout=sampler_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            resource_samplers.append((sampler_proc, sampler_log))

    def start(job: dict[str, Any]) -> None:
        """Launch one attempt for a job on the least-loaded eligible worker node, or as a local subprocess when no worker nodes are configured.

        Args:
            job: Job mapping to launch.

        Raises:
            RuntimeError: When worker nodes are configured but none has an available resource slot.
        """
        key = job["key"]
        job["attempts"] += 1
        attempt = job["attempts"]
        for field in ("artifact_error", "artifact_hashes", "failure_reason"):
            job.pop(field, None)
        logpath = experiment_run_artifacts.worker_log(key, attempt)
        run_out = experiment_run_artifacts.attempt(key, attempt)
        run_out.mkdir(parents=True, exist_ok=True)
        resume_from_attempt = job.pop("resume_from_attempt", None)
        effective, identity_reason = job_effective_variant(
            job["variant"],
            int(job["seed"]),
            steps=args.timesteps,
            config_overrides=experiment_run_config_override_lines(config_overrides).splitlines(),
            vae_path=os.getenv("VAE_PATH") or None,
        )
        run_identity = effective.run_identity(int(job["seed"])) if effective else None
        resume_id = run_identity.resume_id if run_identity is not None else None
        if effective is not None:
            registry_variants[key] = effective
        job["resume_id"] = resume_id
        job["resume_identity_reason"] = identity_reason
        resume_checkpoint, resume_origin = choose_resume_checkpoint(
            out,
            key,
            int(resume_from_attempt) if resume_from_attempt else None,
            fingerprint,
            archived_bootstrap,
            resume_id=resume_id,
        )
        bootstrap_lineage = initial_checkpoints.get(key)
        resume_checkpoint_hash = sha256_file(resume_checkpoint) if resume_checkpoint else None
        worker_node = None
        worker_cpu_mask = None
        worker_cpu_ids: list[int] = []
        if worker_nodes:
            node_load = {
                node: sum(
                    1
                    for running_job in running.values()
                    if running_job[2].get("worker_node") == node
                )
                for node in worker_nodes
            }
            eligible_nodes = [
                node for node in worker_nodes if node_load[node] < node_worker_targets[node]
            ]
            if not eligible_nodes:
                raise RuntimeError("worker scheduler has no node with an available resource slot")
            worker_node = min(
                eligible_nodes,
                key=lambda node: (
                    node_load[node] / node_worker_targets[node],
                    node_load[node],
                    node,
                ),
            )
            worker_cpu_count = worker_cpu_counts_by_node[worker_node][node_load[worker_node]]
            cpu_start = sum(worker_cpu_counts_by_node[worker_node][: node_load[worker_node]])
            worker_cpu_mask, worker_cpu_ids = cpu_mask_for_range(
                worker_node_cpu_sets[worker_node], cpu_start, worker_cpu_count
            )
            job["worker_node"] = worker_node
            job["worker_cpu_mask"] = worker_cpu_mask
            job["worker_cpu_ids"] = worker_cpu_ids
            gpu_load = {
                gpu_id: sum(
                    1
                    for running_job in running.values()
                    if running_job[2].get("worker_node") == worker_node
                    and running_job[2].get("worker_gpu_id") == gpu_id
                )
                for gpu_id in range(args.worker_gpus_per_node)
            }
            worker_gpu_id = min(gpu_load, key=lambda gpu_id: (gpu_load[gpu_id], gpu_id))
            job["worker_gpu_id"] = worker_gpu_id
            job["remote_pid_file"] = str(run_out / "worker_process.json")
        atomic_json(
            run_out / "attempt_provenance.json",
            {
                "experiment_run_id": args.experiment_run_id,
                "experiment_run_fingerprint": fingerprint,
                "run_key": key,
                "variant": job["variant"],
                "seed": job["seed"],
                "attempt": attempt,
                "requested_timesteps": args.timesteps,
                "n_envs": args.n_envs,
                "data_source": args.data_source,
                "fast_reports": args.fast_reports,
                "evaluation": evaluation,
                "oos_selection_allowed": bool(evaluation.get("selection_allowed", False)),
                "identity": identity,
                "started": utc(),
                "hostname": socket.gethostname(),
                "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "worker_node": worker_node,
                "worker_gpu_id": job.get("worker_gpu_id"),
                "resume_from_attempt": resume_from_attempt,
                "resume_id": resume_id,
                "resume_identity_reason": identity_reason,
                "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
                "resume_checkpoint_sha256": resume_checkpoint_hash,
                "resume_origin": resume_origin,
                "initial_checkpoint_lineage": bootstrap_lineage,
                "resume_without_checkpoint_reason": (
                    "no intact checkpoint in the previous interrupted attempt"
                    if resume_from_attempt and resume_origin is None and resume_checkpoint is None
                    else None
                ),
            },
        )
        cmd = (
            [str(args.test_worker), key]
            if args.test_worker
            else [sys.executable, "-m", VARIANT_WORKER_MODULE]
        )
        if worker_nodes:
            cmd = worker_command(
                cmd,
                node=worker_node,
                gpu_type=args.worker_gpu_type,
                cpus=args.worker_cpus,
                gpu_count=1 if args.worker_gpus_per_node else 0,
                gpu_id=int(job["worker_gpu_id"]),
                available_gpu_count=args.worker_gpus_per_node,
                cpu_mask=worker_cpu_mask,
                expected_cpu_ids=worker_cpu_ids,
                step_cpus=cpus,
            )
        env = dict(
            os.environ,
            VARIANT=job["variant"],
            SEED=str(job["seed"]),
            STEPS=str(args.timesteps),
            OUT_DIR=str(run_out),
            LOG_DIR=str(experiment_run_artifacts.worker_logs),
            QUANT_RL_MAX_N_ENVS=str(args.n_envs),
            QUANT_RL_DATA_SOURCE=args.data_source,
            QUANT_RL_FAST_REPORTS="1" if args.fast_reports else "0",
            QUANT_RL_ALLOW_OOS_SELECTION=(
                "1" if evaluation.get("selection_allowed", False) else "0"
            ),
            QUANT_RL_EVALUATION_DETERMINISTIC=(
                "true" if evaluation.get("deterministic", False) else "false"
            ),
            QUANT_RL_CONFIG_OVERRIDES=experiment_run_config_override_lines(config_overrides),
            GPU_ID="0",
            PYTHONUNBUFFERED="1",
        )
        if worker_node is not None:
            # Slurm assigns this step's GPU; it is logical device zero in the worker.
            env.pop("CUDA_VISIBLE_DEVICES", None)
            env["EXPERIMENT_RUN_WORKER_PID_FILE"] = str(run_out / "worker_process.json")
            # R2b: export the planner's RAM estimate so the worker shim can admit it (see
            # compute.slurm.worker_resources.worker_memory_request_bytes).
            env["EXPERIMENT_RUN_WORKER_MEMORY_BYTES"] = str(
                worker_memory_request_bytes(
                    args.n_envs, args.data_source, WORKER_MEMORY_SAFETY_FACTOR
                )
            )
        env.pop("RESUME_CHECKPOINT", None)
        if resume_checkpoint is not None:
            env["RESUME_CHECKPOINT"] = str(resume_checkpoint)
        handle = logpath.open("a", encoding="utf-8")
        handle.write(
            f"{utc()} START key={key} attempt={attempt} "
            f"host={worker_node or socket.gethostname()} controller={socket.gethostname()} "
            f"slurm={os.getenv('SLURM_JOB_ID')} git={git_sha} "
            f"resume={resume_checkpoint or 'none'} cmd={cmd}\n"
        )
        handle.flush()
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
        )
        job.update(status="running", pid=proc.pid, started=utc(), log=str(logpath))
        running[key] = (proc, handle, job)
        record(
            events,
            {
                "event": "start",
                "key": key,
                "attempt": attempt,
                "pid": proc.pid,
                "worker_node": worker_node,
                "worker_cpu_mask": worker_cpu_mask,
                "worker_cpu_ids": worker_cpu_ids,
                "log": str(logpath),
                "attempt_output": str(run_out),
            },
        )
        record(scheduler, {"action": "start", "key": key, "attempt": attempt})
        snapshot()

    dag_bridge: DagBridge | None = None
    if args.launch_engine == "dag":
        dag_bridge = DagBridge(
            out / "dag_controller",
            {job["key"]: job for job in jobs},
            start,
            running,
            workers=args.workers,
            max_attempts=args.dag_max_attempts,
            expected_wall_seconds=int(args.timesteps) if args.timesteps else 3600,
        )
        dag_bridge.open()
    base_config = (
        yaml.safe_load((ROOT / "config" / "base" / "default.yaml").read_text(encoding="utf-8"))
        or {}
    )
    resources_cfg = dict(base_config.get("resources") or {})
    resource_sampling = bool(resources_cfg.get("enabled", True))
    resource_interval = float(resources_cfg.get("sample_interval_seconds", 30))
    resource_started = time.monotonic()
    last_sample = 0.0
    stop_sent = False
    stop_deadline: float | None = None

    def work_remaining() -> bool:
        """Return whether any job is still running or waiting to start.

        Returns:
            True while a job is running or waiting to start.
        """
        if dag_bridge is not None:
            return not dag_bridge.finished()
        return any(j["status"] == "pending" for j in jobs)

    while running or (not STOP and work_remaining()):
        if STOP and not stop_sent:
            manifest["stopping"] = True
            snapshot()
            stop_deadline = time.monotonic() + 60
            for proc, _, _ in running.values():
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
            stop_sent = True
        if STOP and stop_deadline is not None and time.monotonic() >= stop_deadline:
            for proc, _, _ in running.values():
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
            stop_deadline = None
        while dag_bridge is None and not STOP and len(running) < args.workers:
            next_job = next((j for j in jobs if j["status"] == "pending"), None)
            if next_job is None:
                break
            start(next_job)
        for key, (proc, handle, job) in list(running.items()):
            ret = proc.poll()
            if ret is None:
                continue
            handle.write(f"{utc()} END key={key} exit={ret}\n")
            handle.close()
            attempt_out = experiment_run_artifacts.attempt(key, int(job["attempts"]))
            verified, reason = (
                (True, "")
                if args.test_worker
                else verify_run_artifacts(
                    attempt_out,
                    key,
                    args.timesteps,
                    expected_fingerprint=fingerprint,
                    expected_attempt=int(job["attempts"]),
                )
            )
            success = ret == 0 and verified
            gate_failure = not verified and "training risk-survival gate failed" in reason
            interrupted = STOP and not success and not gate_failure
            artifact_hashes = hash_run_artifacts(attempt_out)
            failure_reason = None
            if not success:
                reasons = []
                if ret != 0:
                    reasons.append(f"worker exited with code {ret}")
                if not verified and reason:
                    reasons.append(reason)
                failure_reason = "; ".join(reasons) or "experiment run acceptance failed"
            job.update(
                status=("succeeded" if success else "interrupted" if interrupted else "failed"),
                exit_code=ret,
                ended=utc(),
                artifact_error=reason if ret == 0 else "",
                artifact_hashes=artifact_hashes,
            )
            effective_variant = registry_variants.get(key)
            if effective_variant is not None:
                try:
                    publication = record_run_completion(
                        out / "registry",
                        effective=effective_variant,
                        identity=effective_variant.run_identity(int(job["seed"])),
                        attempt_number=int(job["attempts"]),
                        engineering_status=str(job["status"]),
                        config_bytes=json.dumps(
                            {
                                "experiment_run_fingerprint": fingerprint,
                                "experiment_run_identity": identity,
                                "job": {"key": key, "variant": job["variant"], "seed": job["seed"]},
                            },
                            sort_keys=True,
                        ).encode("utf-8"),
                        failure_reason=failure_reason,
                    )
                except (OSError, ValueError) as exc:
                    job["registry_error"] = str(exc)
                    record(
                        events,
                        {
                            "event": "registry_publish_failed",
                            "key": key,
                            "attempt": job["attempts"],
                            "reason": str(exc),
                        },
                    )
                else:
                    if tracking_client is not None:
                        attempt_id = attempt_key(
                            effective_variant.run_identity(int(job["seed"])),
                            int(job["attempts"]),
                        )
                        try:
                            project_run(
                                tracking_client,
                                RegistryLayout(out / "registry"),
                                publication.digest(),
                                attempt_id,
                            )
                        except (TrackingError, OSError, ValueError) as exc:
                            tracking_error = f"{type(exc).__name__}: {exc}"
                            job["tracking_error"] = tracking_error
                            try:
                                record(
                                    events,
                                    {
                                        "event": "tracking_projection_failed",
                                        "key": key,
                                        "attempt": job["attempts"],
                                        "reason": tracking_error,
                                    },
                                )
                            except OSError as log_error:
                                print(
                                    "WARNING: tracking projection failed and its event could not be recorded: "
                                    f"{log_error}",
                                    flush=True,
                                )
            if success:
                experiment_run_artifacts.completion_marker(key).touch()
                if dag_bridge is not None:
                    try:
                        dag_bridge.complete(key, attempt_out)
                    except (OSError, ValueError, KeyError) as exc:
                        job["commit_error"] = str(exc)
                        record(
                            events,
                            {
                                "event": "commit_failed",
                                "key": key,
                                "attempt": job["attempts"],
                                "reason": str(exc),
                            },
                        )
            else:
                job["failure_reason"] = failure_reason
                record(
                    experiment_run_artifacts.failure_logs / "summary.jsonl",
                    {
                        "key": key,
                        "attempt": job["attempts"],
                        "exit_code": ret,
                        "reason": failure_reason,
                        "artifact_error": reason,
                        "artifact_hashes": artifact_hashes,
                        "log": job["log"],
                    },
                )
            record(
                events,
                {
                    "event": job["status"],
                    "key": key,
                    "attempt": job["attempts"],
                    "exit_code": ret,
                    "reason": "allocation boundary" if interrupted else failure_reason,
                },
            )
            del running[key]
            snapshot()
        if (
            resource_sampling
            and not worker_nodes
            and time.monotonic() - last_sample >= resource_interval
        ):
            sample_resources(
                experiment_run_artifacts.log("resources.csv"),
                started_monotonic=resource_started,
            )
            last_sample = time.monotonic()
        if dag_bridge is not None and not STOP:
            dag_bridge.step()
        if running:
            time.sleep(1)
    if dag_bridge is not None:
        dag_bridge.close()
    snapshot()
    for sampler_proc, sampler_log_handle in resource_samplers:
        try:
            sampler_proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(sampler_proc.pid, signal.SIGTERM)
            try:
                sampler_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(sampler_proc.pid, signal.SIGKILL)
                sampler_proc.wait()
        sampler_log_handle.close()
    resources_csv = experiment_run_artifacts.log("resources.csv")
    if resource_sampling and resources_csv.is_file():
        write_resource_summary(resources_csv)
    if args.benchmark:
        elapsed = max(time.monotonic() - started_time, 0.001)
        with experiment_run_artifacts.report("benchmarks.csv").open(
            "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow(
                [
                    utc(),
                    args.workers,
                    args.n_envs,
                    args.timesteps,
                    elapsed,
                    round(args.timesteps / elapsed, 2),
                    os.getenv("SLURM_JOB_ID", ""),
                ]
            )
    try:
        summary_script = pathlib.Path(__file__).resolve().with_name("reporting.py")
        summary_result = subprocess.run(
            [sys.executable, str(summary_script), "--experiment-run-dir", str(out)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if summary_result.returncode == 0:
            print(summary_result.stdout.rstrip(), flush=True)
        else:
            print(
                "WARNING: experiment run results summary generation failed: "
                f"{summary_result.stderr.strip() or summary_result.stdout.strip()}",
                flush=True,
            )
    except OSError as exc:
        print(f"WARNING: experiment run results summary could not start: {exc}", flush=True)
    return 1 if STOP or any(j["status"] != "succeeded" for j in jobs) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
