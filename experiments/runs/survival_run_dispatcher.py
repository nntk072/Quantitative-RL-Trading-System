"""Confirmatory fit planning and durable work-unit state for survival runs.

This module coordinates registered work only. It never changes training
semantics, chooses a model, resumes a checkpoint, or authorizes a run.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import yaml
from omegaconf import OmegaConf

from artifacts.atomic import write_json_atomic
from artifacts.checkpoint_resume import build_checkpoint_identity
from artifacts.identity import file_sha256
from compute.slurm.worker_resources import available_resources, gpu_memory_inventory
from configuration import load_config
from experiments.runs.run_admission import validate_admission_receipt
from training.artifacts.walk_forward import fold_identity_sha256
from training.configuration.research_protocol import EXPECTED_SEEDS, load_research_protocol

ROOT = Path(__file__).resolve().parents[2]
PLAN_SCHEMA_VERSION = "plan2-survival-dispatch-v2"
CAMPAIGN_SCHEMA_VERSION = "plan2-survival-campaign-v1"
ARMS = ("q0_control", "q0_canonical", "representation_b", "representation_c")
TRANSITIONS_PER_FIT = 3_211_264
DATA_GATE_PATH = Path(
    "logs/agents/architect/20261203_plan2_config_audit/plan2_pre_h07_data_gate_audit.json"
)
CAPACITY_LOCK_PATH = Path(
    "logs/agents/architect/20261203_plan2_config_audit/h05_scope_capacity_20261204.json"
)
FINAL_ADMISSION_GATES = {
    "quote_bundle_preflight": "PASS",
    "h04_exact_config_capacity": "PASS",
    "h05_full_matrix_budget": "PASS",
    "h06_diagnostics": (
        "PASS_DIAGNOSTIC_ONLY_FIXED_CONTROL",
        "SKIPPED_FIXED_CONTROL_PREAPPROVED",
    ),
    "matched_cpu_baselines": "PASS",
    "cuda_checkpoint_parity": "PASS",
    "post_freeze_readiness": "PASS",
    "clean_plan_dry_run": "PASS",
}


def _sha256(path: Path) -> str:
    """Hash a file using bounded memory via ``artifacts.identity.file_sha256``.

    Args:
        path: File path read or updated by this operation.

    Returns:
        The resulting text value.
    """
    return file_sha256(path)


def _canonical_sha256(value: Any) -> str:
    """Hash a stable JSON representation of a value.

    Args:
        value: Mapping value checked while validating the state record.

    Returns:
        The resulting text value.
    """
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _source_identity(root: Path) -> dict[str, Any]:
    """Return the checked-out commit and every dirty path for a plan gate.

    Args:
        root: Repository root used to resolve registered files.

    Returns:
        The validated metadata required by the caller.
    """
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.STDOUT
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.STDOUT
    )
    dirty_files = [line[3:] for line in status.splitlines() if len(line) > 3]
    return {"commit": commit, "dirty": bool(dirty_files), "dirty_files": dirty_files}


def _arm_config_paths(root: Path, arm_configs: dict[str, Path] | None = None) -> dict[str, Path]:
    """Resolve the registered arm configurations.

    Args:
        root: Repository root used to resolve registered files.
        arm_configs: Optional explicit ``{arm: config_path}`` mapping overriding the
            default Plan 2 protocol arms.

    Returns:
        Mapping from arm name to resolved configuration path.
    """
    if arm_configs is not None:
        return {
            arm: (root / path if not Path(path).is_absolute() else Path(path))
            for arm, path in arm_configs.items()
        }
    protocol = load_research_protocol(root / "config/research/prospective_research_protocol.yaml")
    policy = protocol["policy"]
    return {
        "q0_control": root / policy["control_config"],
        "q0_canonical": root / policy["canonical_survival_config"],
        "representation_b": root / policy["gate_ii_ablation_configs"]["B"],
        "representation_c": root / policy["gate_ii_ablation_configs"]["C"],
    }


def _data_identities(
    root: Path,
    data_gate_path: Path | None = None,
    arms: tuple[str, ...] | None = None,
) -> dict[str, dict[str, str]]:
    """Load and validate the registered quote and representation bundles.

    Args:
        root: Repository root used to resolve registered files.
        data_gate_path: Optional path to the data gate admission audit; defaults to ``DATA_GATE_PATH``.
        arms: Optional tuple of arm names to resolve; defaults to ``ARMS``.

    Returns:
        Per-arm identity metadata for the quote and representation bundles, checked against the admission audit.

    Raises:
        ValueError: When the quote/bundle gate file is missing, not verified, when the B/C history
            contract is violated, when a bundle manifest is missing, or when its hash differs from the audit record.
    """
    path = root / (data_gate_path or DATA_GATE_PATH)
    try:
        audit = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Plan 2 quote/bundle gate is unavailable: {path}") from exc
    if not str(audit.get("status", "")).startswith(
        "QUOTE_BUNDLE_AND_PAIRED_CONFIG_CONTRACTS_VERIFIED"
    ):
        raise ValueError("Plan 2 quote and B/C bundle gates are not verified")
    bundles = audit.get("representation_gate", {}).get("bundles", {})
    target_arms = tuple(arms or ARMS)
    if all(arm in bundles for arm in target_arms):
        bundle_for_arm = {arm: bundles[arm] for arm in target_arms}
    else:
        if (
            bundles.get("B", {}).get("completed_htf_history_enabled") is not False
            or bundles.get("C", {}).get("completed_htf_history_enabled") is not True
            or audit.get("representation_gate", {}).get("B_C_differ_only_in_history_toggle")
            is not True
        ):
            raise ValueError("Plan 2 representation B/C history contract is invalid")
        c_bundle = bundles["C"]
        plan2_map = {
            "q0_control": c_bundle,
            "q0_canonical": c_bundle,
            "representation_b": bundles["B"],
            "representation_c": c_bundle,
        }
        bundle_for_arm = {arm: plan2_map[arm] for arm in target_arms}
    identities: dict[str, dict[str, str]] = {}
    for arm, record in bundle_for_arm.items():
        bundle = Path(record["path"]).expanduser()
        if not bundle.is_absolute():
            bundle = root / bundle
        manifest = bundle / "manifest.json"
        if not manifest.is_file():
            raise ValueError(f"Plan 2 {arm} bundle manifest is missing: {manifest}")
        digest = _sha256(manifest)
        if digest != record.get("manifest_sha256"):
            raise ValueError(f"Plan 2 {arm} bundle manifest hash differs from admission audit")
        identities[arm] = {
            "bundle_path": str(bundle.resolve()),
            "manifest_sha256": digest,
        }
    return identities


def _capacity_lock(
    root: Path,
    configs: dict[str, Path],
    capacity_lock_path: Path | None = None,
    *,
    transitions_per_fit: int = TRANSITIONS_PER_FIT,
) -> dict[str, Any]:
    """Load the registered capacity lock and check it against the selected arms, configs, and current sources.

    Args:
        root: Repository root used to resolve registered files.
        configs: Arm configuration paths used for identity checks.
        capacity_lock_path: Optional path to the registered capacity lock; defaults to the registered location.
        transitions_per_fit: Expected environment transitions per single fit.

    Returns:
        Lock path and hash, measured throughput, and the reserve factors used by the planner.

    Raises:
        ValueError: When the lock is missing or not passing, its arms or counts are inconsistent with the
            configs, a source or config hash differs, or the reserved full-fit runtime exceeds the allocation window.
    """
    path = root / (capacity_lock_path or CAPACITY_LOCK_PATH)
    try:
        lock = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"current-source H05 capacity lock is unavailable: {path}") from exc
    if not str(lock.get("status", "")).startswith("CAPACITY_PASS"):
        raise ValueError("H05 does not pass the registered matrix capacity gate")
    measured = lock.get("h04", {})
    scope = lock.get("scope", {})
    planned = lock.get("planned_h07_resources", {})
    scope_arms = scope.get("arms", [])
    if (
        not isinstance(scope_arms, list)
        or len(scope_arms) != len(set(scope_arms))
        or set(scope_arms) != set(configs)
    ):
        raise ValueError("H05 arms do not match the supplied registered config mapping")
    seeds_per_arm = int(scope.get("seeds_per_arm", 0))
    fits_per_arm = int(scope.get("fits_per_arm", 0))
    main_fit_count = len(scope_arms) * seeds_per_arm
    fold_fit_count = int(scope.get("walk_forward_retraining_fits", -1))
    total_fit_count = int(scope.get("fits_total", 0))
    scope_transitions_per_fit = int(scope.get("transitions_per_fit", 0))
    if (
        seeds_per_arm <= 0
        or fits_per_arm < seeds_per_arm
        or fold_fit_count < 0
        or total_fit_count != main_fit_count + fold_fit_count
        or fits_per_arm * len(scope_arms) != total_fit_count
        or scope_transitions_per_fit != transitions_per_fit
        or int(scope.get("transitions_total", 0)) != total_fit_count * scope_transitions_per_fit
    ):
        raise ValueError("H05 fit counts or transition budget are internally inconsistent")
    workers_total = int(planned.get("workers_total", 0))
    workers_per_arm = int(planned.get("workers_per_arm", 0))
    workers_per_gpu = int(planned.get("workers_per_gpu", 0))
    gh200_count = int(planned.get("gh200", 0))
    if (
        measured.get("workers_total") != workers_total
        or measured.get("workers_per_gpu") != workers_per_gpu
        or measured.get("allocated_resources", {}).get("gh200") != gh200_count
        or measured.get("all_workers_completed") is not True
        or measured.get("validated_worker_count") != workers_total
    ):
        raise ValueError("H04 measurements do not match the registered worker/GPU layout")
    for arm, config in configs.items():
        if _sha256(config) != measured.get("config_hashes", {}).get(arm):
            raise ValueError(f"H05 config identity no longer matches {arm}")
    for relpath, expected in measured.get("hard_risk_source_sha256", {}).items():
        if _sha256(root / relpath) != expected:
            raise ValueError(f"H05 source identity no longer matches {relpath}")
    calculation = lock.get("capacity_calculation", {})
    if calculation.get("passes_matrix_capacity_gate") is not True:
        raise ValueError("H05 does not pass the full matrix budget")
    if (
        int(planned.get("nodes", 0)) != 1
        or int(planned.get("cpus", 0)) <= 0
        or gh200_count <= 0
        or workers_total <= 0
        or workers_per_arm <= 0
        or workers_per_gpu <= 0
        or workers_total != workers_per_arm * len(scope_arms)
        or workers_total != workers_per_gpu * gh200_count
    ):
        raise ValueError("H05 planned worker and GPU counts are inconsistent")
    memory_value = str(planned.get("memory", "")).strip().upper()
    memory_match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(B|K|KB|KIB|M|MB|MIB|G|GB|GIB|T|TB|TIB)",
        memory_value,
    )
    if memory_match is None:
        raise ValueError("H05 planned allocation memory value is missing or invalid")
    memory_units = {
        "B": 1,
        "K": 1024,
        "KB": 1024,
        "KIB": 1024,
        "M": 1024**2,
        "MB": 1024**2,
        "MIB": 1024**2,
        "G": 1024**3,
        "GB": 1024**3,
        "GIB": 1024**3,
        "T": 1024**4,
        "TB": 1024**4,
        "TIB": 1024**4,
    }
    minimum_memory_bytes = int(float(memory_match.group(1)) * memory_units[memory_match.group(2)])
    minimum_fit_benchmark_steps = 262_144
    benchmark_steps = measured.get(
        "steps_per_worker", measured.get("requested_steps_per_worker", 0)
    )
    if int(benchmark_steps) < minimum_fit_benchmark_steps:
        raise ValueError("H05 H04 cell is too short to establish the full-fit runtime estimate")
    reserve_factor = float(calculation["rate_reserve_factor"])
    full_wall_fps = float(measured["full_wall_aggregate_fps"])
    single_fit_hours = transitions_per_fit / (
        (full_wall_fps / measured["workers_total"]) * reserve_factor * 3600
    )
    single_fit_hours_at_measured_rate = transitions_per_fit / (
        (full_wall_fps / measured["workers_total"]) * 3600
    )
    available_fit_window_hours = float(calculation["available_fit_window_after_margins_hours"])
    startup_and_drain_margin_hours = float(calculation.get("startup_and_drain_margin_hours", 0.5))
    allocation_limit_hours = float(
        planned.get(
            "allocation_limit_hours",
            available_fit_window_hours + startup_and_drain_margin_hours,
        )
    )
    startup_and_drain_margin_hours = allocation_limit_hours - available_fit_window_hours
    fit_admission_limit_hours = single_fit_hours + startup_and_drain_margin_hours
    if single_fit_hours_at_measured_rate > available_fit_window_hours:
        raise ValueError(
            "H05 full-fit runtime at the measured W"
            f"{workers_total} rate exceeds the allocation fit window "
            "after startup and drain margins "
            f"(estimated {single_fit_hours_at_measured_rate:.2f}h; "
            f"limit {available_fit_window_hours:.2f}h)"
        )
    if fit_admission_limit_hours > allocation_limit_hours:
        raise ValueError(
            "H05 reserved full-fit runtime plus startup and drain margin "
            f"exceeds the allocation limit ({fit_admission_limit_hours:.2f}h > "
            f"{allocation_limit_hours:.2f}h)"
        )
    evaluation_gate = lock.get("evaluation_window_gate", {})
    if fold_fit_count > 0:
        qualification_disposition = "pending_registered_walk_forward_validation"
    elif (
        evaluation_gate.get("separate_non_exposed_development_validation_window_registered")
        is False
    ):
        qualification_disposition = "deferred_no_eligible_non_exposed_window"
    else:
        qualification_disposition = "pending_registered_evaluation_window"
    return {
        "lock_path": str(path),
        "lock_sha256": _sha256(path),
        "full_wall_fps": full_wall_fps,
        "rate_reserve_factor": reserve_factor,
        "single_fit_hours_at_reserve": single_fit_hours,
        "single_fit_hours_at_measured_rate": single_fit_hours_at_measured_rate,
        "fit_admission_limit_hours": fit_admission_limit_hours,
        "retry_mode": "fresh_from_seed_after_verified_timeout",
        "minimum_cpus": int(planned["cpus"]),
        "minimum_memory_bytes": minimum_memory_bytes,
        "workers_total": workers_total,
        "workers_per_arm": workers_per_arm,
        "workers_per_gpu": workers_per_gpu,
        "gh200_count": gh200_count,
        "fit_count": total_fit_count,
        "walk_forward_retraining_fits": fold_fit_count,
        "finalizer_count": len(scope_arms) if fold_fit_count > 0 else 0,
        "transitions_total": int(scope["transitions_total"]),
        "qualification_disposition": qualification_disposition,
    }


def _safe_campaign_id(campaign_id: str) -> None:
    """Reject campaign identifiers that could escape their output directory.

    Args:
        campaign_id: Candidate identifier; must be one path component of up to 64 letters, digits,
            dots, underscores, or hyphens, starting with a letter or digit.

    Raises:
        ValueError: When the identifier is not a string or does not match that pattern.
    """
    if (
        not isinstance(campaign_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", campaign_id)
        or campaign_id in {".", ".."}
        or ".." in campaign_id
    ):
        raise ValueError("campaign id must be a safe single path component")


def build_campaign_plan(
    root: Path,
    campaign_id: str,
    source_commit: str,
    capacity_lock_path: Path | None = None,
    *,
    data_gate_path: Path | None = None,
    arm_configs: dict[str, Path] | None = None,
    transitions_per_fit: int | None = None,
    campaign_root_relpath: Path | None = None,
) -> dict[str, Any]:
    """Build the registered campaign plan: every fit and finalize unit, without creating outputs.

    Args:
        root: Repository root used to resolve registered files.
        campaign_id: Identifier for the campaign run; validated by ``_safe_campaign_id``.
        source_commit: Source revision the campaign must be built from.
        capacity_lock_path: Optional path to the registered capacity lock.
        data_gate_path: Optional path to the data gate admission audit.
        arm_configs: Optional ``{arm: config_path}`` override for non-Plan-2 studies.
        transitions_per_fit: Optional transition budget per fit; defaults to ``TRANSITIONS_PER_FIT``.
        campaign_root_relpath: Optional relative output root for the campaign.

    Returns:
        The plan mapping, including its units, fit count, and plan hash.

    Raises:
        ValueError: When the source tree is dirty or not at ``source_commit``, the seed list or fold
            design differs from the registration, a config is missing, a transition budget differs, the
            fit count disagrees with the capacity scope, or generated unit IDs or output paths collide.
    """
    root = Path(root).resolve()
    _safe_campaign_id(campaign_id)
    source = _source_identity(root)
    if source["dirty"]:
        raise ValueError("Plan 2 campaign planning requires a clean source tree")
    if source["commit"] != source_commit:
        raise ValueError("requested source commit does not match the checked-out source commit")

    protocol = load_research_protocol(root / "config/research/prospective_research_protocol.yaml")
    seeds = [int(seed) for seed in protocol["replication"]["seeds"]]
    if tuple(seeds) != EXPECTED_SEEDS:
        raise ValueError("Plan 2 requires the protocol seed list 42..47 in order")
    wf = protocol["replication"]["walk_forward"]
    if int(wf["splits"]) != 5:
        raise ValueError("Plan 2 requires the registered five-fold walk-forward design")

    fit_transitions = (
        TRANSITIONS_PER_FIT if transitions_per_fit is None else int(transitions_per_fit)
    )
    configs = (
        _arm_config_paths(root)
        if arm_configs is None
        else _arm_config_paths(root, arm_configs=arm_configs)
    )
    active_arms = tuple(configs.keys()) if arm_configs is not None else ARMS
    capacity = (
        _capacity_lock(root, configs, capacity_lock_path)
        if fit_transitions == TRANSITIONS_PER_FIT
        else _capacity_lock(
            root,
            configs,
            capacity_lock_path,
            transitions_per_fit=fit_transitions,
        )
    )
    expected_fold_fits = len(active_arms) * len(seeds) * int(wf["splits"])
    if capacity["walk_forward_retraining_fits"] not in {0, expected_fold_fits}:
        raise ValueError("registered walk-forward fit count does not match the fold design")
    data = (
        _data_identities(root)
        if data_gate_path is None and arm_configs is None
        else _data_identities(root, data_gate_path=data_gate_path, arms=active_arms)
    )
    campaign_root = campaign_root_relpath or (Path("outputs/experiments/plan2") / campaign_id)
    arm_identities: dict[str, dict[str, Any]] = {}
    for arm in active_arms:
        config_path = configs[arm].resolve()
        if not config_path.is_file():
            raise ValueError(f"registered config is missing for {arm}: {config_path}")
        cfg = load_config(config_path=config_path)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        resolved_sha = _canonical_sha256(resolved)
        steps = int(cfg.ppo.total_timesteps)
        if steps != fit_transitions:
            raise ValueError(f"registered transition budget differs for {arm}: {steps}")
        arm_identities[arm] = {
            "config_path": str(config_path),
            "config_sha256": _sha256(config_path),
            "resolved_config_sha256": resolved_sha,
            "architecture": str(cfg.agent.arch),
            **data[arm],
        }

    units: list[dict[str, Any]] = []
    for arm in active_arms:
        arm_root = campaign_root / "arms" / arm
        for seed in seeds:
            seed_id = f"{arm}__seed_{seed}__train"
            units.append(
                _make_fit_unit(
                    unit_id=seed_id,
                    campaign_id=campaign_id,
                    arm=arm,
                    seed=seed,
                    fold=None,
                    phase="train_seed",
                    arm_root=arm_root,
                    source_commit=source_commit,
                    identity=arm_identities[arm],
                    depends_on=[],
                    requested_transitions=fit_transitions,
                )
            )
            if capacity["walk_forward_retraining_fits"]:
                for fold in range(int(wf["splits"])):
                    units.append(
                        _make_fit_unit(
                            unit_id=f"{arm}__seed_{seed}__fold_{fold}",
                            campaign_id=campaign_id,
                            arm=arm,
                            seed=seed,
                            fold=fold,
                            phase="walk_forward_fold",
                            arm_root=arm_root,
                            source_commit=source_commit,
                            identity=arm_identities[arm],
                            depends_on=[seed_id],
                            requested_transitions=fit_transitions,
                        )
                    )
        if capacity["walk_forward_retraining_fits"]:
            units.append(
                {
                    "unit_id": f"{arm}__finalize",
                    "kind": "finalize",
                    "phase": "finalize",
                    "arm": arm,
                    "seed": None,
                    "fold": None,
                    "requested_transitions": 0,
                    "campaign_dir_relpath": str(arm_root),
                    "output_relpath": str(arm_root / "survival_phase_gate.json"),
                    "depends_on": [unit["unit_id"] for unit in units if unit["arm"] == arm],
                    **arm_identities[arm],
                }
            )

    paths = [unit["output_relpath"] for unit in units]
    ids = [unit["unit_id"] for unit in units]
    if len(set(paths)) != len(paths) or len(set(ids)) != len(ids):
        raise ValueError("Plan 2 generated duplicate work-unit identities or output paths")
    plan: dict[str, Any] = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "source_commit": source_commit,
        "source_identity": source,
        "created_root": str(root),
        "campaign_root_relpath": str(campaign_root),
        "arms": list(active_arms),
        "seeds": seeds,
        "walk_forward": {
            "splits": int(wf["splits"]),
            "purge_bars": int(wf["purge_bars"]),
            "embargo_bars": int(wf["embargo_bars"]),
            "retraining_fits": capacity["walk_forward_retraining_fits"],
            "disposition": (
                "deferred_under_priority_rule_4"
                if capacity["walk_forward_retraining_fits"] == 0
                else "registered_retraining"
            ),
        },
        "qualification_disposition": capacity["qualification_disposition"],
        "transitions_per_fit": fit_transitions,
        "fit_count": capacity["fit_count"],
        "finalizer_count": capacity["finalizer_count"],
        "transitions_total": capacity["transitions_total"],
        "worker_limits": {
            "workers_total": capacity["workers_total"],
            "workers_per_arm": capacity["workers_per_arm"],
            "workers_per_gpu": capacity["workers_per_gpu"],
            "gpus_total": capacity["gh200_count"],
            "minimum_cpus": capacity["minimum_cpus"],
            "minimum_memory_bytes": capacity["minimum_memory_bytes"],
            "supported_layouts": [
                {
                    "nodes": 1,
                    "gpus_per_node": capacity["gh200_count"],
                    "manager_tasks": 1,
                    "workers_per_node": capacity["workers_total"],
                }
            ],
        },
        "capacity_lock": capacity,
        "arm_identities": arm_identities,
        "work_units": units,
    }
    if sum(unit["kind"] == "fit" for unit in units) != plan["fit_count"]:
        raise ValueError("campaign fit count differs from the reconciled capacity scope")
    plan["plan_sha256"] = _canonical_sha256(plan)
    return plan


def _make_fit_unit(
    *,
    unit_id: str,
    campaign_id: str,
    arm: str,
    seed: int,
    fold: int | None,
    phase: str,
    arm_root: Path,
    source_commit: str,
    identity: dict[str, Any],
    depends_on: list[str],
    requested_transitions: int = TRANSITIONS_PER_FIT,
) -> dict[str, Any]:
    """Create one fit work unit with frozen identity and output paths.

    Args:
        unit_id: Stable identifier of the work unit being updated.
        campaign_id: Stable identifier for the campaign run.
        arm: Registered research arm owning this fit.
        seed: Random seed assigned to this fit.
        fold: Walk-forward fold index, when the fit belongs to a fold.
        phase: Registered training phase for this fit.
        arm_root: arm_root value used by  make fit unit.
        source_commit: Frozen source revision assigned to the campaign.
        identity: Registered identity metadata written into the receipt.
        depends_on: depends_on value used by  make fit unit.
        requested_transitions: Environment transition budget assigned to this fit.

    Returns:
        The validated metadata required by the caller.
    """
    seed_root = arm_root / "seeds" / f"seed{seed}"
    output = (
        seed_root
        if phase == "train_seed"
        else seed_root / "walk_forward_folds" / f"fold_{fold}.json"
    )
    checkpoint_dir = (
        seed_root / "model"
        if phase == "train_seed"
        else seed_root / "walk_forward_checkpoints" / f"fold_{fold}"
    )
    checkpoint_identity = build_checkpoint_identity(
        campaign_id=campaign_id,
        arm=arm,
        source_commit=source_commit,
        config_sha256=str(identity["config_sha256"]),
        data_manifest_sha256=str(identity["manifest_sha256"]),
        phase=phase,
        seed=seed,
        fold=fold,
        requested_transitions=requested_transitions,
    )
    return {
        "unit_id": unit_id,
        "kind": "fit",
        "phase": phase,
        "arm": arm,
        "seed": seed,
        "fold": fold,
        "requested_transitions": requested_transitions,
        "campaign_dir_relpath": str(arm_root),
        "output_relpath": str(output),
        "checkpoint_dir_relpath": str(checkpoint_dir),
        "checkpoint_identity": checkpoint_identity,
        "depends_on": depends_on,
        **identity,
    }


def build_training_command(
    unit: dict[str, Any], campaign: dict[str, Any], python: str
) -> list[str]:
    """Build the training argument list for one registered unit after checking its identity against the campaign.

    Args:
        unit: Registered work unit being validated or dispatched.
        campaign: Frozen campaign manifest used for identity checks.
        python: Python executable used to invoke the training entry point.

    Returns:
        The argument list for the training entry point, with no CLI overrides beyond the registered set.

    Raises:
        ValueError: When the unit kind is unsupported, its config, resolved-config, data-manifest, or
            source identity differs from the campaign, or a retry carries a resume checkpoint.
    """
    if unit.get("kind") not in {"fit", "finalize"}:
        raise ValueError("unsupported Plan 2 work-unit kind")
    arm = str(unit["arm"])
    identity = campaign["arm_identities"][arm]
    if unit.get("config_sha256") != identity["config_sha256"]:
        raise ValueError("work-unit config hash differs from campaign identity")
    if unit.get("resolved_config_sha256") != identity["resolved_config_sha256"]:
        raise ValueError("work-unit resolved-config hash differs from campaign identity")
    if unit.get("manifest_sha256") != identity["manifest_sha256"]:
        raise ValueError("work-unit data manifest hash differs from campaign identity")
    if unit.get("source_commit", campaign.get("source_commit")) != campaign["source_commit"]:
        raise ValueError("work-unit source commit differs from campaign identity")
    root = Path(campaign["created_root"])
    args = [
        python,
        "-m",
        "training.runner.training",
        "--config",
        identity["config_path"],
        "--seeds",
        *[str(seed) for seed in campaign["seeds"]],
        "--algo",
        "ppo",
        "--arch",
        identity["architecture"],
        "--reward",
        "dsr",
        "--strategy",
        "baseline",
        "--walk-forward",
        "--wf-splits",
        str(campaign["walk_forward"]["splits"]),
        "--purge-bars",
        str(campaign["walk_forward"]["purge_bars"]),
        "--embargo-bars",
        str(campaign["walk_forward"]["embargo_bars"]),
        "--survival-campaign-dir",
        str(root / unit["campaign_dir_relpath"]),
        "--survival-campaign-phase",
        str(unit["phase"]),
        "--survival-campaign-id",
        str(campaign["campaign_id"]),
        "--confirmatory",
        "--confirmatory-arm",
        arm,
        "--expected-config-sha256",
        identity["config_sha256"],
        "--expected-resolved-config-sha256",
        identity["resolved_config_sha256"],
        "--expected-source-commit",
        campaign["source_commit"],
        "--expected-data-manifest-sha256",
        identity["manifest_sha256"],
    ]
    if unit["phase"] in {"train_seed", "walk_forward_fold"}:
        args.extend(["--survival-campaign-seed", str(unit["seed"])])
    if unit["phase"] == "walk_forward_fold":
        args.extend(["--survival-campaign-fold", str(unit["fold"])])
    if unit.get("resume_checkpoint"):
        raise ValueError(
            "H07 retries must restart from the registered seed; partial resumes are disabled"
        )
    return args


@contextmanager
def _state_lock(run_dir: Path) -> Iterator[None]:
    """Hold an exclusive filesystem lock while campaign state is updated.

    Args:
        run_dir: Directory containing the initialized run state.

    Yields:
        The value managed within the operation's context.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".dispatcher.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _atomic_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON state file via ``artifacts.atomic.write_json_atomic``.

    Args:
        path: File path read or updated by this operation.
        value: Mapping value checked while validating the state record.
    """
    write_json_atomic(path, value, new_file_mode=0o644)


def initialize_campaign(run_dir: Path, plan: dict[str, Any]) -> None:
    """Persist a new campaign plan and its pending work units into an empty run directory.

    Re-initializing a directory that already holds the same plan is accepted; a different plan is refused.

    Args:
        run_dir: Campaign run directory; created state is written here.
        plan: Plan mapping produced by ``build_campaign_plan``.

    Raises:
        ValueError: When the schema version is unsupported, the plan hash is invalid, the directory already
            holds a different plan, or it is non-empty without a matching identity.
    """
    run_dir = Path(run_dir)
    if plan.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise ValueError("unsupported Plan 2 dispatcher plan schema")
    with _state_lock(run_dir):
        campaign_path = run_dir / "campaign.json"
        if campaign_path.exists():
            existing = json.loads(campaign_path.read_text(encoding="utf-8"))
            if existing.get("plan_sha256") != plan.get("plan_sha256"):
                raise ValueError("campaign root already contains a different plan")
            return
        if any(path.name != ".dispatcher.lock" for path in run_dir.iterdir()):
            raise ValueError("campaign root is non-empty and has no matching identity")
        if plan.get("plan_sha256") != _canonical_sha256(
            {key: value for key, value in plan.items() if key != "plan_sha256"}
        ):
            raise ValueError("Plan 2 plan hash is invalid")
        _atomic_json(campaign_path, plan)
        for unit in plan["work_units"]:
            _atomic_json(
                run_dir / "work_units" / f"{unit['unit_id']}.json",
                {
                    "unit": unit,
                    "status": "pending",
                    "attempt_count": 0,
                    "attempts": [],
                },
            )


def claim_next_work(
    run_dir: Path,
    node_id: str,
    arm_slots: dict[str, int],
    *,
    job_id: str | None = None,
    allowed_kinds: set[str] | None = None,
) -> dict[str, Any] | None:
    """Atomically claim one eligible pending unit within the free slots of each arm.

    Args:
        run_dir: Campaign run directory.
        node_id: Identifier of the claiming node manager.
        arm_slots: Free concurrent slots per research arm.
        job_id: Slurm job identifier for the active allocation, recorded on the claim.
        allowed_kinds: Unit kinds eligible for this dispatch pass; ``None`` allows every kind.

    Returns:
        The claimed unit mapping, or ``None`` when no eligible unit fits the free slots.

    Raises:
        ValueError: When a pending retry carries a resume checkpoint.
    """
    run_dir = Path(run_dir)
    with _state_lock(run_dir):
        campaign = json.loads((run_dir / "campaign.json").read_text(encoding="utf-8"))
        states_dir = run_dir / "work_units"
        states = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in states_dir.glob("*.json")
        }
        for unit in campaign["work_units"]:
            state = states[unit["unit_id"]]
            if allowed_kinds is not None and unit["kind"] not in allowed_kinds:
                continue
            if state["status"] != "pending" or int(arm_slots.get(unit["arm"], 0)) <= 0:
                continue
            if any(states[dep]["status"] != "completed" for dep in unit["depends_on"]):
                continue
            attempt_number = int(state["attempt_count"]) + 1
            attempt_id = f"attempt-{attempt_number:04d}"
            state.update(
                {
                    "status": "claimed",
                    "attempt_count": attempt_number,
                    "active_attempt_id": attempt_id,
                    "claimed_by": node_id,
                    "claimed_job_id": job_id,
                }
            )
            _atomic_json(states_dir / f"{unit['unit_id']}.json", state)
            claimed = dict(unit)
            claimed["attempt_id"] = attempt_id
            claimed["attempt_dir"] = str(run_dir / "attempts" / unit["unit_id"] / attempt_id)
            retry = state.get("retry_disposition", {})
            if retry.get("resume_checkpoint"):
                raise ValueError("H07 campaign state contains a disabled partial-checkpoint retry")
            claimed["retry_disposition"] = dict(retry)
            return claimed
    return None


def record_attempt(run_dir: Path, unit_id: str, attempt: dict[str, Any]) -> None:
    """Write an immutable receipt for one worker attempt and advance the unit's durable state.

    Args:
        run_dir: Campaign run directory.
        unit_id: Identifier of the work unit being updated.
        attempt: Record of one worker attempt, including its attempt ID and outcome.

    Raises:
        ValueError: When the attempt does not match the unit's active claim, or a receipt already exists
            for it (receipts are never overwritten).
    """
    run_dir = Path(run_dir)
    with _state_lock(run_dir):
        state_path = run_dir / "work_units" / f"{unit_id}.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        attempt_id = str(attempt.get("attempt_id", ""))
        if state.get("status") != "claimed" or attempt_id != state.get("active_attempt_id"):
            raise ValueError("attempt does not match the active work-unit claim")
        attempt_dir = run_dir / "attempts" / unit_id
        receipt_path = attempt_dir / f"{attempt_id}.json"
        if receipt_path.exists():
            raise ValueError("attempt receipts are immutable and may not be overwritten")
        receipt = dict(attempt)
        receipt.update({"unit_id": unit_id, "node_id": state.get("claimed_by")})
        _atomic_json(receipt_path, receipt)
        state["attempts"].append(
            {
                "attempt_id": attempt_id,
                "receipt": str(receipt_path),
                "status": receipt.get("status"),
                "validated": receipt.get("validated"),
            }
        )
        if receipt.get("status") == "completed" and receipt.get("validated") is True:
            state["status"] = "completed"
        else:
            state["status"] = "failed"
            state["failure_reason"] = str(receipt.get("reason", receipt.get("status", "invalid")))
        state.pop("active_attempt_id", None)
        state.pop("claimed_by", None)
        state.pop("claimed_job_id", None)
        _atomic_json(state_path, state)


def record_retry_disposition(run_dir: Path, unit: dict[str, Any], reason: str) -> dict[str, Any]:
    """Archive the artifacts of an interrupted fit and requeue it from its registered seed.

    Only fits whose latest attempt was an interruption by a verified allocation timeout are eligible. Each artifact
    is moved once into a new archive directory inside the campaign root, and the unit is set back to pending.

    Args:
        run_dir: Campaign run directory.
        unit: Registered work unit being requeued.
        reason: Classified reason for the retry disposition.

    Returns:
        The unit's retry disposition with its current status.

    Raises:
        ValueError: When the unit is not failed with a recorded interruption, the archive path is invalid or
            already exists, or a registered artifact path is empty, absolute, a symlink, or escapes the campaign root.
    """
    run_dir = Path(run_dir)
    unit_id = str(unit["unit_id"])
    with _state_lock(run_dir):
        state_path = run_dir / "work_units" / f"{unit_id}.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") != "failed" or not state.get("attempts"):
            raise ValueError("retry disposition requires a recorded interrupted attempt")
        if state["attempts"][-1].get("status") != "interrupted":
            raise ValueError("fresh retry is allowed only after a recorded timeout interruption")
        campaign = json.loads((run_dir / "campaign.json").read_text(encoding="utf-8"))
        registered_unit = state["unit"]
        if registered_unit.get("kind") == "finalize":
            state["status"] = "pending"
            state["retry_disposition"] = {
                "reason": reason,
                "resume_checkpoint": None,
                "finalizer_restart": True,
                "prior_campaign_root": str(run_dir.resolve()),
            }
            _atomic_json(state_path, state)
            return dict(state["retry_disposition"], status=state["status"])
        expected_root = Path(campaign["created_root"]).resolve()
        archive_root = (
            expected_root / "attempt_archive" / unit_id / str(unit.get("attempt_id", "unknown"))
        ).resolve()
        if not archive_root.is_relative_to(expected_root) or archive_root.exists():
            raise ValueError("interrupted attempt archive path is invalid or already exists")
        artifacts: list[tuple[str, Path]] = []
        for key, label in (
            ("output_relpath", "fit_output"),
            ("checkpoint_dir_relpath", "checkpoint_dir"),
        ):
            raw_path = registered_unit.get(key)
            if raw_path is None or raw_path == "":
                if key == "output_relpath":
                    continue
                raise ValueError(f"registered {label} escapes the campaign root")
            relative_path = Path(str(raw_path))
            if (
                relative_path == Path(".")
                or relative_path.is_absolute()
                or ".." in relative_path.parts
            ):
                raise ValueError(f"registered {label} escapes the campaign root")
            source = expected_root / relative_path
            resolved_source = source.resolve()
            if not resolved_source.is_relative_to(expected_root) or source.is_symlink():
                raise ValueError(f"registered {label} escapes the campaign root")
            if source.exists() and not any(source == existing for _label, existing in artifacts):
                artifacts.append((label, source))
        # Drop artifacts nested inside another artifact so each tree moves once, leaving no partial model or receipt.
        artifacts = [
            (label, source)
            for label, source in artifacts
            if not any(
                source != other and source.is_relative_to(other)
                for _other_label, other in artifacts
            )
        ]
        archive_root.mkdir(parents=True, exist_ok=False)
        archived: list[dict[str, str]] = []
        try:
            for label, source in artifacts:
                target = archive_root / label
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(target))
                archived.append(
                    {
                        "kind": label,
                        "source_path": str(source),
                        "archive_path": str(target),
                    }
                )
            _atomic_json(
                archive_root / "archive_manifest.json",
                {
                    "unit_id": unit_id,
                    "attempt_id": str(unit.get("attempt_id", "unknown")),
                    "retry_mode": "fresh_from_seed_after_verified_timeout",
                    "reason": str(reason),
                    "artifacts": archived,
                },
            )
        except Exception:
            # Leave archived evidence in place; the unit state is only updated after the archive succeeds.
            raise
        state["status"] = "pending"
        state["retry_disposition"] = {
            "reason": reason,
            "retry_mode": "fresh_from_seed_after_verified_timeout",
            "resume_checkpoint": None,
            "archived_artifacts": archived,
            "archive_manifest": str(archive_root / "archive_manifest.json"),
            "prior_campaign_root": str(run_dir.resolve()),
        }
        _atomic_json(state_path, state)
        return dict(state["retry_disposition"], status=state["status"])


def _slurm_job_is_allocation_timeout(job_id: str) -> bool:
    """Return whether a prior Slurm allocation ended only in timeout-type states.

    Args:
        job_id: Numeric Slurm job identifier of the prior allocation.

    Returns:
        ``False`` while the allocation is still active; otherwise ``True`` only when every accounting state is
        ``DEADLINE`` or ``TIMEOUT``.

    Raises:
        ValueError: When ``job_id`` is not numeric.
        RuntimeError: When the accounting database reports no state for the allocation.
    """
    if not re.fullmatch(r"\d+", str(job_id)):
        raise ValueError(f"cannot verify non-numeric Slurm allocation id: {job_id!r}")
    active = subprocess.check_output(
        ["squeue", "--noheader", "--jobs", str(job_id), "--format=%T"],
        text=True,
        timeout=10,
    ).strip()
    if active:
        return False
    output = subprocess.check_output(
        ["sacct", "--jobs", str(job_id), "--noheader", "--format=State", "-X"],
        text=True,
        timeout=10,
    )
    states = {line.strip().split()[0].rstrip("+") for line in output.splitlines() if line.strip()}
    if not states:
        raise RuntimeError(f"Slurm has no accounting state for prior allocation {job_id}")
    return all(state in {"DEADLINE", "TIMEOUT"} for state in states)


def recover_interrupted_claims(run_dir: Path, *, current_job_id: str) -> list[str]:
    """Requeue timeout-interrupted fits from their original seed after archiving their artifacts.

    A prior Slurm allocation must be terminal before its claimed work can be changed. Unexpected worker
    failures stay failed and are never retried here.

    Args:
        run_dir: Campaign run directory.
        current_job_id: Identifier of the current allocation; claims from this allocation are not recovered.

    Returns:
        Identifiers of the units requeued by this call.

    Raises:
        RuntimeError: When a stale claim has no distinct prior allocation, the prior allocation did not end at
            its time limit, an interrupted finalizer left an invalid artifact, or an interrupted fit could not be archived.
    """
    run_dir = Path(run_dir)
    states_dir = run_dir / "work_units"
    states = []
    for path in states_dir.glob("*.json"):
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("status") == "claimed":
            states.append(state)
    recovered: list[str] = []
    campaign = json.loads((run_dir / "campaign.json").read_text(encoding="utf-8"))
    for snapshot in states:
        unit = dict(snapshot["unit"])
        unit_id = str(unit["unit_id"])
        prior_job = snapshot.get("claimed_job_id")
        if not prior_job or str(prior_job) == str(current_job_id):
            raise RuntimeError(f"stale claim {unit_id} has no distinct prior allocation identity")
        if not _slurm_job_is_allocation_timeout(str(prior_job)):
            raise RuntimeError(
                f"prior allocation {prior_job} for {unit_id} did not end at its time limit; "
                "inspect the failure before retrying"
            )
        unit["attempt_id"] = snapshot.get("active_attempt_id")
        valid, reason = _validate_work_output(ROOT, campaign, unit)
        if valid:
            record_attempt(
                run_dir,
                unit_id,
                {
                    "attempt_id": unit["attempt_id"],
                    "status": "completed",
                    "validated": True,
                    "reason": reason,
                    "job_id": str(prior_job),
                    "finished_utc": dt.datetime.now(dt.UTC).isoformat(),
                },
            )
            recovered.append(unit_id)
            continue
        if unit.get("kind") == "finalize":
            output_path = Path(campaign["created_root"]) / unit["output_relpath"]
            if output_path.exists():
                raise RuntimeError(
                    f"interrupted finalizer left an invalid artifact for {unit_id}; preserve and inspect"
                )
        record_attempt(
            run_dir,
            unit_id,
            {
                "attempt_id": unit["attempt_id"],
                "status": "interrupted",
                "validated": False,
                "reason": "prior Slurm allocation ended while the fit was claimed",
                "job_id": str(prior_job),
                "finished_utc": dt.datetime.now(dt.UTC).isoformat(),
            },
        )
        try:
            record_retry_disposition(
                run_dir, unit, "allocation ended; restart fit from registered seed"
            )
        except ValueError as exc:
            raise RuntimeError(
                f"interrupted fit {unit_id} could not be archived for a fresh restart"
            ) from exc
        recovered.append(unit_id)
    return recovered


def verify_campaign(run_dir: Path) -> dict[str, Any]:
    """Summarize durable plan and work-unit state without changing it.

    Args:
        run_dir: Directory containing the initialized run state.

    Returns:
        The validated metadata required by the caller.
    """
    run_dir = Path(run_dir)
    campaign = json.loads((run_dir / "campaign.json").read_text(encoding="utf-8"))
    states = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (run_dir / "work_units").glob("*.json")
    ]
    counts: dict[str, int] = {}
    for state in states:
        counts[state["status"]] = counts.get(state["status"], 0) + 1
    training_work_complete = len(states) == len(campaign["work_units"]) and all(
        state["status"] == "completed" for state in states
    )
    return {
        "campaign_id": campaign["campaign_id"],
        "plan_sha256": campaign["plan_sha256"],
        "work_unit_count": len(states),
        "status_counts": counts,
        "training_work_complete": training_work_complete,
        "complete": training_work_complete,
        "qualification_disposition": campaign.get("qualification_disposition", "not_recorded"),
    }


def _slurm_layout(
    node_rank: int,
    worker_limits: dict[str, Any],
    arm_count: int = len(ARMS),
) -> tuple[int, int, int]:
    """Return the registered worker layout when this allocation is the one-node layout the campaign expects.

    Args:
        node_rank: Rank assigned to this Slurm node manager; must be 0.
        worker_limits: Registered worker limits with ``workers_total``, ``workers_per_arm``,
            ``workers_per_gpu``, and ``gpus_total``.
        arm_count: Number of arms registered for the campaign.

    Returns:
        ``(workers_total, workers_per_arm, workers_per_gpu)``.

    Raises:
        RuntimeError: When the node count, visible GPU list, rank, or worker counts differ from the registered layout.
    """
    node_count = int(os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "1")))
    visible = [
        item.strip()
        for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if item.strip()
    ]
    workers_total = int(worker_limits["workers_total"])
    workers_per_arm = int(worker_limits["workers_per_arm"])
    workers_per_gpu = int(worker_limits["workers_per_gpu"])
    gpu_count = int(worker_limits["gpus_total"])
    if (
        node_count == 1
        and len(visible) == gpu_count
        and node_rank == 0
        and workers_total == workers_per_arm * arm_count
        and workers_total == workers_per_gpu * gpu_count
    ):
        return workers_total, workers_per_arm, workers_per_gpu
    raise RuntimeError("H07 allocation topology differs from the registered campaign worker layout")


def _validate_h07_resource_envelope(
    resources: dict[str, Any], capacity: dict[str, Any]
) -> list[int]:
    """Check that the allocation has at least the CPU and memory the measured throughput requires.

    Args:
        resources: CPU affinity and memory limits reported by the host.
        capacity: Measured capacity requirements for the campaign.

    Returns:
        The usable CPU IDs.

    Raises:
        RuntimeError: When the allocation has fewer CPUs than required, or its memory limit is missing or below the requirement.
    """
    cpu_ids = list(resources.get("cpu_ids", []))
    minimum_cpus = int(capacity["minimum_cpus"])
    if len(cpu_ids) < minimum_cpus:
        raise RuntimeError(
            f"H05 measured rate requires at least {minimum_cpus} allocated CPUs; "
            f"the current allocation exposes {len(cpu_ids)}"
        )
    memory_limit = resources.get("memory_limit_bytes")
    minimum_memory = int(capacity["minimum_memory_bytes"])
    if memory_limit is None or int(memory_limit) < minimum_memory:
        observed = "unavailable" if memory_limit is None else f"{int(memory_limit)} bytes"
        raise RuntimeError(
            f"H05 measured rate requires at least {minimum_memory} bytes of host memory; "
            f"the current allocation exposes {observed}"
        )
    return cpu_ids


def _validate_h07_gpu_inventory(gpus: list[dict[str, Any]]) -> None:
    """Check that the allocation exposes the two distinct GH200 devices with enough free memory.

    Args:
        gpus: Visible GPU inventory records, each with a name, UUID, and free memory in bytes.

    Raises:
        RuntimeError: When the device count is not two, a device is not a GH200, a UUID is missing or duplicated,
            or a device has less than 20 GiB free.
    """
    if len(gpus) != 2:
        raise RuntimeError("H07 requires exactly two visible GH200 devices")
    uuids = [str(gpu.get("uuid", "")) for gpu in gpus]
    if not all(uuids) or len(set(uuids)) != 2:
        raise RuntimeError("H07 GPU inventory contains a missing or duplicate device UUID")
    if any("gh200" not in str(gpu.get("name", "")).lower() for gpu in gpus):
        raise RuntimeError("H07 requires two NVIDIA GH200 devices")
    if any(int(gpu.get("free_bytes", 0)) < 20 * 1024**3 for gpu in gpus):
        raise RuntimeError("a visible H07 GPU has less than 20 GiB free memory")


def _remaining_allocation_seconds(job_id: str) -> float:
    """Return the remaining time of a Slurm allocation from its ``squeue`` time-left field.

    Args:
        job_id: Slurm job identifier for the active allocation.

    Returns:
        Remaining seconds, floored at ``0.0``.

    Raises:
        RuntimeError: When the time-left value is unlimited, unset, invalid, or cannot be parsed.
    """
    output = subprocess.check_output(
        ["squeue", "--noheader", "--jobs", job_id, "--format=%L"],
        text=True,
        timeout=10,
    ).strip()
    if not output:
        return 0.0
    if output in {"UNLIMITED", "NOT_SET", "INVALID"}:
        raise RuntimeError(f"Slurm returned an unusable allocation time-left value: {output}")
    days = 0
    day_match = re.fullmatch(r"(\d+)-(\d{1,2}:\d{2}:\d{2})", output)
    if day_match:
        days = int(day_match.group(1))
        output = day_match.group(2)
    try:
        parts = [int(part) for part in output.split(":")]
    except ValueError as exc:
        raise RuntimeError(f"could not parse Slurm allocation time-left value: {output}") from exc
    if len(parts) == 2:
        minutes, seconds = parts
        hours = 0
    elif len(parts) == 3:
        hours, minutes, seconds = parts
    else:
        raise RuntimeError(f"could not parse Slurm allocation time-left value: {output}")
    if minutes >= 60 or seconds >= 60:
        raise RuntimeError(f"invalid Slurm allocation time-left value: {output}")
    return max(0.0, days * 86_400 + hours * 3_600 + minutes * 60 + seconds)


def _validate_resolved_config_snapshot(
    output: Path, manifest_config: Any, unit: dict[str, Any]
) -> tuple[bool, str]:
    """Verify the run's resolved config snapshot against its registered hash.

    Args:
        output: Fit output directory containing ``config.yaml``.
        manifest_config: Config path and digest recorded in the run manifest.
        unit: Registered work unit with the expected resolved config digest.

    Returns:
        A validity flag and a concise explanation.
    """
    if not isinstance(manifest_config, dict):
        return False, "run manifest config snapshot identity is malformed"
    snapshot_path = (output / "config.yaml").resolve()
    try:
        recorded_path = Path(str(manifest_config["path"])).resolve(strict=True)
        recorded_sha256 = str(manifest_config["sha256"])
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return False, f"run manifest config snapshot identity is incomplete: {exc}"
    if recorded_path != snapshot_path or _sha256(snapshot_path) != recorded_sha256:
        return False, "resolved config snapshot path or file hash differs from its manifest"
    try:
        resolved_config = OmegaConf.to_container(OmegaConf.load(snapshot_path), resolve=True)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        return False, f"resolved config snapshot is unreadable: {exc}"
    if not isinstance(resolved_config, dict):
        return False, "resolved config snapshot is not a mapping"
    execution = resolved_config.get("quality_execution")
    if not isinstance(execution, dict):
        return False, "resolved config snapshot lacks exact-geometry execution metadata"
    if execution.get("effective_n_envs") != execution.get("requested_n_envs"):
        return False, "resolved config snapshot changed the registered environment count"
    execution["effective_n_envs"] = None
    if _canonical_sha256(resolved_config) != unit.get("resolved_config_sha256"):
        return False, "resolved config snapshot differs from the registered arm config"
    return True, "resolved config snapshot verified"


def _validate_work_output(
    root: Path, campaign: dict[str, Any], unit: dict[str, Any]
) -> tuple[bool, str]:
    """Check immutable training receipts before allowing dependent work.

    Args:
        root: Repository root used to resolve registered campaign paths.
        campaign: Frozen campaign manifest.
        unit: Work unit whose output is being validated.

    Returns:
        A validity flag and a concise explanation.
    """
    arm_identities = campaign.get("arm_identities")
    arm_identity = arm_identities.get(unit.get("arm")) if isinstance(arm_identities, dict) else None
    if not isinstance(arm_identity, dict) or any(
        unit.get(key) != arm_identity.get(key)
        for key in ("config_sha256", "resolved_config_sha256", "manifest_sha256")
    ):
        return False, "work unit differs from its registered campaign arm identity"
    output = root / unit["output_relpath"]
    phase = unit["phase"]
    if phase == "train_seed":
        manifest_path = output / "run_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            checkpoint = output / manifest["artifact_paths"]["checkpoint"]
            expected_hash = manifest["checkpoint"]["sha256"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return False, f"seed manifest or checkpoint identity is incomplete: {exc}"
        if not checkpoint.is_file() or _sha256(checkpoint) != expected_hash:
            return False, "seed checkpoint is missing or its hash differs from the manifest"
        if not all(
            (output / name).is_file()
            for name in ("train_equity_gate.json", "train_path_outcome.json")
        ):
            return False, "seed survival gate/path receipts are incomplete"
        if int(manifest.get("seed", -1)) != int(unit["seed"]):
            return False, "seed manifest has the wrong seed identity"
        if int(manifest.get("completed_steps", -1)) != int(unit["requested_transitions"]):
            return False, "seed manifest has the wrong completed transition count"
        manifest_config = manifest.get("config")
        training_protocol = manifest.get("training_protocol")
        if not isinstance(manifest_config, dict) or not isinstance(training_protocol, dict):
            return False, "seed manifest is missing config or training protocol identity"
        config_valid, config_reason = _validate_resolved_config_snapshot(
            output, manifest_config, unit
        )
        if not config_valid:
            return False, config_reason
        if training_protocol.get("plan2_campaign_identity") != unit.get("checkpoint_identity"):
            return False, "seed manifest campaign identity differs from the registered work unit"
        identity = unit["checkpoint_identity"]
        if identity.get("campaign_id") != campaign.get("campaign_id") or identity.get(
            "arm"
        ) != unit.get("arm"):
            return False, "seed manifest campaign or arm identity differs from registration"
        source = manifest.get("source", {})
        if not isinstance(source, dict):
            return False, "seed manifest source identity is malformed"
        if (
            source.get("available") is not True
            or source.get("head") != campaign["source_commit"]
            or source.get("dirty_files")
        ):
            return False, "seed manifest source identity differs from the frozen clean source"
        return True, "seed manifest, checkpoint hash, and survival receipts verified"
    if phase == "walk_forward_fold":
        receipt = output
        try:
            value = json.loads(receipt.read_text(encoding="utf-8"))
            identity = value["identity"]
            record = value["record"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return False, f"fold receipt is missing or malformed: {exc}"
        seed_identity = dict(unit["checkpoint_identity"])
        seed_identity.update(phase="train_seed", fold=None)
        arm_root = root / unit["campaign_dir_relpath"]
        seed_manifest_path = arm_root / "seeds" / f"seed{unit['seed']}" / "run_manifest.json"
        try:
            seed_manifest = json.loads(seed_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"fold seed manifest is missing or malformed: {exc}"
        seed_protocol = seed_manifest.get("training_protocol")
        config_valid, config_reason = _validate_resolved_config_snapshot(
            seed_manifest_path.parent, seed_manifest.get("config"), unit
        )
        fit_identity = unit["checkpoint_identity"]
        if (
            not config_valid
            or not isinstance(seed_protocol, dict)
            or seed_protocol.get("plan2_campaign_identity") != seed_identity
            or fit_identity.get("campaign_id") != campaign.get("campaign_id")
            or fit_identity.get("arm") != unit.get("arm")
            or fit_identity.get("source_commit") != campaign.get("source_commit")
            or fit_identity.get("config_sha256") != unit.get("config_sha256")
            or fit_identity.get("data_manifest_sha256") != unit.get("manifest_sha256")
        ):
            if not config_valid:
                return False, config_reason
            return False, "fold seed manifest identity differs from the registered campaign"
        expected_identity = {
            "schema_version": "walk-forward-progress-v1",
            "seed": int(unit["seed"]),
            "run_manifest_sha256": _sha256(seed_manifest_path),
            "wf_splits": int(campaign["walk_forward"]["splits"]),
            "purge_bars": int(campaign["walk_forward"]["purge_bars"]),
            "embargo_bars": int(campaign["walk_forward"]["embargo_bars"]),
            "wf_steps": int(unit["requested_transitions"]),
        }
        split_sha256 = str(record.get("split_sha256", ""))
        expected_fold_hash = (
            fold_identity_sha256(expected_identity, int(unit["fold"]), split_sha256)
            if re.fullmatch(r"[0-9a-f]{64}", split_sha256)
            else ""
        )
        if (
            value.get("schema_version") != "walk-forward-fold-receipt-v1"
            or identity != expected_identity
            or int(record.get("fold", -1)) != int(unit["fold"])
            or record.get("fold_identity_sha256") != expected_fold_hash
        ):
            return False, "fold receipt identity differs from the registered seed/fold/budget"
        return True, "immutable fold receipt identity verified"
    if phase == "finalize":
        try:
            gate = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"survival phase gate is missing or malformed: {exc}"
        if (
            not isinstance(gate, dict)
            or gate.get("schema_version") != 1
            or gate.get("status") not in {"pass", "fail"}
            or gate.get("seeds") != campaign.get("seeds")
            or gate.get("walk_forward_splits") != campaign.get("walk_forward", {}).get("splits")
            or not isinstance(gate.get("evidence"), list)
            or not isinstance(gate.get("failures"), list)
        ):
            return False, "survival phase gate identity or schema is invalid"
        if gate["status"] == "pass":
            if gate["failures"] or len(gate["evidence"]) != len(campaign["seeds"]):
                return False, "passing survival phase gate lacks complete seed evidence"
            return True, "survival gate passed with complete seed evidence"
        valid_negative_prefixes = (
            "train equity evidence reports a hard-risk failure",
            "full train-split survival gate failed",
            "one or more purged walk-forward folds breached or ended early",
        )
        if not gate["failures"] or any(
            not isinstance(failure, str)
            or not any(
                failure.startswith(f"seed {seed}: {prefix}")
                for seed in campaign["seeds"]
                for prefix in valid_negative_prefixes
            )
            for failure in gate["failures"]
        ):
            return False, "survival gate failure is not a classified scientific outcome"
        return True, f"valid negative survival gate preserved: {gate['failures']}"
    return False, f"unsupported phase {phase!r}"


def _record_resource_sample(
    path: Path, *, node: str, active: int, resources: dict[str, Any], gpus: list[dict[str, Any]]
) -> None:
    """Append one timestamped CPU, memory, and GPU resource observation.

    Args:
        path: CSV file receiving the observation.
        node: Hostname associated with the sample.
        active: Number of active training workers.
        resources: CPU affinity and memory limits reported by the host.
        gpus: Visible GPU inventory records.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if new_file:
            writer.writerow(
                [
                    "timestamp_utc",
                    "node",
                    "active_workers",
                    "allocated_cpu_count",
                    "memory_limit_bytes",
                    "gpu_uuids",
                ]
            )
        writer.writerow(
            [
                dt.datetime.now(dt.UTC).isoformat(),
                node,
                active,
                resources.get("cpu_affinity"),
                resources.get("memory_limit_bytes"),
                ";".join(str(gpu.get("uuid", "")) for gpu in gpus),
            ]
        )
        stream.flush()
        os.fsync(stream.fileno())


def run_node_manager(
    run_dir: Path,
    node_rank: int,
    *,
    max_workers: int | None = None,
    preflight_only: bool = False,
) -> int:
    """Run one node manager that dispatches eligible fits as child processes inside one persistent Slurm step.

    Args:
        run_dir: Campaign run directory holding the initialized state.
        node_rank: Rank assigned to this Slurm node manager.
        max_workers: Optional cap on concurrent workers; must not exceed the registered layout.
        preflight_only: When true, validate the allocation resources and return without starting workers.

    Returns:
        ``0`` after the manager finishes, including after a preflight-only validation.

    Raises:
        RuntimeError: When the allocation is not an active Slurm allocation, the source tree is dirty or
            differs from the campaign, ``max_workers`` is out of range, a final admission receipt is missing or
            invalid, or a claim remains active after recovery.
    """
    run_dir = Path(run_dir).resolve()
    campaign = json.loads((run_dir / "campaign.json").read_text(encoding="utf-8"))
    current_source = _source_identity(ROOT)
    if current_source["dirty"] or current_source["commit"] != campaign["source_commit"]:
        raise RuntimeError("H07 manager refuses a dirty or mismatched frozen source")
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("H07 manager requires an active Slurm allocation")
    campaign_arms = tuple(str(arm) for arm in (campaign.get("arms") or ARMS))
    worker_limits = campaign["worker_limits"]
    layout_limit, per_arm_limit, per_gpu_limit = (
        _slurm_layout(node_rank, worker_limits)
        if len(campaign_arms) == len(ARMS)
        else _slurm_layout(node_rank, worker_limits, len(campaign_arms))
    )
    if max_workers is not None and (max_workers <= 0 or max_workers > layout_limit):
        raise RuntimeError(f"max_workers must be within 1..{layout_limit}")
    worker_limit = min(layout_limit, max_workers or layout_limit)
    resources = available_resources()
    cpu_ids = _validate_h07_resource_envelope(resources, campaign["capacity_lock"])
    gpus = gpu_memory_inventory()
    _validate_h07_gpu_inventory(gpus)
    if preflight_only:
        print(
            json.dumps(
                {
                    "status": "H07_MANAGER_PREFLIGHT_PASS",
                    "campaign_id": campaign["campaign_id"],
                    "source_commit": campaign["source_commit"],
                    "slurm_job_id": job_id,
                    "node_rank": node_rank,
                    "training_workers": worker_limit,
                    "workers_per_arm": per_arm_limit,
                    "workers_per_gpu": per_gpu_limit,
                    "allocated_cpus": len(cpu_ids),
                    "memory_limit_bytes": resources["memory_limit_bytes"],
                    "gpus": [
                        {
                            "uuid": gpu["uuid"],
                            "name": gpu["name"],
                            "free_bytes": int(gpu["free_bytes"]),
                        }
                        for gpu in gpus
                    ],
                    "trainer_processes_started": 0,
                    "mps_started": False,
                },
                sort_keys=True,
            )
        )
        return 0
    capacity_lock = campaign.get("capacity_lock", {})
    try:
        validate_admission_receipt(
            run_dir / "final_admission.json",
            expected_identity={
                "campaign_id": campaign.get("campaign_id"),
                "source_commit": campaign.get("source_commit"),
                "plan_sha256": campaign.get("plan_sha256"),
                "capacity_lock_sha256": capacity_lock.get("lock_sha256"),
                "arms": campaign.get("arms"),
            },
            required_gates=FINAL_ADMISSION_GATES,
            evidence_root=ROOT,
        )
    except ValueError as exc:
        raise RuntimeError(f"H07 manager requires a valid final admission receipt: {exc}") from exc
    recover_interrupted_claims(run_dir, current_job_id=job_id)
    existing_states = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (run_dir / "work_units").glob("*.json")
    ]
    if any(state["status"] == "claimed" for state in existing_states):
        raise RuntimeError("campaign still has an active claim after recovery")

    arm_active: dict[str, int] = {arm: 0 for arm in campaign_arms}
    gpu_active = [0 for _ in gpus]
    active: dict[str, dict[str, Any]] = {}
    assigned_cpus: set[int] = set()
    resource_path = run_dir / "resources" / f"{os.environ.get('SLURMD_NODENAME', 'node')}.csv"
    mps_root = Path(os.environ.get("SLURM_TMPDIR", "/tmp"))
    pipe = mps_root / f"plan2-mps-{job_id}-{node_rank}"
    logs = mps_root / f"plan2-mps-logs-{job_id}-{node_rank}"
    pipe.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=False)
    manager_env = dict(os.environ)
    manager_env.update(
        {
            "CUDA_MPS_PIPE_DIRECTORY": str(pipe),
            "CUDA_MPS_LOG_DIRECTORY": str(logs),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    subprocess.run(["nvidia-cuda-mps-control", "-d"], check=True, env=manager_env)
    stop_admitting = False

    def request_stop(_signum: int, _frame: Any) -> None:
        """Stop admitting work after the current workers drain.

        Args:
            _signum: Signal number supplied by Python's signal dispatcher.
            _frame: Current stack frame supplied by Python's signal dispatcher.
        """
        nonlocal stop_admitting
        stop_admitting = True

    old_term = signal.signal(signal.SIGTERM, request_stop)
    old_int = signal.signal(signal.SIGINT, request_stop)
    try:
        remaining = _remaining_allocation_seconds(job_id)
        last_time_query = time.monotonic()
        last_clock_tick = last_time_query
        while True:
            now = time.monotonic()
            remaining = max(0.0, remaining - (now - last_clock_tick))
            last_clock_tick = now
            if now - last_time_query >= 30:
                remaining = _remaining_allocation_seconds(job_id)
                last_time_query = time.monotonic()
                last_clock_tick = last_time_query
            for unit_id, worker in list(active.items()):
                process: subprocess.Popen[bytes] = worker["process"]
                return_code = process.poll()
                if return_code is None:
                    continue
                worker["stream"].close()
                arm = worker["unit"]["arm"]
                gpu_slot = worker["gpu_slot"]
                cpu = worker["cpu"]
                arm_active[arm] -= 1
                gpu_active[gpu_slot] -= 1
                assigned_cpus.remove(cpu)
                unit = worker["unit"]
                validated, reason = (
                    _validate_work_output(ROOT, campaign, unit)
                    if return_code == 0 or unit["phase"] == "finalize"
                    else (False, f"training process exited with status {return_code}")
                )
                record_attempt(
                    run_dir,
                    unit_id,
                    {
                        "attempt_id": worker["unit"]["attempt_id"],
                        "status": "completed" if validated else "failed",
                        "validated": validated,
                        "reason": reason,
                        "exit_code": return_code,
                        "job_id": job_id,
                        "node": worker["node"],
                        "gpu_uuid": gpus[gpu_slot]["uuid"],
                        "cpu_id": cpu,
                        "started_utc": worker["started_utc"],
                        "finished_utc": dt.datetime.now(dt.UTC).isoformat(),
                        "command_sha256": worker["command_sha256"],
                        "stdout_path": worker["log_path"],
                    },
                )
                del active[unit_id]

            fit_reserve = float(campaign["capacity_lock"]["fit_admission_limit_hours"]) * 3600
            while not stop_admitting and len(active) < worker_limit:
                arm_slots = {arm: max(0, per_arm_limit - arm_active[arm]) for arm in campaign_arms}
                # Finalizers are not training fits, so they may use the short drain allowance.
                allow_finalizer_only = remaining < fit_reserve
                minimum_remaining = 900 if allow_finalizer_only else fit_reserve
                if remaining < minimum_remaining:
                    break
                unit = claim_next_work(
                    run_dir,
                    os.environ.get("SLURMD_NODENAME", f"rank-{node_rank}"),
                    arm_slots,
                    job_id=job_id,
                    allowed_kinds={"finalize"} if allow_finalizer_only else None,
                )
                if unit is None:
                    break
                available_gpu_slots = [
                    index for index, count in enumerate(gpu_active) if count < per_gpu_limit
                ]
                free_cpus = [cpu for cpu in cpu_ids if cpu not in assigned_cpus]
                if not available_gpu_slots or not free_cpus:
                    # Keep the claim as an incomplete attempt; it is never silently re-enqueued.
                    record_attempt(
                        run_dir,
                        unit["unit_id"],
                        {
                            "attempt_id": unit["attempt_id"],
                            "status": "interrupted",
                            "validated": False,
                            "reason": "manager capacity changed after atomic claim",
                        },
                    )
                    break
                gpu_slot = min(available_gpu_slots, key=lambda index: gpu_active[index])
                cpu = free_cpus[0]
                attempt_dir = Path(unit["attempt_dir"])
                attempt_dir.mkdir(parents=True, exist_ok=False)
                command = build_training_command(unit, campaign, sys.executable)
                command_hash = _canonical_sha256(command)
                log_path = attempt_dir / "stdout.log"
                stream = log_path.open("wb")
                child_env = dict(manager_env)
                child_env["CUDA_VISIBLE_DEVICES"] = str(gpus[gpu_slot]["uuid"])
                child_env["PYTHONUNBUFFERED"] = "1"
                child = subprocess.Popen(
                    ["taskset", "-c", str(cpu), *command],
                    cwd=ROOT,
                    env=child_env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                arm_active[unit["arm"]] += 1
                gpu_active[gpu_slot] += 1
                assigned_cpus.add(cpu)
                active[unit["unit_id"]] = {
                    "unit": unit,
                    "process": child,
                    "stream": stream,
                    "gpu_slot": gpu_slot,
                    "cpu": cpu,
                    "node": os.environ.get("SLURMD_NODENAME", "unknown"),
                    "started_utc": dt.datetime.now(dt.UTC).isoformat(),
                    "command_sha256": command_hash,
                    "log_path": str(log_path),
                }
            if not active:
                break
            _record_resource_sample(
                resource_path,
                node=os.environ.get("SLURMD_NODENAME", "unknown"),
                active=len(active),
                resources=resources,
                gpus=gpus,
            )
            time.sleep(2)
    finally:
        for worker in active.values():
            worker["stream"].close()
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input="quit\n",
                text=True,
                check=False,
                env=manager_env,
                timeout=10,
            )
        finally:
            for path in (pipe, logs):
                with suppress(OSError):
                    path.rmdir()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse and execute one campaign planning or dispatch command.

    Args:
        argv: Optional command-line tokens, excluding the program name.

    Returns:
        The selected command's process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan", aliases=["dry-run"])
    plan_parser.add_argument("--campaign-id", required=True)
    plan_parser.add_argument("--source-commit", required=True)
    plan_parser.add_argument("--capacity-lock", type=Path, default=None)
    plan_parser.add_argument("--data-gate", type=Path, default=None)
    plan_parser.add_argument("--transitions-per-fit", type=int, default=None)
    plan_parser.add_argument("--output", type=Path, required=True)
    initialize_parser = subparsers.add_parser("initialize")
    initialize_parser.add_argument("--plan", type=Path, required=True)
    initialize_parser.add_argument("--run-dir", type=Path, required=True)
    manager_parser = subparsers.add_parser("manager")
    manager_parser.add_argument("--run-dir", type=Path, required=True)
    manager_parser.add_argument("--node-rank", type=int, required=True)
    manager_parser.add_argument("--max-workers", type=int, default=None)
    manager_parser.add_argument("--preflight-only", action="store_true")
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in {"plan", "dry-run"}:
        plan = build_campaign_plan(
            ROOT,
            args.campaign_id,
            args.source_commit,
            capacity_lock_path=args.capacity_lock,
            data_gate_path=args.data_gate,
            transitions_per_fit=args.transitions_per_fit,
        )
        _atomic_json(args.output, plan)
        print(
            json.dumps({"plan_sha256": plan["plan_sha256"], "work_units": len(plan["work_units"])})
        )
        return 0
    if args.command == "initialize":
        initialize_campaign(args.run_dir, json.loads(args.plan.read_text(encoding="utf-8")))
        print(json.dumps(verify_campaign(args.run_dir), indent=2))
        return 0
    if args.command == "manager":
        return run_node_manager(
            args.run_dir,
            args.node_rank,
            max_workers=args.max_workers,
            preflight_only=args.preflight_only,
        )
    print(json.dumps(verify_campaign(args.run_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
