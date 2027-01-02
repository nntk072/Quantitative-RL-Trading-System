#!/usr/bin/env python3
"""Record a reviewed worker-allocation migration for an experiment run before any trainer attempt.

The migration changes the worker shape recorded in a run manifest, re-fingerprints the run from
the same identity fields the trainer uses, and preserves the original manifest and source
snapshot. It refuses to run once a trainer attempt or completed-run marker exists. The allocation
and the original identity come from a reviewed policy file, passed with ``--policy``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import socket
import time
import zipfile
from dataclasses import dataclass
from typing import Any

import yaml

from artifacts.identity import file_sha256
from artifacts.layout import ArtifactLayout
from compute.slurm.worker_resources import expand_slurm_hosts
from experiments.runs.artifact_validation import validate_experiment_run_evaluation
from experiments.runs.constants import ROOT
from experiments.runs.runtime_metadata import runtime_metadata
from experiments.runs.source_snapshot import (
    experiment_run_data_inputs,
    experiment_run_source_files,
    verify_experiment_run_source_snapshot,
    write_experiment_run_source_snapshot,
)
from experiments.runs.state_store import atomic_json, read_manifest


@dataclass(frozen=True)
class AllocationShape:
    """The Slurm allocation a migration must run on and the worker shape it records.

    Attributes:
        node_count: Required number of Slurm nodes (``SLURM_NNODES``).
        nodes: Required host names, in the order Slurm expands them.
        workers: Required worker count.
        cpus_per_worker: Required CPUs reserved for each worker.
        gpus_per_node: Required GPUs per node.
    """

    node_count: int
    nodes: tuple[str, ...]
    workers: int
    cpus_per_worker: int
    gpus_per_node: int


@dataclass(frozen=True)
class OriginalIdentity:
    """The worker identity the manifest must still carry before the migration.

    Attributes:
        workers: Worker count recorded in the manifest.
        worker_nodes: Host names recorded in the manifest.
        worker_cpus: CPUs per worker recorded in the manifest.
    """

    workers: int
    worker_nodes: tuple[str, ...]
    worker_cpus: int


@dataclass(frozen=True)
class MigrationPolicy:
    """A reviewed worker-allocation migration, read from a policy file.

    Attributes:
        reason: Human-readable justification recorded in the migration report.
        required_machine: CPU architecture the workers must run on (``platform.machine()``).
        allocation: The allocation the migration must run on and the shape it records.
        original: The identity the manifest must carry before the migration.
    """

    reason: str
    required_machine: str
    allocation: AllocationShape
    original: OriginalIdentity


def load_migration_policy(path: pathlib.Path) -> MigrationPolicy:
    """Read and validate a migration policy file.

    Args:
        path: YAML file with ``reason``, ``required_machine``, ``allocation``, and ``original``.

    Returns:
        The validated policy.

    Raises:
        ValueError: When a required field is missing or has the wrong shape.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"migration policy is not a mapping: {path}")
    try:
        allocation = raw["allocation"]
        original = raw["original"]
        return MigrationPolicy(
            reason=str(raw["reason"]),
            required_machine=str(raw["required_machine"]),
            allocation=AllocationShape(
                node_count=int(allocation["node_count"]),
                nodes=tuple(str(node) for node in allocation["nodes"]),
                workers=int(allocation["workers"]),
                cpus_per_worker=int(allocation["cpus_per_worker"]),
                gpus_per_node=int(allocation["gpus_per_node"]),
            ),
            original=OriginalIdentity(
                workers=int(original["workers"]),
                worker_nodes=tuple(str(node) for node in original["worker_nodes"]),
                worker_cpus=int(original["worker_cpus"]),
            ),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"migration policy is missing or malformed ({exc}): {path}") from exc


def main() -> int:
    """Validate the reviewed migration inputs against the frozen run specification and record the migration.

    Returns:
        Process exit code; ``0`` on success, including an exact rerun of a recorded migration.

    Raises:
        FileNotFoundError: When the experiment run manifest is missing.
        ValueError: When the run specification, variant file, job list, or source snapshot record does not match the frozen values.
        RuntimeError: When the allocation, fingerprint, manifest, source snapshot, market-data inputs, or migration record differs
            from the reviewed values, or a trainer attempt or completed-run marker already exists.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-run-id", required=True)
    parser.add_argument("--experiment-run-spec", required=True, type=pathlib.Path)
    parser.add_argument("--policy", required=True, type=pathlib.Path)
    parser.add_argument("--expected-fingerprint", required=True)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--worker-cpus", required=True, type=int)
    parser.add_argument("--worker-gpu-type", required=True)
    parser.add_argument("--worker-gpus-per-node", required=True, type=int)
    parser.add_argument("--fast-reports", action="store_true")
    args = parser.parse_args()
    policy = load_migration_policy(args.policy.resolve())
    shape = policy.allocation

    job_id = os.environ.get("SLURM_JOB_ID")
    node_list = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST")
    if not job_id or not node_list or os.environ.get("SLURM_NNODES") != str(shape.node_count):
        raise RuntimeError("preflight migration must run in the approved reviewed allocation")
    if (
        args.workers != shape.workers
        or args.worker_cpus != shape.cpus_per_worker
        or args.worker_gpus_per_node != shape.gpus_per_node
    ):
        raise RuntimeError("migration parameters differ from the reviewed allocation")

    nodes = expand_slurm_hosts(node_list)
    if nodes != list(shape.nodes):
        raise RuntimeError(f"unexpected allocation nodes: {nodes}")

    experiment_run_artifacts = ArtifactLayout(ROOT / "outputs").gpu_experiment_run(
        args.experiment_run_id
    )
    out = experiment_run_artifacts.root
    manifest_path = experiment_run_artifacts.manifest
    if not manifest_path.is_file():
        raise FileNotFoundError(f"experiment run manifest is missing: {manifest_path}")
    manifest = read_manifest(manifest_path)
    spec_path = args.experiment_run_spec.resolve()
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("experiment_run_id") != args.experiment_run_id:
        raise ValueError("experiment run specification does not match the experiment run ID")

    variants_path = (
        ROOT / str(spec.get("variant_file", "config/experiment_runs/variant_list.txt"))
    ).resolve()
    variants = [
        line.strip()
        for line in variants_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if variants != spec.get("variants"):
        raise ValueError("experiment run specification and authoritative variant file disagree")
    seeds = [int(seed) for seed in spec["seeds"]]
    expected_jobs = [f"{variant}__seed{seed}" for variant in variants for seed in seeds]
    if [job.get("key") for job in manifest.get("jobs", [])] != expected_jobs:
        raise ValueError("experiment runs differ from the frozen specification")
    evaluation = validate_experiment_run_evaluation(spec.get("evaluation", {}))
    n_envs = int(spec.get("n_envs", 64))
    if (
        manifest.get("timesteps") != int(spec["timesteps"])
        or manifest.get("n_envs") != n_envs
        or manifest.get("data_source") != str(spec.get("data_source", "frames"))
        or manifest.get("evaluation") != evaluation
        or manifest.get("fast_reports") is not args.fast_reports
    ):
        raise ValueError("experiment run manifest no longer matches the frozen specification")
    original_fingerprint = str(manifest.get("fingerprint", ""))
    if original_fingerprint != args.expected_fingerprint:
        if (
            manifest.get("workers") == args.workers
            and manifest.get("worker_nodes") == nodes
            and manifest.get("worker_cpus") == args.worker_cpus
            and manifest.get("preflight_migration")
        ):
            source_hashes = {
                str(path.relative_to(ROOT)): file_sha256(path)
                for path in experiment_run_source_files(ROOT, spec_path)
            }
            if source_hashes != manifest.get("source_hashes"):
                raise RuntimeError(
                    "migrated experiment run source changed after fingerprint migration"
                )
            snapshot_record = manifest.get("source_snapshot")
            if not isinstance(snapshot_record, dict):
                raise RuntimeError("migrated experiment run source snapshot record is missing")
            snapshot_path = experiment_run_artifacts.resolve_recorded_path(
                str(snapshot_record.get("path", ""))
            )
            if snapshot_path.parent != out.resolve():
                raise RuntimeError(
                    "migrated experiment run source snapshot escapes experiment run directory"
                )
            valid, reason = verify_experiment_run_source_snapshot(snapshot_path, snapshot_record)
            if not valid:
                raise RuntimeError(f"migrated experiment run source snapshot is invalid: {reason}")
            print(
                f"preflight migration already recorded: fingerprint={original_fingerprint}; "
                f"workers={args.workers} nodes={','.join(nodes)} "
                f"cpus_per_worker={args.worker_cpus}",
                flush=True,
            )
            return 0
        raise RuntimeError(
            "manifest fingerprint is neither the preserved preflight identity "
            "nor a recognized migration"
        )

    if any(job.get("status") != "pending" or job.get("attempts") != 0 for job in manifest["jobs"]):
        raise RuntimeError("preflight migration is allowed only before the first trainer attempt")
    attempt_root = experiment_run_artifacts.runs / "attempts"
    if attempt_root.exists() and any(attempt_root.rglob("ppo_*.zip")):
        raise RuntimeError("trainer checkpoints exist; refusing preflight-only migration")
    marker_root = experiment_run_artifacts.markers
    if marker_root.exists() and any(marker_root.glob("*.done")):
        raise RuntimeError("completed-run markers exist; refusing preflight-only migration")

    original = policy.original
    if (
        manifest.get("workers") != original.workers
        or manifest.get("worker_nodes") != list(original.worker_nodes)
        or manifest.get("worker_cpus") != original.worker_cpus
    ):
        raise RuntimeError("original experiment run identity differs from the reviewed preflight")

    original_snapshot = manifest.get("source_snapshot")
    if not isinstance(original_snapshot, dict):
        raise ValueError("original source snapshot record is missing")
    original_snapshot_path = experiment_run_artifacts.resolve_recorded_path(
        str(original_snapshot.get("path", ""))
    )
    if original_snapshot_path.parent != out.resolve():
        raise ValueError("original source snapshot path escapes the experiment run directory")
    valid, reason = verify_experiment_run_source_snapshot(original_snapshot_path, original_snapshot)
    if not valid:
        raise RuntimeError(f"original source snapshot is invalid: {reason}")
    with zipfile.ZipFile(original_snapshot_path) as archive:
        archived_manifest = json.loads(archive.read("source_manifest.json"))
    if archived_manifest.get("files") != manifest.get("source_hashes"):
        raise RuntimeError("original experiment run source snapshot and manifest disagree")

    old_manifest_copy = experiment_run_artifacts.report(
        f"preflight_manifest_{original_fingerprint}.json"
    )
    old_snapshot_copy = experiment_run_artifacts.root_file(
        f"source_snapshot_preflight_{original_fingerprint}.zip"
    )
    old_manifest_copy.parent.mkdir(parents=True, exist_ok=True)
    for source, destination in (
        (manifest_path, old_manifest_copy),
        (original_snapshot_path, old_snapshot_copy),
    ):
        if destination.exists():
            if file_sha256(source) != file_sha256(destination):
                raise RuntimeError(f"preserved preflight artifact differs: {destination}")
        else:
            shutil.copy2(source, destination)

    runtime = runtime_metadata()
    if runtime.get("machine") != policy.required_machine:
        raise RuntimeError(
            f"migrated workers require the {policy.required_machine} architecture: "
            f"{runtime.get('machine')}"
        )
    raw_config = yaml.safe_load((ROOT / "config" / "base" / "default.yaml").read_text())
    data_inputs = experiment_run_data_inputs(raw_config["data"])
    if data_inputs != manifest.get("data_inputs"):
        raise RuntimeError("configured market-data inputs changed since the preflight fingerprint")

    source_files = experiment_run_source_files(ROOT, spec_path)
    source_hashes = {str(path.relative_to(ROOT)): file_sha256(path) for path in source_files}
    identity: dict[str, Any] = {
        "jobs": expected_jobs,
        "steps": int(spec["timesteps"]),
        "data_source": str(spec.get("data_source", "frames")),
        "workers": args.workers,
        "n_envs": n_envs,
        "worker_placement": {
            "mode": "slurm-node-steps",
            "node_count": len(nodes),
            "gpu_type": args.worker_gpu_type,
            "gpus_per_node": args.worker_gpus_per_node,
            "gpu_binding": "least-loaded-map_gpu",
            "cpus_per_worker": args.worker_cpus,
            "cpu_binding": "unique-mask-per-worker",
        },
        "fast_reports": args.fast_reports,
        "evaluation": evaluation,
        "runtime_compatibility": {
            "python": runtime["python"],
            "machine": runtime["machine"],
            "packages": runtime["packages"],
        },
        "git_sha": str(manifest["git_sha"]),
        "source_hashes": source_hashes,
        "data_inputs": data_inputs,
        "initial_checkpoint_lineage": manifest.get("initial_checkpoint_lineage", {}),
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    snapshot_path = experiment_run_artifacts.root_file(f"source_snapshot_{fingerprint}.zip")
    snapshot_record = write_experiment_run_source_snapshot(
        ROOT,
        source_files,
        snapshot_path,
        git_sha=str(manifest["git_sha"]),
        expected_source_hashes=source_hashes,
    )
    migration = {
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "experiment_run_id": args.experiment_run_id,
        "reason": policy.reason,
        "trainer_attempts_before_migration": 0,
        "previous_fingerprint": original_fingerprint,
        "new_fingerprint": fingerprint,
        "previous_identity": {
            "workers": original.workers,
            "worker_nodes": list(original.worker_nodes),
            "worker_cpus": original.worker_cpus,
        },
        "new_identity": identity,
        "preserved_manifest": str(old_manifest_copy.relative_to(out)),
        "preserved_source_snapshot": old_snapshot_copy.name,
        "new_source_snapshot": snapshot_record,
        "allocation_job_id": job_id,
        "allocation_nodes": nodes,
    }
    migration_path = experiment_run_artifacts.report(
        f"preflight_migration_{original_fingerprint}_to_{fingerprint}.json"
    )
    if migration_path.exists():
        existing = json.loads(migration_path.read_text(encoding="utf-8"))
        if (
            existing.get("previous_fingerprint") != original_fingerprint
            or existing.get("new_fingerprint") != fingerprint
        ):
            raise RuntimeError("existing preflight migration record conflicts with this migration")
    else:
        atomic_json(migration_path, migration)

    manifest.update(
        {
            "fingerprint": fingerprint,
            "source_hashes": source_hashes,
            "source_snapshot": snapshot_record,
            "workers": args.workers,
            "worker_nodes": nodes,
            "worker_cpus": args.worker_cpus,
            "worker_gpu_type": args.worker_gpu_type,
            "worker_gpus_per_node": args.worker_gpus_per_node,
            "gpu_binding": "least-loaded-map_gpu",
            "runtime": runtime,
            "job_id": job_id,
            "hostname": socket.gethostname(),
            "preflight_migration": str(migration_path.relative_to(out)),
        }
    )
    atomic_json(manifest_path, manifest)
    print(
        f"preflight migration recorded: {original_fingerprint} -> {fingerprint}; "
        f"attempts=0 workers={args.workers} nodes={','.join(nodes)} "
        f"cpus_per_worker={args.worker_cpus}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
