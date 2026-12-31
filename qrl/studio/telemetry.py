"""Read-only training and backtest run telemetry loader for QRL Studio."""

from __future__ import annotations

import csv
import json
import math
from itertools import islice
from pathlib import Path
from typing import Any

from artifacts.invariants import require


def _telemetry_tail(path: Path) -> bytes:
    """Read at most 64 KiB of complete trailing telemetry lines.

    Args:
        path: Path to the input or output artifact.

    Returns:
        Complete trailing telemetry lines within the byte limit.
    """
    with path.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        offset = max(0, size - 65536)
        stream.seek(offset)
        data = stream.read(65536)
    if offset:
        data = data.partition(b"\n")[2]
    return data.rpartition(b"\n")[0]


def _finite_metrics(row: dict[str, Any], keys: tuple[str, ...]) -> dict[str, float | None]:
    """Extract finite metric values from a telemetry record.

    Args:
        row: Source record containing metric or protocol fields.
        keys: Metric names to include in the result.

    Returns:
        Requested metrics with non-finite values represented as None.
    """
    result: dict[str, float | None] = {}
    for key in keys:
        if key not in row:
            continue
        try:
            value = float(row[key])
        except (ValueError, TypeError):
            value = float("nan")
        result[key] = value if math.isfinite(value) else None
    return result


def load_job_training_diagnostics(root: Path, job: dict[str, Any]) -> dict[str, Any]:
    """Read bounded, job-scoped training diagnostics and prefix monitors.

    These observations do not constitute frozen evaluation or admission evidence.

    Args:
        root: Repository root containing the registered artifacts.
        job: Registered job identifier whose diagnostics are read.

    Returns:
        Bounded diagnostics for the registered job.
    """
    root = root.resolve()
    if job.get("kind") != "train":
        return {"runs": [], "evaluation": "separate"}
    seeds = job.get("target_seeds") or []
    runs = []
    for raw in job.get("required_outputs", []):
        scope = (root / str(raw)).resolve()
        if scope == root / "outputs" or not scope.is_relative_to(root / "outputs"):
            continue
        folders = list(islice(scope.glob("*/model"), 101))
        folders += list(islice(scope.glob("*/seeds/seed*/model"), 101))
        for folder in folders[:100]:
            folder = folder.resolve()
            if not folder.is_relative_to(scope):
                continue

            def local(name: str, folder: Path = folder) -> Path | None:
                """Resolve a telemetry file inside the registered job directory.

                Args:
                    name: Name of the requested command, field, or metric.
                    folder: Directory containing the registered job diagnostics.

                Returns:
                    Resolved file path inside the job directory, or None.
                """
                path = (folder / name).resolve()
                return path if path.is_relative_to(folder) and path.is_file() else None

            progress: dict[str, Any] = {}
            path = local("training_progress.json")
            try:
                if path and path.stat().st_size <= 8192:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    if doc.get("schema") == "training-progress-v1":
                        progress = doc
            except (OSError, ValueError, AttributeError):
                pass
            seed = progress.get("seed")
            if seeds and (type(seed) is not int or seed not in seeds):
                continue
            if folder.parent.parent.name == "seeds" and folder.parent.name != f"seed{seed}":
                continue
            diagnostics = []
            path = local("learning_diagnostics.csv")
            if path:
                try:
                    with path.open("rb") as stream:
                        header = stream.readline(16384)
                    tail = _telemetry_tail(path)
                    lines = tail.decode("utf-8").splitlines()
                    if lines and lines[0].encode("utf-8") == header.rstrip(b"\r\n"):
                        lines = lines[1:]
                    rows = csv.DictReader([header.decode("utf-8").strip(), *lines])
                    keys = (
                        "timestep",
                        "rollout/reward_mean",
                        "rollout/reward_std",
                        "advantages/mean",
                        "advantages/std",
                        "action/saturation_fraction",
                    )
                    diagnostics = [_finite_metrics(row, keys) for row in rows][-20:]
                except (OSError, UnicodeError, csv.Error):
                    pass
            prefix = []
            path = local("dashboard_train_prefix_evaluations.jsonl")
            if path:
                try:
                    for line in _telemetry_tail(path).decode("utf-8").splitlines()[-20:]:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(row, dict) and row.get("role") == "training_prefix_monitor":
                            prefix.append(
                                _finite_metrics(
                                    row, ("timestep", "return_pct", "sharpe", "max_drawdown")
                                )
                            )
                except (OSError, UnicodeError, ValueError):
                    pass
            if progress or diagnostics or prefix:
                device = progress.get("device_actual")
                runs.append(
                    {
                        "path": folder.relative_to(root).as_posix(),
                        "seed": seed,
                        "device_actual": device
                        if isinstance(device, str) and len(device) <= 64
                        else None,
                        "diagnostics": diagnostics,
                        "training_prefix_monitor": prefix,
                    }
                )
    return {"runs": runs, "evaluation": "separate"}


def list_training_runs(repo_root: Path, *, max_runs: int = 50) -> list[dict[str, Any]]:
    """Discover training or evaluation run directories under ``outputs/``.

    Args:
        repo_root: Resolved repository root path.
        max_runs: Maximum number of run summaries returned.

    Returns:
        List of run metadata dicts containing relative ``path``, ``name``, and flags
        indicating available telemetry files.
    """
    root = repo_root.resolve()
    outputs = root / "outputs"
    if not outputs.exists():
        return []
    runs: list[dict[str, Any]] = []
    candidates = sorted(
        (p for p in outputs.rglob("*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for folder in candidates:
        if len(runs) >= max_runs:
            break
        resolved = folder.resolve()
        if not resolved.is_relative_to(root):
            continue
        has_progress = any(
            (resolved / name).is_file()
            for name in ("training_log.csv", "model/training_log.csv", "progress.csv")
        )
        has_manifest = (resolved / "run_manifest.json").is_file() or (
            resolved / "manifest.json"
        ).is_file()
        has_metrics = (resolved / "metrics.json").is_file()
        if has_progress or has_manifest or has_metrics:
            runs.append(
                {
                    "name": resolved.name,
                    "path": resolved.relative_to(root).as_posix(),
                    "has_progress_csv": has_progress,
                    "has_manifest_json": has_manifest,
                    "has_metrics_json": has_metrics,
                }
            )
    return runs


def load_training_run_telemetry(repo_root: Path, run_rel_path: str) -> dict[str, Any]:
    """Load training curves, metrics, and manifest metadata for one run directory.

    Args:
        repo_root: Resolved repository root path.
        run_rel_path: Relative path under ``outputs/``.

    Returns:
        Dictionary with ``path``, ``series`` (steps/rewards/losses/entropy),
        ``metrics``, and ``manifest``.

    Raises:
        InvariantViolationError: If ``run_rel_path`` escapes the repository root.
    """
    root = repo_root.resolve()
    folder = (root / run_rel_path).resolve()
    require(
        folder.is_relative_to(root),
        "run path escapes repository root",
        context={"path": run_rel_path},
    )
    require(folder.is_dir(), "run directory does not exist", context={"path": run_rel_path})

    series: dict[str, list[float]] = {
        "steps": [],
        "rewards": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
    }
    progress_file = next(
        (
            folder / name
            for name in ("training_log.csv", "model/training_log.csv", "progress.csv")
            if (folder / name).is_file() and (folder / name).resolve().is_relative_to(root)
        ),
        None,
    )
    if progress_file is not None:
        with progress_file.open("r", encoding="utf-8", errors="replace") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                step = (
                    row.get("timestep") or row.get("time/total_timesteps") or row.get("step") or ""
                )
                rew = (
                    row.get("ep_rew_mean")
                    or row.get("rollout/ep_rew_mean")
                    or row.get("reward")
                    or ""
                )
                ploss = row.get("train/policy_gradient_loss") or row.get("policy_loss") or ""
                vloss = row.get("train/value_loss") or row.get("value_loss") or ""
                ent = row.get("train/entropy_loss") or row.get("entropy") or ""
                try:
                    if step != "":
                        series["steps"].append(float(step))
                    if rew != "":
                        series["rewards"].append(float(rew))
                    if ploss != "":
                        series["policy_loss"].append(float(ploss))
                    if vloss != "":
                        series["value_loss"].append(float(vloss))
                    if ent != "":
                        series["entropy"].append(float(ent))
                except ValueError:
                    continue

    manifest: dict[str, Any] = {}
    manifest_file = folder / "run_manifest.json"
    if not manifest_file.is_file():
        manifest_file = folder / "manifest.json"
    if manifest_file.is_file() and manifest_file.resolve().is_relative_to(root):
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    metrics: dict[str, Any] = {}
    metrics_file = folder / "metrics.json"
    if metrics_file.is_file():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))

    return {
        "path": folder.relative_to(root).as_posix(),
        "series": series,
        "manifest": manifest,
        "metrics": metrics,
    }
