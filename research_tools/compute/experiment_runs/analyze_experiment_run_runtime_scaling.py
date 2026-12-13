#!/usr/bin/env python3
"""Derive a labeled PPO runtime screen from completed experiment run artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``, read in 1 MiB chunks.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest of the file bytes.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file that must contain an object.

    Raises:
        ValueError: If the value is not a JSON object.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def load_worker_timings(experiment_run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load PPO and final-evaluation timings for every experiment run worker.

    Args:
        experiment_run_dir: Experiment run directory containing ``experiment_run.json`` and
            the per-attempt ``runs/attempts/<key>/attempt<N>`` trees.

    Returns:
        Tuple of ``(experiment_run, results)``: the parsed ``experiment_run.json`` mapping,
        and one result dict per job, sorted by job key. Each result holds ``run_key``,
        integer ``seed``, ``attempt``, ``status``, ``completed_steps``,
        ``ppo_learn_seconds``, ``effective_steps_per_second`` (completed steps divided by
        PPO seconds), the test and train evaluation seconds, ``final_evaluation_seconds``
        (their sum), the training-log path relative to the run directory, and its SHA-256.

    Raises:
        ValueError: If the manifest has no jobs or an invalid job record, a job lacks exactly one
            ``training_log.json``, its completed step count is not positive, a seed lacks phase
            timings, or its PPO, training, or test timings are missing or not positive.
    """
    experiment_run_path = experiment_run_dir / "experiment_run.json"
    experiment_run = _read_json(experiment_run_path)
    jobs = experiment_run.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("experiment run manifest has no jobs")

    results: list[dict[str, Any]] = []
    for job in sorted(jobs, key=lambda item: str(item.get("key", ""))):
        if not isinstance(job, dict) or not isinstance(job.get("key"), str):
            raise ValueError("experiment run manifest contains an invalid job record")
        key = job["key"]
        attempt = int(job.get("attempts", 0))
        attempt_dir = experiment_run_dir / "runs" / "attempts" / key / f"attempt{attempt}"
        candidates = sorted(attempt_dir.rglob("training_log.json"))
        if len(candidates) != 1:
            raise ValueError(f"expected one training_log.json for {key}, found {len(candidates)}")
        log_path = candidates[0]
        training = _read_json(log_path)
        completed_steps = training.get("timesteps_completed")
        if not isinstance(completed_steps, int) or completed_steps <= 0:
            raise ValueError(f"invalid completed timestep count for {key}")
        seed = str(job.get("seed"))
        phase_groups = training.get("phase_timings_seconds")
        phases = phase_groups.get(seed) if isinstance(phase_groups, dict) else None
        if not isinstance(phases, dict):
            raise ValueError(f"missing per-seed phase timings for {key}, seed {seed}")
        ppo_seconds = phases.get("ppo_learn")
        test_seconds = phases.get("test_evaluation")
        train_seconds = phases.get("train_evaluation")
        if not isinstance(ppo_seconds, (float, int)) or ppo_seconds <= 0:
            raise ValueError(f"incomplete or invalid training/evaluation timings for {key}")
        if not isinstance(test_seconds, (float, int)) or test_seconds <= 0:
            raise ValueError(f"incomplete or invalid training/evaluation timings for {key}")
        if not isinstance(train_seconds, (float, int)) or train_seconds <= 0:
            raise ValueError(f"incomplete or invalid training/evaluation timings for {key}")
        results.append(
            {
                "run_key": key,
                "seed": int(job["seed"]),
                "attempt": attempt,
                "status": str(job.get("status", "unknown")),
                "completed_steps": completed_steps,
                "ppo_learn_seconds": float(ppo_seconds),
                "effective_steps_per_second": completed_steps / float(ppo_seconds),
                "test_evaluation_seconds": float(test_seconds),
                "train_evaluation_seconds": float(train_seconds),
                "final_evaluation_seconds": float(test_seconds) + float(train_seconds),
                "training_log": str(log_path.relative_to(experiment_run_dir)),
                "training_log_sha256": file_sha256(log_path),
            }
        )
    return experiment_run, results


def build_runtime_screen(
    experiment_run_dir: Path,
    *,
    target_steps: int = 20_000_000,
    deadline_hours: float = 5.75,
    target_data_source: str = "frames",
    target_n_envs: int = 4,
    target_worker_cpus: int = 3,
) -> dict[str, Any]:
    """Build a linear runtime screen while retaining the sample/target mismatch.

    Args:
        experiment_run_dir: Experiment run directory read by ``load_worker_timings``.
        target_steps: Training steps per worker for the target run. Default ``20_000_000``.
            Must be positive.
        deadline_hours: Wall-clock budget in hours. Default ``5.75``. Must be positive.
        target_data_source: Data source label recorded in the target section. Default
            ``"frames"``. It is compared with the source run's data source to set
            ``data_source_differs``; it does not change the projections.
        target_n_envs: Environment count recorded in the target section. Default ``4``.
            It must be positive and is compared with the source run's ``n_envs``; it does
            not change the projections.
        target_worker_cpus: CPU count per worker recorded in the target section. Default
            ``3``. It must be positive and is compared with the source run's
            ``worker_cpus``; it does not change the projections.

    Returns:
        Screen record dict. It holds the source run metadata with each worker's results,
        the target settings, the required training steps per second per worker
        (``target_steps / (deadline_hours * 3600)``), and a ``derived_screen`` section with
        the worker count and the min, median, and max of effective steps per second and of
        the projected training and total hours. Each worker's projection scales its
        PPO seconds by ``target_steps`` divided by its completed steps.

    Raises:
        ValueError: If the target steps, deadline, environment count, or worker CPU count is not
            positive, or the timing inputs are invalid (from ``load_worker_timings``).
    """
    if target_steps <= 0 or deadline_hours <= 0 or target_n_envs <= 0 or target_worker_cpus <= 0:
        raise ValueError("target steps, deadline, env count, and worker CPUs must be positive")
    experiment_run, workers = load_worker_timings(experiment_run_dir)
    required_fps = target_steps / (deadline_hours * 3600)
    for worker in workers:
        sample_steps = worker["completed_steps"]
        sample_ppo = worker["ppo_learn_seconds"]
        projected_train = sample_ppo * target_steps / sample_steps
        projected_total = projected_train + worker["final_evaluation_seconds"]
        worker["projected_target_train_seconds_at_sample_rate"] = projected_train
        worker["projected_target_total_seconds_at_sample_rate"] = projected_total

    throughputs = [item["effective_steps_per_second"] for item in workers]
    training_hours = [
        item["projected_target_train_seconds_at_sample_rate"] / 3600 for item in workers
    ]
    total_hours = [item["projected_target_total_seconds_at_sample_rate"] / 3600 for item in workers]
    eval_seconds = [item["final_evaluation_seconds"] for item in workers]
    experiment_run_path = experiment_run_dir / "experiment_run.json"
    resource_files = sorted((experiment_run_dir / "logs").glob("resources_*.csv"))
    return {
        "schema_version": 1,
        "interpretation": "linear screening calculation; not a direct runtime forecast",
        "source_experiment_run": {
            "experiment_run_id": experiment_run.get("experiment_run_id", experiment_run_dir.name),
            "manifest_path": str(experiment_run_path),
            "manifest_sha256": file_sha256(experiment_run_path),
            "requested_steps": experiment_run.get("timesteps"),
            "data_source": experiment_run.get("data_source"),
            "n_envs": experiment_run.get("n_envs"),
            "worker_count": experiment_run.get("workers"),
            "worker_cpus": experiment_run.get("worker_cpus"),
            "worker_gpu_type": experiment_run.get("worker_gpu_type"),
            "worker_gpus_per_node": experiment_run.get("worker_gpus_per_node"),
            "worker_nodes": experiment_run.get("worker_nodes"),
            "runtime": experiment_run.get("runtime", {}),
            "resource_samples": [
                {"path": str(path), "sha256": file_sha256(path)} for path in resource_files
            ],
            "worker_results": workers,
        },
        "target_experiment_run": {
            "requested_steps_per_worker": int(target_steps),
            "deadline_hours": float(deadline_hours),
            "data_source": str(target_data_source),
            "n_envs": int(target_n_envs),
            "worker_cpus": int(target_worker_cpus),
            "required_training_steps_per_second_per_worker": required_fps,
        },
        "derived_screen": {
            "worker_count": len(workers),
            "effective_steps_per_second": {
                "min": min(throughputs),
                "median": statistics.median(throughputs),
                "max": max(throughputs),
            },
            "linear_training_hours_at_sample_rate": {
                "min": min(training_hours),
                "median": statistics.median(training_hours),
                "max": max(training_hours),
            },
            "one_final_train_test_evaluation_pair_hours": {
                "min": min(eval_seconds) / 3600,
                "median": statistics.median(eval_seconds) / 3600,
                "max": max(eval_seconds) / 3600,
            },
            "linear_training_plus_final_evaluation_hours_at_sample_rate": {
                "min": min(total_hours),
                "median": statistics.median(total_hours),
                "max": max(total_hours),
            },
            "required_throughput_divided_by_sample_median": (
                required_fps / statistics.median(throughputs)
            ),
            "required_throughput_divided_by_sample_max": required_fps / max(throughputs),
            "sample_target_mismatch": {
                "data_source_differs": experiment_run.get("data_source") != target_data_source,
                "n_envs_differs": experiment_run.get("n_envs") != target_n_envs,
                "worker_cpus_differs": experiment_run.get("worker_cpus") != target_worker_cpus,
            },
        },
    }


def render_markdown(screen: dict[str, Any]) -> str:
    """Render a runtime screen as a Markdown summary.

    Args:
        screen: Output of ``build_runtime_screen``.

    Returns:
        The Markdown document as one string.
    """
    sample = screen["source_experiment_run"]
    target = screen["target_experiment_run"]
    derived = screen["derived_screen"]
    fps = derived["effective_steps_per_second"]
    train = derived["linear_training_hours_at_sample_rate"]
    evaluation = derived["one_final_train_test_evaluation_pair_hours"]
    total = derived["linear_training_plus_final_evaluation_hours_at_sample_rate"]
    required = target["required_training_steps_per_second_per_worker"]
    return "\n".join(
        [
            "# Experiment run Runtime Scaling Screen",
            "",
            "**Interpretation:** linear screening calculation, not a direct runtime forecast. The sample and target use different worker settings; do not use these numbers as a completion-time promise.",
            "",
            f"- Sample experiment run: `{sample['experiment_run_id']}`; {sample['worker_count']} workers, {sample['requested_steps']} requested steps, `{sample['data_source']}`, `n_envs={sample['n_envs']}`, `{sample['worker_cpus']}` CPUs per worker.",
            f"- Target: {target['requested_steps_per_worker']} steps per worker, `{target['data_source']}`, `n_envs={target['n_envs']}`, `{target['worker_cpus']}` CPUs per worker, {target['deadline_hours']:.1f} hours.",
            f"- Sample per-worker throughput, min/median/max: {fps['min']:.1f} / {fps['median']:.1f} / {fps['max']:.1f} steps/s.",
            f"- Linear target PPO training time, min/median/max: {train['min']:.2f} / {train['median']:.2f} / {train['max']:.2f} hours.",
            f"- One final train/test evaluation pair, min/median/max: {evaluation['min'] * 60:.1f} / {evaluation['median'] * 60:.1f} / {evaluation['max'] * 60:.1f} minutes.",
            f"- Training plus that evaluation pair at the sample rate, min/median/max: {total['min']:.2f} / {total['median']:.2f} / {total['max']:.2f} hours.",
            f"- Single-allocation training-window threshold: {required:.1f} steps/s per worker for {target['deadline_hours']:.2f} hours; {derived['required_throughput_divided_by_sample_median']:.1f}× the sample median and {derived['required_throughput_divided_by_sample_max']:.1f}× the sample maximum.",
            f"- Supervisor allocation windows suggested by the same-rate median/maximum total-time screen: {total['median'] / target['deadline_hours']:.2f} / {total['max'] / target['deadline_hours']:.2f}; queue delays and the n_env/backend mismatch can increase these counts.",
            "",
            "These projections omit startup/feature loading, checkpoint export, queue delay, and retries. The sample's final evaluation time is added once rather than scaled with training steps.",
            "",
            "See `multi_variant_runtime_scaling_screen.md` for the verified interpretation, resource observations, and launch-readiness decision.",
            "",
        ]
    )


def main() -> int:
    """Build the runtime-scaling screen for an experiment run and write JSON and Markdown outputs.

    Returns:
        ``0`` after both outputs are written.

    Raises:
        SystemExit: If argument parsing fails.
        ValueError: If the screen inputs are invalid (from ``build_runtime_screen``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-run-dir", type=Path, required=True)
    parser.add_argument("--target-steps", type=int, default=20_000_000)
    parser.add_argument("--deadline-hours", type=float, default=5.75)
    parser.add_argument("--target-data-source", default="frames")
    parser.add_argument("--target-n-envs", type=int, default=4)
    parser.add_argument("--target-worker-cpus", type=int, default=3)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    screen = build_runtime_screen(
        args.experiment_run_dir,
        target_steps=args.target_steps,
        deadline_hours=args.deadline_hours,
        target_data_source=args.target_data_source,
        target_n_envs=args.target_n_envs,
        target_worker_cpus=args.target_worker_cpus,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(screen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(screen), encoding="utf-8")
    print(
        f"workers={screen['derived_screen']['worker_count']} json={args.out_json} md={args.out_md}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
