#!/usr/bin/env python3
"""Dispatch experiment run worker commands through one persistent process per node."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from artifacts.layout import ExperimentRunArtifactLayout
from compute.slurm.admission import Headroom
from compute.slurm.inventory import read_inventory
from compute.slurm.thread_limits import thread_environment
from compute.slurm.worker_resources import available_resources, gpu_memory_inventory

ENV_KEYS = (
    "VARIANT",
    "SEED",
    "SEEDS",
    "STEPS",
    "GPU_ID",
    "OUT_DIR",
    "LOG_DIR",
    "VAE_PATH",
    "DRY_RUN",
    "QUANT_RL_MAX_N_ENVS",
    "QUANT_RL_DATA_SOURCE",
    "QUANT_RL_FAST_REPORTS",
    "QUANT_RL_ALLOW_OOS_SELECTION",
    "QUANT_RL_CONFIG_OVERRIDES",
    "EXPERIMENT_RUN_WORKER_PID_FILE",
    "RESUME_CHECKPOINT",
    "PYTHONUNBUFFERED",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "TRITON_REPO",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "POLARS_MAX_THREADS",
)
# Optional per-worker RAM budget (bytes) exported by the requester; absent means no RAM admission.
_MEMORY_REQUEST_ENV = "EXPERIMENT_RUN_WORKER_MEMORY_BYTES"
# 128 + SIGTERM: the status a shim reports when it is cancelled.
_CANCELLED_BEFORE_LAUNCH_RETURNCODE = 143


def _host_key(value: str) -> str:
    """Strip the domain from a host name.

    Args:
        value: Host name, possibly fully qualified.

    Returns:
        The part before the first dot.
    """
    return value.split(".", maxsplit=1)[0]


def _parse_srun(argv: list[str]) -> dict[str, Any]:
    """Parse only the fixed worker_command() options used by the experiment run.

    Args:
        argv: ``srun`` options followed by the worker command.

    Returns:
        Mapping with ``node``, ``cwd``, ``argv``, ``cpu_ids`` (decoded from the CPU mask),
        ``gpu_count``, and ``gpu_id``.

    Raises:
        ValueError: If an option is unsupported, a GPU or CPU binding is invalid,
            node, working directory, CPU mask, or command is missing, the step is
            not one node and one task, the CPU mask is empty or larger than the
            step CPU envelope, or more than one GPU is requested.
    """
    node: str | None = None
    cwd: str | None = None
    gpu_count = 0
    gpu_id = 0
    cpu_mask: int | None = None
    node_count: int | None = None
    task_count: int | None = None
    step_cpus: int | None = None
    index = 0
    while index < len(argv):
        arg = argv[index]
        if not arg.startswith("-"):
            break
        if arg == "--overlap":
            pass
        elif arg.startswith("--nodelist="):
            node = arg.split("=", 1)[1]
        elif arg.startswith("--gpus="):
            gpu_count = int(arg.rsplit(":", 1)[1])
        elif arg.startswith("--gpu-bind="):
            binding = arg.removeprefix("--gpu-bind=map_gpu:")
            try:
                gpu_id = int(binding)
            except ValueError as exc:
                raise ValueError(f"unsupported experiment run GPU binding: {arg}") from exc
            if gpu_id < 0:
                raise ValueError(f"unsupported experiment run GPU binding: {arg}")
        elif arg.startswith("--cpu-bind=mask_cpu:"):
            cpu_mask = int(arg.split(":", 1)[1], 0)
        elif arg.startswith("--cpu-bind="):
            raise ValueError(f"unsupported experiment run CPU binding: {arg}")
        elif arg.startswith("--cpus-per-task="):
            step_cpus = int(arg.split("=", 1)[1])
        elif arg.startswith("--nodes="):
            node_count = int(arg.split("=", 1)[1])
        elif arg.startswith("--ntasks="):
            task_count = int(arg.split("=", 1)[1])
        elif arg == "--chdir":
            index += 1
            if index >= len(argv):
                raise ValueError("--chdir is missing its path")
            cwd = argv[index]
        elif arg.startswith("--export="):
            pass
        else:
            raise ValueError(f"unsupported experiment run srun option: {arg}")
        index += 1

    command = argv[index:]
    if (
        not node
        or not cwd
        or not command
        or cpu_mask is None
        or node_count != 1
        or task_count != 1
        or step_cpus is None
    ):
        raise ValueError("experiment run worker command is missing node, cwd, CPU mask, or argv")
    cpus = [cpu for cpu in range(cpu_mask.bit_length()) if cpu_mask & (1 << cpu)]
    if not cpus:
        raise ValueError("experiment run worker CPU mask is empty")
    if step_cpus < len(cpus):
        raise ValueError("experiment run worker CPU mask exceeds its Slurm CPU envelope")
    if gpu_count not in (0, 1):
        raise ValueError(
            f"experiment run node allocation exposes one GPU per node, got {gpu_count}"
        )
    return {
        "node": _host_key(node),
        "cwd": cwd,
        "argv": command,
        "cpu_ids": cpus,
        "gpu_count": gpu_count,
        "gpu_id": gpu_id,
    }


def _paths(queue: Path, node: str) -> tuple[Path, Path, Path, Path]:
    """Derive the queue directories for one node under the current Slurm job.

    Args:
        queue: Root directory of the worker queue.
        node: Node name, possibly fully qualified.

    Returns:
        The node's pending and claimed directories, the job-wide results directory,
        and the node's ready-marker file, in that order.
    """
    root = queue / str(os.environ.get("SLURM_JOB_ID", "unknown"))
    host = root / _host_key(node)
    return host / "pending", host / "claimed", root / "results", host / "ready"


def _request() -> int:
    """Submit this process's ``srun`` arguments to the node manager and wait for the result.

    Waits up to 60 seconds for the manager's ready marker, writes the request
    atomically, and installs SIGTERM/SIGINT handlers that mark the request cancelled.

    Returns:
        The exit code of the dispatched worker.

    Raises:
        RuntimeError: If ``EXPERIMENT_RUN_WORKER_QUEUE`` is not set.
        TimeoutError: If the manager does not become ready within 60 seconds.
        ValueError: If the ``srun`` arguments are unsupported (from ``_parse_srun``).
    """
    queue_value = os.environ.get("EXPERIMENT_RUN_WORKER_QUEUE")
    if not queue_value:
        raise RuntimeError("EXPERIMENT_RUN_WORKER_QUEUE is not set")
    arguments = sys.argv[1:]
    if arguments[:1] == ["--srun-shim"]:
        arguments = arguments[1:]
    request = _parse_srun(arguments)
    queue = Path(queue_value)
    pending, _claimed, results, ready = _paths(queue, request["node"])
    deadline = time.monotonic() + 60
    while not ready.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"persistent worker manager did not become ready on {request['node']}"
            )
        time.sleep(0.2)

    request_id = uuid.uuid4().hex
    cancel_dir = pending.parent / "cancelled"
    cancel_path = cancel_dir / f"{request_id}.cancel"

    def cancel_request(signum: int, _frame: object) -> None:
        """Mark the queued request cancelled when the shim receives a signal.

        Args:
            signum: Signal number delivered to the worker shim.
            _frame: Python signal frame supplied by the runtime. It is not read.

        Raises:
            SystemExit: Always, with status ``128 + signum``, after the cancel marker is
                touched.
        """
        cancel_dir.mkdir(parents=True, exist_ok=True)
        cancel_path.touch()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, cancel_request)
    signal.signal(signal.SIGINT, cancel_request)
    request_dir = pending
    request_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    request_path = request_dir / f"{request_id}.json"
    payload = {
        **request,
        "request_id": request_id,
        "env": {key: os.environ[key] for key in ENV_KEYS if key in os.environ},
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "stdout_path": os.readlink("/proc/self/fd/1"),
    }
    memory_bytes = _parse_memory_request(os.environ.get(_MEMORY_REQUEST_ENV))
    if memory_bytes is not None:
        payload["memory_bytes"] = memory_bytes
    # Write under a .tmp suffix, then rename: the manager globs *.json and must never read a partial request.
    temporary = request_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, request_path)

    result_path = results / f"{request_id}.json"
    while not result_path.is_file():
        time.sleep(1)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    return int(result["returncode"])


def _log_path(env: dict[str, str], cwd: str, argv: list[str]) -> Path:
    """Choose the log file for a dispatched worker.

    Args:
        env: Worker environment; ``OUT_DIR`` and ``LOG_DIR`` select a per-attempt log.
        cwd: Fallback directory for the default log name.
        argv: Worker command; a ``--out`` value is used when no attempt directory applies.

    Returns:
        The per-attempt log, the ``--out`` path, or ``experiment_run_worker_dispatch.log`` under ``cwd``.
    """
    out_dir = env.get("OUT_DIR")
    log_dir = env.get("LOG_DIR")
    if out_dir and log_dir and Path(out_dir).name.startswith("attempt"):
        attempt_dir = Path(out_dir)
        return Path(log_dir) / f"{attempt_dir.parent.name}__{attempt_dir.name}.log"
    for index, arg in enumerate(argv[:-1]):
        if arg == "--out":
            return Path(argv[index + 1])
    return Path(cwd) / "experiment_run_worker_dispatch.log"


def _write_result(results: Path, request_id: str, returncode: int) -> None:
    """Atomically record a worker's exit code for the waiting shim.

    Args:
        results: Directory holding result files.
        request_id: Request whose result is written as ``<request_id>.json``.
        returncode: Exit code of the worker process.
    """
    result_path = results / f"{request_id}.json"
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"returncode": returncode}), encoding="utf-8")
    os.replace(temporary, result_path)


def _gpu_device_for_request(payload: dict[str, Any], allocated_devices: list[str]) -> str | None:
    """Select the Slurm-visible GPU token requested by a worker.

    Args:
        payload: Parsed request with ``gpu_count`` and ``gpu_id``.
        allocated_devices: ``CUDA_VISIBLE_DEVICES`` tokens of the allocation, in order.

    Returns:
        The token at index ``gpu_id``, or ``None`` when the request needs no GPU.

    Raises:
        RuntimeError: If ``gpu_id`` is not within the visible devices.
    """
    if not payload["gpu_count"]:
        return None
    gpu_id = int(payload["gpu_id"])
    if gpu_id >= len(allocated_devices):
        raise RuntimeError(
            f"worker requested GPU binding {gpu_id}, but allocation exposes "
            f"{len(allocated_devices)} visible GPU(s)"
        )
    return allocated_devices[gpu_id]


def _launch(payload: dict[str, Any], results: Path) -> subprocess.Popen[bytes]:
    """Start a worker subprocess pinned to its CPUs and GPU, logging to a file.

    The child runs in a new session with ``RESUME_CHECKPOINT`` removed and
    ``CUDA_VISIBLE_DEVICES`` or ``ROCR_VISIBLE_DEVICES`` set to the selected GPU
    or removed for CPU work.

    Args:
        payload: Request with ``argv``, ``cwd``, ``env``, ``cpu_ids``, ``gpu_count``, and ``request_id``.
        results: Result directory; not used by this function.

    Returns:
        The running process, annotated with its log path and request ID.

    Raises:
        RuntimeError: If a GPU is requested but the manager has neither a
            ``CUDA_VISIBLE_DEVICES`` nor a ``ROCR_VISIBLE_DEVICES`` binding, or the
            requested index is not visible.
    """
    env = dict(os.environ)
    env.pop("RESUME_CHECKPOINT", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    env.update(payload["env"])
    env["SLURM_JOB_ID"] = str(payload.get("job_id", ""))
    cpu_ids = {int(value) for value in payload["cpu_ids"]}
    # Thread pools are sized from the cores this worker was granted, overriding any
    # value the requester or host environment carried, so the child cannot oversubscribe.
    env.update(thread_environment(len(cpu_ids)))
    if payload["gpu_count"]:
        gpu_env_var = "CUDA_VISIBLE_DEVICES"
        raw_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not raw_devices.strip():
            gpu_env_var = "ROCR_VISIBLE_DEVICES"
            raw_devices = os.environ.get("ROCR_VISIBLE_DEVICES", "")
        allocated_devices = [item.strip() for item in raw_devices.split(",") if item.strip()]
        if not allocated_devices:
            raise RuntimeError(
                "GPU worker manager has no Slurm CUDA_VISIBLE_DEVICES binding "
                "(and no ROCR_VISIBLE_DEVICES)"
            )
        selected_device = cast(str, _gpu_device_for_request(payload, allocated_devices))
        env[gpu_env_var] = selected_device
        # The child sees the selected device as logical device zero, but the variant
        # launcher re-exports GPU_ID, so pass the Slurm-visible token rather than an index.
        env["GPU_ID"] = selected_device
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("ROCR_VISIBLE_DEVICES", None)

    def apply_affinity() -> None:
        """Constrain the child process to its allocated CPU IDs."""
        os.sched_setaffinity(0, cpu_ids)

    stdout_path = str(payload.get("stdout_path", ""))
    if stdout_path.startswith("/"):
        log_path = Path(stdout_path)
    else:
        log_path = _log_path(env, payload["cwd"], payload["argv"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_stream = log_path.open("ab", buffering=0)
    try:
        process = subprocess.Popen(
            payload["argv"],
            cwd=payload["cwd"],
            env=env,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            # New process group so the manager's killpg cancels the whole worker tree.
            start_new_session=True,
            preexec_fn=apply_affinity,
        )
    finally:
        log_stream.close()
    process._experiment_run_log_path = str(log_path)  # type: ignore[attr-defined]
    process._experiment_run_request_id = str(payload["request_id"])  # type: ignore[attr-defined]
    return process


@dataclass(slots=True)
class _Running:
    """One child owned by this manager and the resources it holds until it exits."""

    process: subprocess.Popen[bytes]
    cpu_ids: frozenset[int]
    memory_bytes: int
    cancel_sent_at: float | None = None


@dataclass(frozen=True, slots=True)
class _Verdict:
    """Outcome of admission for one claimed request: ``admit``, ``defer`` or ``reject``."""

    action: str
    reason: str


def _parse_memory_request(value: str | None) -> int | None:
    """Parse the optional per-worker RAM budget a requester exports to its shim.

    Args:
        value: Raw ``EXPERIMENT_RUN_WORKER_MEMORY_BYTES`` text, or ``None`` when unset.

    Returns:
        The positive byte budget, or ``None`` when no budget was requested.

    Raises:
        ValueError: If the value is set but is not a positive integer.
    """
    if value is None or value.strip() == "":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{_MEMORY_REQUEST_ENV} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{_MEMORY_REQUEST_ENV} must be a positive integer")
    return parsed


def _admission_verdict(
    payload: dict[str, Any],
    *,
    running_cpus: frozenset[int],
    reserved_memory_bytes: int,
    memory_limit_bytes: int | None,
    memory_current_bytes: int | None,
    headroom_bytes: int,
) -> _Verdict:
    """Decide whether a claimed request may launch now, must wait, or can never run.

    A request whose CPUs overlap a running child waits, so granted cores are never
    shared. A request with a RAM budget waits while measured cgroup usage plus the
    budgets of running children leave less than the request inside the limit minus
    headroom. A budget above the limit minus headroom can never fit and is rejected, as
    is any request whose memory limit or usage was not measured (fail closed).

    Args:
        payload: Claimed request; ``cpu_ids`` is required and ``memory_bytes`` is optional.
        running_cpus: CPU IDs held by children this manager is still running.
        reserved_memory_bytes: Sum of RAM budgets of those children.
        memory_limit_bytes: Finite cgroup memory limit, or ``None`` when unmeasured.
        memory_current_bytes: Measured cgroup usage, or ``None`` when unmeasured.
        headroom_bytes: Memory kept back from every grant.

    Returns:
        The admission verdict with a short reason for the log.
    """
    raw_cpus = payload.get("cpu_ids")
    if not isinstance(raw_cpus, list) or not all(
        isinstance(cpu, int) and not isinstance(cpu, bool) for cpu in raw_cpus
    ):
        return _Verdict("reject", "invalid cpu_ids")
    cpus = frozenset(raw_cpus)
    requested = payload.get("memory_bytes")
    if requested is not None and (
        isinstance(requested, bool) or not isinstance(requested, int) or requested < 1
    ):
        return _Verdict("reject", "invalid memory request")
    if cpus & running_cpus:
        return _Verdict("defer", "cpu overlap with a running worker")
    if requested is None:
        return _Verdict("admit", "no memory budget requested")
    if memory_limit_bytes is None:
        return _Verdict("reject", "memory limit is unmeasured")
    usable = memory_limit_bytes - headroom_bytes
    if requested > usable:
        return _Verdict("reject", f"memory request exceeds usable limit {usable}")
    if memory_current_bytes is None:
        return _Verdict("reject", "memory usage is unmeasured")
    if requested > usable - memory_current_bytes - reserved_memory_bytes:
        return _Verdict("defer", "memory headroom is currently insufficient")
    return _Verdict("admit", "memory budget fits")


def _memory_usage() -> tuple[int | None, int | None]:
    """Read this manager's cgroup memory limit and current usage from live state.

    Returns:
        ``(limit_bytes, current_bytes)``; either is ``None`` when it cannot be measured.
    """
    try:
        inventory = read_inventory()
    except (OSError, ValueError):
        return None, None
    return inventory.memory_limit_bytes, inventory.memory_current_bytes


def _manager() -> int:
    """Run the persistent per-node manager until the allocation is done.

    Requests are admitted in arrival order. A request that cannot run yet stays queued
    in ``pending`` and is re-evaluated each loop; it is not resubmitted or retried.

    Returns:
        Zero when the allocation is done and no request remains.
    """
    queue_value = os.environ.get("EXPERIMENT_RUN_WORKER_QUEUE")
    node_value = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not queue_value or not job_id:
        raise RuntimeError("worker manager requires EXPERIMENT_RUN_WORKER_QUEUE and SLURM_JOB_ID")
    queue = Path(queue_value)
    pending, claimed, results, ready = _paths(queue, node_value)
    pending.mkdir(parents=True, exist_ok=True)
    claimed.mkdir(parents=True, exist_ok=True)
    completed = claimed.parent / "completed"
    completed.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    ready.parent.mkdir(parents=True, exist_ok=True)
    host_resources = available_resources()
    raw_memory_limit = host_resources["memory_limit_bytes"]
    ready_metadata = {
        "node": _host_key(node_value),
        "job_id": job_id,
        "cpu_ids": sorted(os.sched_getaffinity(0)),
        "memory_limit_bytes": raw_memory_limit if raw_memory_limit else None,
        "gpu_memory": gpu_memory_inventory(),
    }
    ready_tmp = ready.with_suffix(".tmp")
    ready_tmp.write_text(json.dumps(ready_metadata), encoding="utf-8")
    os.replace(ready_tmp, ready)
    print(
        "EXPERIMENT_RUN_NODE_MANAGER ready"
        f" host={_host_key(node_value)} job={job_id}"
        f" cpu_affinity={ready_metadata['cpu_ids']}"
        f" cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}",
        flush=True,
    )

    experiment_run_out = Path(os.environ["EXPERIMENT_RUN_OUT_DIR"])
    done_marker = Path(
        os.environ.get(
            "EXPERIMENT_RUN_ALLOCATION_DONE_MARKER",
            str(
                ExperimentRunArtifactLayout(experiment_run_out).root_file(
                    "allocation_controller.exit"
                )
            ),
        )
    )
    cancelled = claimed.parent / "cancelled"
    cancelled.mkdir(parents=True, exist_ok=True)
    running: dict[str, _Running] = {}
    waiting: dict[str, tuple[Path, dict[str, Any]]] = {}
    headroom_bytes = Headroom().memory_bytes

    def handle(request_path: Path, payload: dict[str, Any]) -> bool:
        """Launch, refuse, or close one queued request; return ``False`` to keep it waiting.

        Args:
            request_path: Pending request file, still in the pending directory.
            payload: Parsed request for that file.

        Returns:
            ``True`` once the request is launched or closed, ``False`` when it must wait.
        """
        request_id = str(payload["request_id"])
        claimed_path = claimed / request_path.name
        if (cancelled / f"{request_id}.cancel").exists():
            # The shim that owned this request was cancelled while it was queued and has
            # already exited, so nothing is launched and the request is closed out.
            os.replace(request_path, claimed_path)
            print(
                f"EXPERIMENT_RUN_NODE_CANCELLED_BEFORE_LAUNCH request={request_id}",
                flush=True,
            )
            _write_result(results, request_id, _CANCELLED_BEFORE_LAUNCH_RETURNCODE)
            os.replace(claimed_path, completed / claimed_path.name)
            return True
        memory_limit: int | None = None
        memory_current: int | None = None
        if payload.get("memory_bytes") is not None:
            memory_limit, memory_current = _memory_usage()
        verdict = _admission_verdict(
            payload,
            running_cpus=frozenset().union(*(entry.cpu_ids for entry in running.values())),
            reserved_memory_bytes=sum(entry.memory_bytes for entry in running.values()),
            memory_limit_bytes=memory_limit,
            memory_current_bytes=memory_current,
            headroom_bytes=headroom_bytes,
        )
        if verdict.action == "defer":
            return False
        os.replace(request_path, claimed_path)
        if verdict.action == "reject":
            print(
                f"EXPERIMENT_RUN_NODE_ADMISSION_REFUSED request={request_id}"
                f" reason={verdict.reason}",
                file=sys.stderr,
                flush=True,
            )
            _write_result(results, request_id, 127)
            os.replace(claimed_path, completed / claimed_path.name)
            return True
        print(
            f"EXPERIMENT_RUN_NODE_DISPATCH request={request_id}"
            f" cpus={payload['cpu_ids']} gpu={bool(payload['gpu_count'])}"
            f" gpu_id={payload['gpu_id']}"
            f" argv={shlex.join(payload['argv'])}",
            flush=True,
        )
        try:
            process = _launch(payload, results)
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                f"EXPERIMENT_RUN_NODE_LAUNCH_FAILED request={request_id} error={exc}",
                file=sys.stderr,
                flush=True,
            )
            _write_result(results, request_id, 127)
            os.replace(claimed_path, completed / claimed_path.name)
            return True
        running[request_id] = _Running(
            process=process,
            cpu_ids=frozenset(int(cpu) for cpu in payload["cpu_ids"]),
            memory_bytes=int(payload.get("memory_bytes") or 0),
        )
        return True

    while True:
        for request_path in sorted(pending.glob("*.json")):
            if request_path.name in waiting:
                continue
            try:
                payload = json.loads(request_path.read_text(encoding="utf-8"))
                if _host_key(str(payload["node"])) != _host_key(node_value):
                    continue
            except (OSError, KeyError, json.JSONDecodeError):
                continue
            waiting[request_path.name] = (request_path, payload)

        for name, (request_path, payload) in list(waiting.items()):
            try:
                finished = handle(request_path, payload)
            except OSError:
                # The request file disappeared or could not be claimed; it is dropped.
                finished = True
            if finished:
                del waiting[name]

        for request_id, entry in list(running.items()):
            process = entry.process
            cancel_path = cancelled / f"{request_id}.cancel"
            if cancel_path.exists() and entry.cancel_sent_at is None and process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                entry.cancel_sent_at = time.monotonic()
            elif (
                entry.cancel_sent_at is not None
                and time.monotonic() - entry.cancel_sent_at >= 60
                and process.poll() is None
            ):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            returncode = process.poll()
            if returncode is None:
                continue
            _write_result(results, request_id, returncode)
            claimed_path = claimed / f"{request_id}.json"
            os.replace(claimed_path, completed / claimed_path.name)
            print(
                f"EXPERIMENT_RUN_NODE_COMPLETE request={request_id} exit={returncode}",
                flush=True,
            )
            del running[request_id]

        if (
            done_marker.exists()
            and not running
            and not waiting
            and not list(pending.glob("*.json"))
        ):
            return 0
        time.sleep(0.5)


def main() -> int:
    """Run the persistent worker manager or one Slurm request shim.

    Returns:
        Exit status from the manager or dispatched worker request.
    """
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manager", action="store_true")
    group.add_argument("--srun-shim", action="store_true")
    args, remaining = parser.parse_known_args()
    if args.manager:
        return _manager()
    sys.argv = [sys.argv[0], *remaining]
    return _request()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"experiment run worker dispatch error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(127) from exc
