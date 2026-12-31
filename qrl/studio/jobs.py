"""Managed background job runner for QRL Studio with a strict command allow-list."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock, Thread
from typing import Any

import psutil

from artifacts.atomic import exclusive_file_lock, write_json_atomic
from artifacts.invariants import require, require_present
from experiments.runs.run_admission import validate_admission_receipt
from qrl.studio.resource_monitor import HostGpuMonitor

_ALLOWED_KINDS = frozenset(
    {
        "doctor",
        "config_validate",
        "study_validate",
        "mt5_history",
        "train",
        "evaluate",
        "pytest",
    }
)


def _utc_now() -> str:
    """Return the current UTC timestamp as an ISO-8601 string.

    Returns:
        ISO-8601 UTC timestamp string.
    """
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class StudioJob:
    """State and bounded log output for one Studio-managed background command."""

    job_id: str
    kind: str
    command: list[str]
    status: str = "queued"
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    exit_code: int | None = None
    required_outputs: tuple[Path, ...] = ()
    request_id: str | None = None
    owner_pid: int | None = None
    target_steps: int | None = None
    target_seeds: tuple[int, ...] = ()
    gpu_sample_interval_seconds: float | None = None
    log_lines: deque[str] = field(default_factory=lambda: deque(maxlen=2000))

    def to_dict(self, *, include_logs: bool = False) -> dict[str, Any]:
        """Serialize job metadata (and optionally log lines) to JSON.

        Args:
            include_logs: Whether to include captured stdout/stderr lines.

        Returns:
            JSON-compatible dictionary describing the job.
        """
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "command": list(self.command),
            "status": self.status,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "exit_code": self.exit_code,
            "log_count": len(self.log_lines),
            "required_outputs": [str(path) for path in self.required_outputs],
            "request_id": self.request_id,
            "owner_pid": self.owner_pid,
            "target_steps": self.target_steps,
            "target_seeds": list(self.target_seeds),
            "gpu_sample_interval_seconds": self.gpu_sample_interval_seconds,
        }
        if include_logs:
            payload["log_lines"] = list(self.log_lines)
        return payload


@dataclass(frozen=True)
class AdmittedJob:
    """A scoped command issued by a trusted local study admission provider."""

    kind: str
    args: tuple[str, ...]
    required_outputs: tuple[Path, ...]
    receipt_path: Path
    identity: dict[str, Any]
    required_gates: dict[str, str]
    target_steps: int | None = None
    target_seeds: tuple[int, ...] = ()
    resource_request: dict[str, Any] | None = None
    gpu_sample_interval_seconds: float | None = None


def command_identity(kind: str, args: Sequence[str], outputs: Sequence[Path]) -> str:
    """Hash the command and output contract bound by an admission receipt.

    Args:
        kind: Allow-listed job kind.
        args: Ordered command arguments.
        outputs: Ordered output paths required by the job.

    Returns:
        SHA-256 digest binding the kind, arguments and outputs.
    """
    data = [kind, list(args), [str(path) for path in outputs]]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def admission_preview_id(job: AdmittedJob) -> str:
    """Bind the preview to the resolved command, identity, gates and receipt.

    Args:
        job: Resolved admission with its receipt path and output contract.

    Returns:
        Digest of the job contract and current receipt bytes.
    """
    payload = {
        "identity": job.identity,
        "kind": job.kind,
        "args": job.args,
        "outputs": [str(path) for path in job.required_outputs],
        "gates": job.required_gates,
        "target_steps": job.target_steps,
        "target_seeds": job.target_seeds,
        "resource_request": job.resource_request,
        "gpu_sample_interval_seconds": job.gpu_sample_interval_seconds,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded + job.receipt_path.read_bytes()).hexdigest()


def validate_local_admission(
    root: Path, receipt: Path, identity: dict[str, Any], gates: dict[str, str]
) -> None:
    """Validate the shared receipt contract without reading evidence outside the workspace.

    Args:
        root: Repository root containing the receipt and evidence.
        receipt: Admission receipt to validate.
        identity: Expected study, source, data and command identities.
        gates: Gate results required by the admission contract.
    """
    root = root.resolve()
    receipt = receipt.resolve()
    require(receipt.is_relative_to(root), "receipt escapes repository")
    try:
        document = json.loads(receipt.read_text(encoding="utf-8"))
        for gate in gates:
            path = (root / document["evidence"][gate]["path"]).resolve()
            require(path.is_relative_to(root), "admission evidence escapes repository")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("admission evidence is unavailable") from exc
    validate_admission_receipt(
        receipt, expected_identity=identity, required_gates=gates, evidence_root=root
    )


def _output_present(path: Path, kind: str) -> bool:
    """Check for the expected output envelope before reporting an unverified result.

    Args:
        path: Required output file or directory.
        kind: Job kind that determines the expected manifest layout.

    Returns:
        Whether the required nonempty files are present.
    """
    if path.is_file():
        return path.stat().st_size > 0
    if not path.is_dir():
        return False
    if kind == "evaluate":
        return all(
            (path / name).is_file() and (path / name).stat().st_size > 0
            for name in ("evaluation_manifest.json", "reanalysis_manifest.json")
        )
    if kind == "train":
        manifests = list(path.glob("*/run_manifest.json")) + list(
            path.glob("*/seeds/seed*/run_manifest.json")
        )
        return bool(manifests) and all(file.stat().st_size > 0 for file in manifests)
    return False


def _build_allowlisted_command(kind: str, args: Sequence[str]) -> list[str]:
    """Translate an allow-listed job kind and arguments into an explicit argv list.

    Args:
        kind: Curated job identifier from ``_ALLOWED_KINDS``.
        args: Additional CLI arguments passed directly without shell evaluation.

    Returns:
        Argv list suitable for ``subprocess.Popen(..., shell=False)``.

    Raises:
        InvariantViolationError: If ``kind`` is not allow-listed or args contain invalid types.
    """
    require(kind in _ALLOWED_KINDS, "unsupported studio job kind", context={"kind": kind})
    clean_args = [str(item) for item in args]
    require(
        all("\x00" not in item for item in clean_args),
        "job arguments must not contain NUL bytes",
    )
    py = sys.executable
    if kind == "doctor":
        return [py, "-m", "qrl.cli", "doctor", *clean_args]
    if kind == "config_validate":
        return [py, "-m", "qrl.cli", "config", "validate", *clean_args]
    if kind == "study_validate":
        return [py, "-m", "qrl.cli", "study", "validate", *clean_args]
    if kind == "mt5_history":
        return [py, "-m", "integrations.mt5.historical", *clean_args]
    if kind == "train":
        return [py, "-m", "training.cli", *clean_args]
    if kind == "evaluate":
        return [py, "-m", "evaluation.cli", *clean_args]
    return [py, "-m", "pytest", "-q", *clean_args]


class StudioJobManager:
    """Thread-safe registry for background subprocesses launched by QRL Studio."""

    def __init__(self, repo_root: Path, *, max_jobs: int = 100) -> None:
        """Initialize the job manager anchored at ``repo_root``.

        Args:
            repo_root: Repository root used as working directory for subprocesses.
            max_jobs: Maximum number of retained job records.
        """
        require(max_jobs > 0, "max_jobs must be positive", context={"max_jobs": max_jobs})
        self._repo_root = repo_root.resolve()
        self._max_jobs = max_jobs
        self._jobs: dict[str, StudioJob] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._gpu_monitors: dict[str, HostGpuMonitor] = {}
        self._lock = Lock()
        self._receipt_dir = self._repo_root / "logs" / "studio" / "jobs"
        self._recover_receipts()

    def _receipt_path(self, job_id: str) -> Path:
        """Locate the durable receipt for a validated job identifier.

        Args:
            job_id: Identifier stored in the job record.

        Returns:
            JSON receipt path under the Studio job directory.
        """
        require(bool(re.fullmatch(r"[a-f0-9]{12}|[a-zA-Z0-9_-]+", job_id)), "invalid job ID")
        return self._receipt_dir / f"{job_id}.json"

    def _persist(self, job: StudioJob) -> None:
        """Atomically store a bounded receipt before dispatch and at state changes.

        Args:
            job: Current job state, including the bounded log buffer.
        """
        write_json_atomic(
            self._receipt_path(job.job_id),
            {"schema": "studio-job-v1", **job.to_dict(include_logs=True)},
            default=None,
            new_file_mode=0o600,
        )

    def _recover_receipts(self) -> None:
        """Read receipts without replaying any queued or running command."""
        if not self._receipt_dir.is_dir():
            return
        for path in sorted(self._receipt_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or path.stem in self._jobs:
                    continue
                if payload.get("schema") != "studio-job-v1" or payload["job_id"] != path.stem:
                    continue
                job = StudioJob(
                    job_id=payload["job_id"],
                    kind=payload["kind"],
                    command=payload["command"],
                    status=payload["status"],
                    started_at_utc=payload.get("started_at_utc"),
                    finished_at_utc=payload.get("finished_at_utc"),
                    exit_code=payload.get("exit_code"),
                    required_outputs=tuple(Path(p) for p in payload.get("required_outputs", [])),
                    request_id=payload.get("request_id"),
                    owner_pid=payload.get("owner_pid"),
                    target_steps=payload.get("target_steps"),
                    target_seeds=tuple(payload.get("target_seeds", ())),
                    gpu_sample_interval_seconds=payload.get("gpu_sample_interval_seconds"),
                )
                job.log_lines.extend(str(line)[:4096] for line in payload.get("log_lines", []))
                if job.status in {"queued", "running", "canceling"}:
                    # An interrupted process may still exist. Never redispatch it.
                    alive = False
                    if type(job.owner_pid) is int and job.owner_pid > 0:
                        try:
                            alive = psutil.pid_exists(job.owner_pid)
                        except (OSError, psutil.Error):
                            # An unobservable owner must not be declared stopped.
                            alive = True
                    job.status = "unknown" if alive else "interrupted"
                    job.log_lines.append(
                        "[studio] Previous dispatch state is unverified; no retry made."
                    )
                    if not alive:
                        job.finished_at_utc = _utc_now()
                        self._persist(job)
                self._jobs[job.job_id] = job
            except (OSError, UnicodeError, ValueError, TypeError, KeyError):
                continue

    def _prune_terminal_jobs(self) -> None:
        """Bound retained terminal records without dropping active or uncertain jobs."""
        for job_id, job in list(self._jobs.items()):
            if len(self._jobs) <= self._max_jobs:
                break
            if job.status not in {"queued", "running", "canceling", "unknown"}:
                self._jobs.pop(job_id)
                self._processes.pop(job_id, None)

    def launch(
        self,
        kind: str,
        args: Sequence[str] = (),
        *,
        required_outputs: Sequence[Path] = (),
        request_id: str | None = None,
    ) -> StudioJob:
        """Validate and launch an allow-listed background job.

        Args:
            kind: Curated job identifier.
            args: Optional CLI arguments forwarded without a shell.
            required_outputs: New files that must exist for a training or evaluation result.
            request_id: Optional stable request key for idempotent submission.

        Returns:
            Newly registered :class:`StudioJob`.
        """
        require(
            kind in {"doctor", "config_validate", "study_validate"} and not args,
            "Job requires a verified admission and a scoped dispatcher.",
        )
        return self._launch(kind, args, required_outputs=required_outputs, request_id=request_id)

    def validate_admitted(self, job: AdmittedJob, *, draft_sha256: str, config_sha256: str) -> None:
        """Validate a provider's receipt without starting a process.

        Args:
            job: Resolved command and admission receipt.
            draft_sha256: Digest of the draft requested by the caller.
            config_sha256: Digest of the resolved configuration for that draft.
        """
        require(job.kind in {"train", "evaluate"}, "unsupported admitted job")
        require(
            job.receipt_path.resolve().is_relative_to(self._repo_root), "receipt escapes repository"
        )
        require(
            all(
                job.identity.get(key)
                for key in ("study_id", "source_commit", "data_manifest_sha256")
            )
            and job.identity.get("draft_sha256") == draft_sha256
            and job.identity.get("config_sha256") == config_sha256
            and job.identity.get("period_role") == "development_validation"
            and job.identity.get("command_sha256")
            == command_identity(job.kind, job.args, job.required_outputs),
            "admission does not match the requested draft",
        )
        validate_local_admission(
            self._repo_root, job.receipt_path, job.identity, job.required_gates
        )

    def launch_registered(
        self, request: dict[str, Any], *, preview_id: str, request_id: str | None
    ) -> StudioJob:
        """Resolve the operator registration again immediately before dispatch.

        Args:
            request: Registered action, study and revision identifiers.
            preview_id: Digest returned by the previously reviewed preview.
            request_id: Idempotency key required for an admitted dispatch.

        Returns:
            Existing or newly registered job for the request.
        """
        from .admission import resolve_registered_action

        job, draft_hash, config_hash = resolve_registered_action(self._repo_root, request)
        self.validate_admitted(job, draft_sha256=draft_hash, config_sha256=config_hash)
        require(preview_id == admission_preview_id(job), "registered preview changed")
        require(bool(request_id), "admitted jobs require an idempotency key")
        return self._launch(
            job.kind,
            job.args,
            required_outputs=job.required_outputs,
            request_id=request_id,
            target_steps=job.target_steps,
            target_seeds=job.target_seeds,
            gpu_sample_interval_seconds=job.gpu_sample_interval_seconds,
        )

    def _launch(
        self,
        kind: str,
        args: Sequence[str] = (),
        *,
        required_outputs: Sequence[Path] = (),
        request_id: str | None = None,
        target_steps: int | None = None,
        target_seeds: tuple[int, ...] = (),
        gpu_sample_interval_seconds: float | None = None,
    ) -> StudioJob:
        """Register a validated command and persist its receipt before starting.

        Args:
            kind: Allow-listed job kind.
            args: Ordered CLI arguments for the selected kind.
            required_outputs: Paths that must exist for the job to complete.
            request_id: Optional idempotency key for dispatch deduplication.
            target_steps: Expected transition count, when known.
            target_seeds: Expected training seeds, when applicable.
            gpu_sample_interval_seconds: Optional host GPU observation interval.

        Returns:
            Registered job state for the matching or newly dispatched request.
        """
        argv = _build_allowlisted_command(kind, args)
        outputs = tuple((self._repo_root / path).resolve() for path in required_outputs)
        require(
            kind not in {"train", "evaluate"} or bool(outputs),
            "training and evaluation require an output contract",
        )
        require(
            all(path.is_relative_to(self._repo_root) for path in outputs),
            "output escapes repository",
        )
        require(
            request_id is None or (isinstance(request_id, str) and 0 < len(request_id) <= 128),
            "request ID must contain 1 to 128 characters",
        )
        job_id = uuid.uuid4().hex[:12]
        job = StudioJob(
            job_id=job_id,
            kind=kind,
            command=argv,
            status="queued",
            required_outputs=outputs,
            request_id=request_id,
            owner_pid=os.getpid(),
            target_steps=target_steps,
            target_seeds=target_seeds,
            gpu_sample_interval_seconds=gpu_sample_interval_seconds,
        )
        with self._lock, exclusive_file_lock(self._receipt_dir / ".dispatch.lock"):
            if request_id is not None:
                # Check durable records under the dispatch lock, including other managers.
                for path in self._receipt_dir.glob("*.json"):
                    try:
                        saved = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, UnicodeError, ValueError) as exc:
                        raise ValueError(
                            "Unreadable job receipt prevents safe deduplication."
                        ) from exc
                    require(
                        isinstance(saved, dict) and saved.get("schema") == "studio-job-v1",
                        "Invalid job receipt prevents safe deduplication.",
                    )
                    if saved.get("request_id") != request_id:
                        continue
                    require(
                        saved.get("kind") == kind
                        and saved.get("command") == argv
                        and saved.get("required_outputs") == [str(path) for path in outputs],
                        "request ID already belongs to a different job",
                    )
                    existing = self._jobs.get(saved["job_id"])
                    if existing is None:
                        self._recover_receipts()
                        existing = self._jobs.get(saved["job_id"])
                    return require_present(existing, "existing job receipt could not be recovered")
            require(all(not path.exists() for path in outputs), "required outputs must be new")
            self._persist(job)
            self._jobs[job_id] = job
            self._prune_terminal_jobs()
        try:
            Thread(target=self._run_job, args=(job,), daemon=True).start()
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.finished_at_utc = _utc_now()
                job.log_lines.append(f"[studio-error] dispatch failed: {exc}")
                self._persist(job)
            raise
        return job

    def _run_job(self, job: StudioJob) -> None:
        """Execute ``job`` with merged stdout/stderr captured into its bounded log buffer.

        Args:
            job: Registered job record to execute.
        """
        try:
            with self._lock:
                if job.status == "canceled":
                    return
                job.status = "running"
                job.started_at_utc = _utc_now()
                self._persist(job)
                proc = subprocess.Popen(
                    job.command,
                    cwd=self._repo_root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    shell=False,
                )
                self._processes[job.job_id] = proc
                if job.kind == "train" and job.gpu_sample_interval_seconds is not None:
                    try:
                        monitor = HostGpuMonitor(job.gpu_sample_interval_seconds)
                        monitor.start()
                        self._gpu_monitors[job.job_id] = monitor
                    except (RuntimeError, ValueError):
                        job.log_lines.append("[studio] GPU observation unavailable.")
            if proc.stdout is not None:
                for index, line in enumerate(proc.stdout, start=1):
                    with self._lock:
                        job.log_lines.append(line.rstrip("\r\n")[:4096])
                        if index % 100 == 0:
                            try:
                                self._persist(job)
                            except OSError:
                                job.log_lines.append("[studio] Could not update job receipt.")
            code = proc.wait()
            with self._lock:
                job.exit_code = code
                if job.status == "canceling":
                    job.status = "canceled"
                elif job.status != "canceled":
                    if code != 0:
                        job.status = "failed"
                    elif (
                        not any(line.strip() for line in job.log_lines)
                        or (job.kind in {"train", "evaluate"} and not job.required_outputs)
                        or any(not _output_present(path, job.kind) for path in job.required_outputs)
                    ):
                        job.status = "incomplete"
                        job.log_lines.append("[studio] Output contract was not satisfied.")
                    elif job.kind in {"train", "evaluate"}:
                        job.status = "unverified"
                        job.log_lines.append(
                            "[studio] Output exists; scientific evidence has not been validated."
                        )
                    else:
                        job.status = "succeeded"
                job.finished_at_utc = _utc_now()
                self._processes.pop(job.job_id, None)
                self._persist(job)
        except Exception as exc:
            with self._lock:
                job.log_lines.append(f"[studio-error] {type(exc).__name__}: {exc}")
                job.exit_code = -1
                if job.status == "canceling":
                    job.status = "canceled"
                elif job.status != "canceled":
                    job.status = "failed"
                job.finished_at_utc = _utc_now()
                self._processes.pop(job.job_id, None)
                self._persist(job)
        finally:
            with self._lock:
                finished_monitor = self._gpu_monitors.pop(job.job_id, None)
            if finished_monitor is not None:
                finished_monitor.stop()

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return metadata snapshots for all retained jobs, newest first.

        Returns:
            List of serialized job metadata dictionaries.
        """
        with self._lock:
            snapshots = []
            for job in reversed(list(self._jobs.values())):
                proc = self._processes.get(job.job_id)
                monitor = self._gpu_monitors.get(job.job_id)
                state = (
                    "unverified" if proc is None else "running" if proc.poll() is None else "exited"
                )
                snapshots.append(
                    {
                        **job.to_dict(include_logs=False),
                        "worker_process": {
                            "status": state,
                            "pid": proc.pid if proc is not None else None,
                        },
                        "worker_gpu_sample": monitor.latest()
                        if monitor is not None and state == "running"
                        else None,
                    }
                )
            return snapshots

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return full job metadata and captured log lines for ``job_id``.

        Args:
            job_id: Job identifier returned by :meth:`launch`.

        Returns:
            Serialized job dictionary with logs, or ``None`` if unknown.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                self._recover_receipts()
                job = self._jobs.get(job_id)
            result = None if job is None else job.to_dict(include_logs=True)
            self._prune_terminal_jobs()
            return result

    def cancel_job(self, job_id: str) -> bool:
        """Terminate a running job if present.

        Args:
            job_id: Job identifier to cancel.

        Returns:
            ``True`` if the job existed and cancellation was initiated.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if (
                job is None
                or job.status not in {"queued", "running"}
                or job.owner_pid != os.getpid()
            ):
                return False
            proc = self._processes.get(job_id)
            if proc is None:
                job.status = "canceled"
                job.finished_at_utc = _utc_now()
            else:
                job.status = "canceling"
            self._persist(job)
            if proc is not None and proc.poll() is None:
                proc.terminate()
            return True

    def parse_job_metrics(self, job_id: str) -> dict[str, Any] | None:
        """Extract numeric training curves from captured job logs for live plotting.

        Args:
            job_id: Job identifier returned by :meth:`launch`.

        Returns:
            Dictionary with ``points`` list and latest status, or ``None`` if unknown.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            lines = list(job.log_lines)
            status = job.status

        kv_pattern = re.compile(
            r"(total_timesteps|timesteps|ep_rew_mean|policy_gradient_loss|policy_loss|"
            r"value_loss|entropy_loss|approx_kl|eval_sharpe)\s*[:=|]\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
            re.IGNORECASE,
        )
        points: list[dict[str, float]] = []
        current: dict[str, float] = {}
        for line in lines:
            matches = kv_pattern.findall(line)
            if not matches:
                continue
            for raw_k, raw_v in matches:
                key = raw_k.lower()
                if key == "policy_gradient_loss":
                    key = "policy_loss"
                if key == "total_timesteps":
                    key = "timesteps"
                try:
                    current[key] = float(raw_v)
                except ValueError:
                    continue
            if "timesteps" in current and len(current) >= 2:
                points.append(dict(current))
                current = {}
        if current and len(current) >= 1:
            points.append(current)
        return {
            "job_id": job_id,
            "status": status,
            "point_count": len(points),
            "points": points[-200:],
        }
