from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_LAYOUT_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}\Z")


def _validate_layout_component(value: str, label: str) -> str:
    """Return ``value`` if it is a safe single path component.

    Args:
        value: Candidate name: 1-200 characters, starting alphanumeric, then ``[A-Za-z0-9_.-]``.
        label: Name of the field, used in the error message.

    Returns:
        The unchanged ``value``.

    Raises:
        ValueError: If ``value`` is not a string or does not match the allowed pattern.
    """
    if not isinstance(value, str) or not _LAYOUT_COMPONENT.fullmatch(value):
        raise ValueError(f"unsafe {label}: {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class ArtifactLayout:
    """Resolve canonical paths for run, evaluation, research, and report artifacts."""

    root: Path

    def runs(self) -> Path:
        """Return the directory containing ordinary run artifacts.

        Returns:
            ``<root>/runs``.
        """
        return self.root / "runs"

    def run(self, run_id: str) -> Path:
        """Resolve the directory for one run without creating it.

        Args:
            run_id: Safe path component identifying the run.

        Returns:
            The run artifact directory.

        Raises:
            ValueError: If ``run_id`` is not a safe path component.
        """
        return self.runs() / _validate_layout_component(run_id, "run id")

    def timestamped_run(self, name: str, *, timestamp: datetime | None = None) -> Path:
        """Build the established timestamped run path without creating it.

        Args:
            name: Safe path component appended after the timestamp.
            timestamp: Local time to embed; defaults to the current local time.

        Returns:
            ``<root>/<YYYYmmdd_HHMMSS_microseconds>_<name>``.

        Raises:
            ValueError: If ``name`` is not a safe path component.
        """
        _validate_layout_component(name, "run name")
        created_at = timestamp or datetime.now()
        timestamp_text = created_at.strftime("%Y%m%d_%H%M%S_%f")
        return self.root / f"{timestamp_text}_{name}"

    def experiment_runs(self) -> Path:
        """Return the root directory for experiment-run artifacts.

        Returns:
            ``<root>/experiment_runs``.
        """
        return self.root / "experiment_runs"

    def experiment_run(self, experiment_run_id: str) -> Path:
        """Resolve one named experiment-run directory.

        Args:
            experiment_run_id: Safe identifier assigned to the experiment run.

        Returns:
            The directory holding that experiment run.

        Raises:
            ValueError: If ``experiment_run_id`` is not a safe path component.
        """
        return self.experiment_runs() / _validate_layout_component(
            experiment_run_id, "experiment run id"
        )

    def gpu_experiment_run(self, experiment_run_id: str) -> ExperimentRunArtifactLayout:
        """Resolve the layout of one GPU experiment run below ``gpu_experiment_runs``.

        Args:
            experiment_run_id: Run identifier: 1-101 characters of ``[A-Za-z0-9_-]``, starting alphanumeric.

        Returns:
            Named-path layout rooted at that run's directory.

        Raises:
            ValueError: If ``experiment_run_id`` does not match the allowed pattern.
        """
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", experiment_run_id):
            raise ValueError(f"unsafe experiment run id: {experiment_run_id!r}")
        return ExperimentRunArtifactLayout(self.root / "gpu_experiment_runs" / experiment_run_id)

    def evaluation(self, evaluation_id: str) -> Path:
        """Resolve the directory for one evaluation result.

        Args:
            evaluation_id: Safe evaluation identifier.

        Returns:
            The evaluation artifact directory.

        Raises:
            ValueError: If ``evaluation_id`` is not a safe path component.
        """
        return self.root / "evaluation" / _validate_layout_component(evaluation_id, "evaluation id")

    def research(self) -> Path:
        """Return the directory reserved for research artifacts.

        Returns:
            ``<root>/research``.
        """
        return self.root / "research"

    def reports(self) -> Path:
        """Return the directory reserved for generated reports.

        Returns:
            ``<root>/reports``.
        """
        return self.root / "reports"


@dataclass(frozen=True, slots=True)
class ExperimentRunArtifactLayout:
    """Named artifact paths for an experiment run, preserving its established on-disk layout."""

    root: Path

    @property
    def manifest(self) -> Path:
        """Return the path to the experiment-run manifest.

        Returns:
            ``<root>/experiment_run.json``.
        """
        return self.root / "experiment_run.json"

    @property
    def controller_lock(self) -> Path:
        """Return the controller lock-file path.

        Returns:
            ``<root>/controller.lock``.
        """
        return self.root / "controller.lock"

    @property
    def logs(self) -> Path:
        """Return the directory containing controller and worker logs.

        Returns:
            ``<root>/logs``.
        """
        return self.root / "logs"

    @property
    def worker_logs(self) -> Path:
        """Return the directory containing per-worker logs.

        Returns:
            ``<root>/logs/workers``.
        """
        return self.logs / "workers"

    @property
    def failure_logs(self) -> Path:
        """Return the directory containing failed-attempt logs.

        Returns:
            ``<root>/logs/failures``.
        """
        return self.logs / "failures"

    @property
    def runs(self) -> Path:
        """Return the directory containing run-level outputs.

        Returns:
            ``<root>/runs``.
        """
        return self.root / "runs"

    @property
    def markers(self) -> Path:
        """Return the directory containing completion markers.

        Returns:
            ``<root>/markers``.
        """
        return self.root / "markers"

    @property
    def reports(self) -> Path:
        """Return the directory containing experiment reports.

        Returns:
            ``<root>/reports``.
        """
        return self.root / "reports"

    @property
    def source_snapshot(self) -> Path:
        """Return the path to the archived source snapshot.

        Returns:
            ``<root>/source_snapshot.zip``.
        """
        return self.root / "source_snapshot.zip"

    @property
    def queue(self) -> Path:
        """Return the path to the append-only work queue.

        Returns:
            ``<root>/queue.jsonl``.
        """
        return self.root / "queue.jsonl"

    def report(self, name: str) -> Path:
        """Resolve a named report file below the reports directory.

        Args:
            name: Safe report filename.

        Returns:
            The report path.

        Raises:
            ValueError: If ``name`` is not a bare file name.
        """
        return self._named_file(self.reports, name, "report")

    def root_file(self, name: str) -> Path:
        """Resolve a named artifact file directly below the run root.

        Args:
            name: Safe artifact filename.

        Returns:
            The artifact path.

        Raises:
            ValueError: If ``name`` is not a bare file name.
        """
        return self._named_file(self.root, name, "artifact")

    def log(self, name: str) -> Path:
        """Resolve a named controller log below the logs directory.

        Args:
            name: Safe log filename.

        Returns:
            The log path.

        Raises:
            ValueError: If ``name`` is not a bare file name.
        """
        return self._named_file(self.logs, name, "log")

    def worker_log(self, run_key: str, attempt: int) -> Path:
        """Resolve the log for one worker attempt.

        Args:
            run_key: Stable key for the work item.
            attempt: Positive attempt number.

        Returns:
            The worker log path.

        Raises:
            ValueError: If ``run_key`` is unsafe or ``attempt`` is not a positive ``int``.
        """
        self._validate_run_key(run_key)
        self._validate_attempt(attempt)
        return self.worker_logs / f"{run_key}__attempt{attempt}.log"

    def attempt(self, run_key: str, attempt: int) -> Path:
        """Resolve the artifact directory for one run attempt.

        Args:
            run_key: Stable key for the work item.
            attempt: Positive attempt number.

        Returns:
            The attempt directory.

        Raises:
            ValueError: If ``run_key`` is unsafe or ``attempt`` is not a positive ``int``.
        """
        self._validate_run_key(run_key)
        self._validate_attempt(attempt)
        return self.runs / "attempts" / run_key / f"attempt{attempt}"

    def run_attempts(self, run_key: str) -> Path:
        """Return the directory containing attempts for one work item.

        Args:
            run_key: Stable key for the work item.

        Returns:
            The work item's attempt directory.

        Raises:
            ValueError: If ``run_key`` is unsafe.
        """
        self._validate_run_key(run_key)
        return self.runs / "attempts" / run_key

    def completion_marker(self, run_key: str) -> Path:
        """Resolve the completion marker for one work item.

        Args:
            run_key: Stable key for the work item.

        Returns:
            The completion marker path.

        Raises:
            ValueError: If ``run_key`` is unsafe.
        """
        self._validate_run_key(run_key)
        return self.markers / f"{run_key}.done"

    def bootstrap_checkpoint(self, run_key: str) -> Path:
        """Resolve the bootstrap checkpoint path for one work item.

        Args:
            run_key: Stable key for the work item.

        Returns:
            The checkpoint archive path.

        Raises:
            ValueError: If ``run_key`` is unsafe.
        """
        self._validate_run_key(run_key)
        return self.root / "bootstrap_checkpoints" / f"{run_key}.zip"

    def resolve_recorded_path(self, value: str | Path) -> Path:
        """Resolve a manifest path without allowing it to escape the experiment run root.

        Args:
            value: Absolute path, or a path relative to the experiment run root.

        Returns:
            The fully resolved (symlinks followed) absolute path.

        Raises:
            ValueError: If the resolved path is outside the experiment run root.
        """
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        # resolve() follows symlinks, so a link inside the root cannot point outside it.
        resolved_root = self.root.resolve()
        resolved_candidate = candidate.resolve()
        if not resolved_candidate.is_relative_to(resolved_root):
            raise ValueError("recorded experiment run path escapes its experiment run directory")
        return resolved_candidate

    def recovery_checkpoint(self, value: str | Path) -> Path:
        """Resolve a recorded checkpoint only when it remains inside this experiment run.

        Args:
            value: Recorded checkpoint path, absolute or relative to the run root.

        Returns:
            The resolved checkpoint path.

        Raises:
            ValueError: If the path escapes the experiment run directory.
        """
        try:
            return self.resolve_recorded_path(value)
        except ValueError:
            raise ValueError(
                "experiment run checkpoint path escapes its experiment run directory"
            ) from None

    def ensure_controller_directories(self) -> None:
        """Create the directories required by the experiment-run controller."""
        for directory in (
            self.worker_logs,
            self.failure_logs,
            self.runs,
            self.markers,
            self.reports,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_run_key(run_key: str) -> None:
        """Reject run keys that are not 1-151 safe characters starting alphanumeric.

        Args:
            run_key: Candidate key, matching ``[A-Za-z0-9][A-Za-z0-9_-]{0,150}``.

        Raises:
            ValueError: If ``run_key`` does not match the pattern.
        """
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,150}", run_key):
            raise ValueError(f"unsafe experiment run key: {run_key!r}")

    @staticmethod
    def _validate_attempt(attempt: int) -> None:
        """Reject attempt numbers that are not positive integers (``bool`` is rejected).

        Args:
            attempt: One-based attempt number.

        Raises:
            ValueError: If ``attempt`` is not an ``int`` of at least 1.
        """
        if type(attempt) is not int or attempt < 1:
            raise ValueError("experiment run attempt must be a positive integer")

    @staticmethod
    def _named_file(directory: Path, name: str, kind: str) -> Path:
        """Join ``name`` onto ``directory`` after rejecting nested or dot names.

        Args:
            directory: Directory that receives the file.
            name: Bare file name with no separators; ``.`` and ``..`` are rejected.
            kind: File category, used in the error message.

        Returns:
            ``directory / name``.

        Raises:
            ValueError: If ``name`` is empty, nested, ``.``, or ``..``.
        """
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"experiment run {kind} name must be a file name")
        return directory / name
