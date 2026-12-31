"""Project a frozen development-only study through an optional Optuna client seam."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from artifacts.blobs import BlobStore
from experiments.registry.publish import publish_rows
from experiments.registry.records import (
    RegistryConflictError,
    RegistryIntegrityError,
    RegistryLayout,
    list_publication_files,
    parse_publication,
)

from .errors import TrackingError


@dataclass(frozen=True, slots=True)
class OptunaDesign:
    """Registered study settings supplied by the caller.

    ``objective_sha256`` covers the frozen objective, direction, sampler configuration,
    and search space. ``test_size`` is the fraction of all rows used for validation.
    Purge, embargo, and label horizon are measured in rows of the registered dataset.
    """

    study_id: str
    sampler_seed: int
    trial_budget: int
    objective_sha256: str
    n_splits: int
    test_size: float
    purge_bars: int
    embargo_bars: int
    label_horizon: int


@dataclass(frozen=True, slots=True)
class OptunaStudyProjection:
    """Immutable search metadata for the dataset ordered by UTC partition date.

    Each fold is ``(train_end, validation_start, validation_end)``. All ends are exclusive
    and training starts at row zero. The bridge receives metadata without any data paths.
    """

    design: OptunaDesign
    dataset_id: str
    development_start: str
    development_end: str
    folds: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class OptunaTrialResult:
    """One immutable terminal trial result, including failures and rejections.

    Attributes:
        trial_number: Deterministic nonnegative Optuna trial number.
        state: Terminal trial state.
        params: JSON-safe parameter mapping; serialized canonically and content-addressed.
        value: Objective value for a completed trial, otherwise ``None``.
        failure_reason: Required explanation for failed, pruned, or rejected trials.
    """

    trial_number: int
    state: Literal["complete", "failed", "pruned", "rejected"]
    params: dict[str, object]
    value: float | None = None
    failure_reason: str | None = None


def publish_optuna_trial(
    layout: RegistryLayout,
    dataset_root: Path,
    cfg: object,
    objective: bytes,
    study: OptunaStudyProjection,
    result: OptunaTrialResult,
) -> str:
    """Revalidate frozen development inputs, then publish one terminal trial outcome.

    Args:
        layout: Local registry layout.
        dataset_root: Immutable normalized dataset containing only development rows.
        cfg: Resolved configuration defining development and report period boundaries.
        objective: Exact registered objective/search specification bytes.
        study: Development-only study projection with frozen dataset, objective and seed.
        result: Terminal trial result, including failed, pruned, or rejected outcomes.

    Returns:
        SHA-256 digest of the immutable publication; exact replay is a no-op.

    Raises:
        TrackingError: If trial state/value/reason or parameter encoding is invalid.
    """
    _validate_design(study.design, objective)
    verified_study = _prepare_study(dataset_root, cfg, study.design)
    if verified_study != study:
        raise TrackingError("Optuna trial study differs from revalidated development inputs")
    if type(result.trial_number) is not int or result.trial_number < 0:
        raise TrackingError("Optuna trial number must be a nonnegative integer")
    if result.trial_number >= study.design.trial_budget:
        raise TrackingError("Optuna trial number exceeds the frozen trial budget")
    complete = result.state == "complete"
    if complete != (result.value is not None) or complete == (result.failure_reason is not None):
        raise TrackingError("Optuna trial state requires either a value or a failure reason")
    if result.failure_reason is not None and not result.failure_reason.strip():
        raise TrackingError("Optuna failure reason must be nonempty")
    try:
        params_bytes = json.dumps(
            result.params, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TrackingError("Optuna trial parameters must be finite JSON data") from exc
    blobs = BlobStore(layout.blobs)
    params_ref = blobs.put_bytes(
        params_bytes, media_type="application/vnd.qrl.optuna-trial-params+json"
    )
    trial_id = f"{study.design.study_id}/trial-{result.trial_number:06d}"
    study_design = {
        "study_id": study.design.study_id,
        "dataset_id": study.dataset_id,
        "development_start": study.development_start,
        "development_end": study.development_end,
        "folds": study.folds,
        "sampler_seed": study.design.sampler_seed,
        "trial_budget": study.design.trial_budget,
        "objective_sha256": study.design.objective_sha256,
        "n_splits": study.design.n_splits,
        "test_size": study.design.test_size,
        "purge_bars": study.design.purge_bars,
        "embargo_bars": study.design.embargo_bars,
        "label_horizon": study.design.label_horizon,
    }
    design_sha256 = hashlib.sha256(
        json.dumps(study_design, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    trial_row = {
        "study_id": study.design.study_id,
        "trial_number": result.trial_number,
        "trial_id": trial_id,
        "dataset_id": study.dataset_id,
        "study_design_sha256": design_sha256,
        "objective_sha256": study.design.objective_sha256,
        "sampler_seed": study.design.sampler_seed,
        "state": result.state,
        "params_sha256": params_ref.sha256,
        "value": result.value,
        "failure_reason": result.failure_reason,
    }
    _validate_trial_dependencies(layout, study.design.study_id, study.dataset_id, trial_row)
    blobs.verified_path(params_ref.sha256)
    publication = publish_rows(
        layout,
        "optuna-trial",
        {
            "artifact_refs": [
                {
                    "sha256": params_ref.sha256,
                    "media_type": params_ref.media_type,
                    "size_bytes": len(params_bytes),
                }
            ],
            "optuna_trials": [
                {
                    **trial_row,
                }
            ],
        },
    )
    return publication.digest()


def _validate_trial_dependencies(
    layout: RegistryLayout, study_id: str, dataset_id: str, trial_row: dict[str, object]
) -> None:
    """Check that an Optuna trial agrees with its published study and dataset.

    Reads all registry publications to find the study, dataset, and any prior
    row for this trial. Does not modify the registry.

    Args:
        layout: Registry paths containing the publications to inspect.
        study_id: Registered Optuna study identifier.
        dataset_id: Dataset identifier associated with the trial.
        trial_row: Candidate trial record, including its trial number.

    Raises:
        RegistryIntegrityError: If the study or dataset is unregistered, or the
            study is associated with a different dataset.
        RegistryConflictError: If publications disagree on the study or trial,
            or the candidate differs from the previously published trial.
    """
    study_dataset: str | None = None
    dataset_found = False
    existing_trial: dict[str, object] | None = None
    for digest, path in list_publication_files(layout):
        publication = parse_publication(path.read_bytes(), digest=digest)
        for row in publication.tables.get("study_specs", ()):
            if row["study_id"] == study_id:
                if study_dataset is not None and study_dataset != row["dataset_id"]:
                    raise RegistryConflictError(
                        f"Optuna study {study_id} has conflicting registered datasets"
                    )
                study_dataset = row["dataset_id"]
        dataset_found |= any(
            row["dataset_id"] == dataset_id for row in publication.tables.get("datasets", ())
        )
        for row in publication.tables.get("optuna_trials", ()):
            if row["study_id"] == study_id and row["trial_number"] == trial_row["trial_number"]:
                if existing_trial is not None and existing_trial != row:
                    raise RegistryConflictError(
                        f"Optuna trial {study_id}/{trial_row['trial_number']} is conflicting"
                    )
                existing_trial = row
    if study_dataset is None:
        raise RegistryIntegrityError(f"Optuna study is not registered: {study_id}")
    if study_dataset != dataset_id:
        raise RegistryIntegrityError(
            f"Optuna study {study_id} is registered for a different dataset"
        )
    if not dataset_found:
        raise RegistryIntegrityError(f"Optuna dataset is not registered: {dataset_id}")
    if existing_trial is not None and existing_trial != trial_row:
        raise RegistryConflictError(
            f"Optuna trial {study_id}/{trial_row['trial_number']} conflicts with publication"
        )


class OptunaStudyClient(Protocol):
    """Binding for a pinned backend that can reconcile a frozen study record."""

    def project_once(self, projection: OptunaStudyProjection) -> OptunaStudyProjection:
        """Create the projection if absent, or return the existing immutable record.

        Args:
            projection: Metadata keyed by the registered ``design.study_id``.

        Returns:
            Stored study metadata for that identifier.
        """
        ...


def _validate_design(design: OptunaDesign, objective: bytes) -> None:
    """Require bounded split and trial settings and a matching frozen objective.

    Args:
        design: Frozen study identity, split, sampler, and trial settings.
        objective: Serialized objective bytes whose SHA-256 must match the design.

    Raises:
        TrackingError: If settings are invalid or the objective hash differs.
    """
    if not design.study_id.strip() or design.sampler_seed < 0 or design.trial_budget < 1:
        raise TrackingError("Optuna requires a study ID, nonnegative seed, and positive budget")
    if (
        design.n_splits < 1
        or not 0 < design.test_size < 1
        or min(design.purge_bars, design.label_horizon) < 0
        or design.embargo_bars < 1
    ):
        raise TrackingError("Optuna requires a valid purged walk-forward split with embargo")
    if not objective or hashlib.sha256(objective).hexdigest() != design.objective_sha256:
        raise TrackingError("Optuna objective identity mismatch")


def _prepare_study(dataset_root: Path, cfg: object, design: OptunaDesign) -> OptunaStudyProjection:
    """Verify the development dataset and freeze fold boundaries before client calls.

    Args:
        dataset_root: Root containing the registered immutable market dataset.
        cfg: Study configuration that supplies development-validation boundaries.
        design: Frozen walk-forward split and trial design.

    Returns:
        Projection metadata with dataset identity and half-open fold boundaries.

    Raises:
        TrackingError: If the role, period, dataset, or requested folds are invalid.
    """
    from evaluation.period_role import (
        evaluation_input_end,
        evaluation_period_role,
        evaluation_period_start,
    )
    from market_data.partitioned_bars import resolve_dataset, verify_dataset
    from market_data.splits.walkforward import purged_walk_forward

    if evaluation_period_role(cfg) != "development_validation":
        raise TrackingError("Optuna requires a development-validation period")
    start = evaluation_period_start(cfg)
    end = evaluation_input_end(cfg)
    if start is None or end is None:
        raise TrackingError("Optuna requires explicit development-validation boundaries")

    dataset = resolve_dataset(dataset_root)
    if any(part.date > end for part in dataset.partitions):
        raise TrackingError("Optuna dataset contains rows beyond the development end")
    first_validation = sum(part.row_count for part in dataset.partitions if part.date < start)
    folds = tuple(
        (int(split.train_idx[-1]) + 1, int(split.test_idx[0]), int(split.test_idx[-1]) + 1)
        for split in purged_walk_forward(
            dataset.row_count,
            n_splits=design.n_splits,
            test_size=design.test_size,
            purge_bars=design.purge_bars,
            embargo_bars=design.embargo_bars,
            label_horizon=design.label_horizon,
        )
    )
    if not folds or folds[0][1] < first_validation:
        raise TrackingError("Optuna dataset cannot supply the requested purged development folds")
    verify_dataset(dataset)
    return OptunaStudyProjection(design, dataset.identity, start, end, folds)


def project_development_study(
    client: OptunaStudyClient,
    dataset_root: Path,
    cfg: object,
    design: OptunaDesign,
    objective: bytes,
) -> OptunaStudyProjection:
    """Publish study metadata after verifying the objective and development folds.

    Args:
        client: Optional binding that never executes objective code.
        dataset_root: Immutable normalized dataset containing only development rows.
        cfg: Resolved configuration defining development and report date boundaries.
        design: Stable study ID, objective identity, and predeclared search controls.
        objective: Exact bytes of the registered objective and search specification.

    Returns:
        The stored study metadata if it matches all frozen inputs.

    Raises:
        TrackingError: If the design, data scope, or stored identity is unacceptable,
            or if the tracking operation fails.
        ValueError: If the local evaluation period or dataset fails its own contract.
    """
    _validate_design(design, objective)
    projection = _prepare_study(dataset_root, cfg, design)
    try:
        stored = client.project_once(projection)
    except Exception:
        raise TrackingError("Optuna study projection failed") from None
    if stored != projection:
        raise TrackingError("Optuna study identity mismatch")
    return stored
