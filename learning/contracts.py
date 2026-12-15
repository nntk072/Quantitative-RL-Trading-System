"""Workflow-facing contracts shared by learning paradigms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from artifacts.contracts import ArtifactRef
from market_data.contracts import DatasetRef


@dataclass(frozen=True, slots=True)
class FitRequest:
    """Reproducible fitting request without backend-specific model objects.

    Attributes:
        dataset: Reference to the training data.
        config_identity: Non-empty identity of the fitting configuration.
        input_schema_version: Non-empty version of the input schema.
        seed: Nonnegative random seed.
        requested_steps: Nonnegative amount of additional work requested for this fit.
    """

    dataset: DatasetRef
    config_identity: str
    input_schema_version: str
    seed: int
    requested_steps: int

    def __post_init__(self) -> None:
        """Reject empty identity fields and negative seed or step counts.

        Raises:
            ValueError: If ``config_identity`` or ``input_schema_version`` is empty, ``seed`` is
                negative, or ``requested_steps`` is negative.
        """
        if not self.config_identity or not self.input_schema_version:
            raise ValueError("fit config identity and input schema version are required")
        if self.seed < 0:
            raise ValueError("fit seed must be nonnegative")
        if self.requested_steps < 0:
            raise ValueError("requested steps must be nonnegative")


@dataclass(frozen=True, slots=True)
class TrainingPoint:
    """Metrics recorded at one completed learner step.

    Attributes:
        step: Completed learner step at which the metrics were recorded.
        metrics: Metric name to value at that step.
    """

    step: int
    metrics: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class FitResult:
    """Backend-neutral evidence produced by one fitting run.

    ``requested_steps`` is the additional work requested for this fit;
    ``training_steps`` is the backend's cumulative completed-step count after
    fitting, which can be lower than the request after an early stop.

    Attributes:
        artifact: Reference to the artifact written by the fit.
        dataset: Reference to the training data.
        config_identity: Identity of the fitting configuration.
        input_schema_version: Version of the input schema.
        requested_steps: Additional steps requested for this fit.
        training_steps: Cumulative completed steps reported by the backend.
        history: Metric points recorded during the fit.
        validation_metrics: Validation metrics when the backend reports them, otherwise ``None``.
    """

    artifact: ArtifactRef
    dataset: DatasetRef
    config_identity: str
    input_schema_version: str
    requested_steps: int
    training_steps: int
    history: tuple[TrainingPoint, ...] = ()
    validation_metrics: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        """Reject negative step counts.

        Raises:
            ValueError: If ``requested_steps`` or ``training_steps`` is negative.
        """
        if self.requested_steps < 0 or self.training_steps < 0:
            raise ValueError("fit result step counts must be nonnegative")


class Learner(Protocol):
    """Fits model parameters from a stable request and returns artifact identity."""

    def fit(self, request: FitRequest) -> FitResult:
        """Fit a learner from the data and parameters in a fit request.

        Args:
            request: Training data, split boundaries, and learner configuration.

        Returns:
            FitResult that identifies the written artifact and records the step counts and history.
        """
        ...


__all__ = ["FitRequest", "FitResult", "Learner", "TrainingPoint"]
