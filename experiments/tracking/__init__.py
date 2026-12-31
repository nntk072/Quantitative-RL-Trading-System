"""Optional metadata projections from authoritative experiment records."""

from .dvc_adapter import DvcManifestClient, DvcVersion, verify_dataset_version
from .errors import TrackingError
from .mlflow_adapter import MetricProjection, MlflowProjectionClient, RunProjection, project_run
from .optuna_adapter import (
    OptunaDesign,
    OptunaStudyClient,
    OptunaStudyProjection,
    OptunaTrialResult,
    project_development_study,
    publish_optuna_trial,
)

__all__ = [
    "DvcManifestClient",
    "DvcVersion",
    "MetricProjection",
    "MlflowProjectionClient",
    "OptunaDesign",
    "OptunaStudyClient",
    "OptunaStudyProjection",
    "OptunaTrialResult",
    "RunProjection",
    "TrackingError",
    "project_development_study",
    "publish_optuna_trial",
    "project_run",
    "verify_dataset_version",
]
