"""Exercise optional tracking boundaries without external services."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pytest
from omegaconf import OmegaConf

from artifacts.blobs import BlobStore
from artifacts.integrity import ArtifactChecksumError
from artifacts.manifest import ArtifactManifest
from artifacts.promotion import BaselineValidation, promote_to_baseline
from experiments.registry.projection import rebuild_registry
from experiments.registry.records import (
    RegistryConflictError,
    RegistryIntegrityError,
    RegistryLayout,
    publication_from_rows,
    store_publication,
)
from experiments.tracking import (
    DvcVersion,
    OptunaDesign,
    OptunaStudyProjection,
    OptunaTrialResult,
    RunProjection,
    TrackingError,
    project_development_study,
    project_run,
    publish_optuna_trial,
    verify_dataset_version,
)
from market_data.arrow_schemas import NORMALIZED_EVENT_SCHEMA_ID, QUOTE_SCHEMA
from market_data.partitioned_bars import MANIFEST_NAME, publish_quote_dataset


class _TrackingClient:
    def __init__(self) -> None:
        self.runs: dict[tuple[str, str], RunProjection] = {}
        self.fail_after_write = False

    def project_once(self, projection: RunProjection) -> RunProjection:
        result = self.runs.setdefault(
            (projection.publication_sha256, projection.attempt_id), projection
        )
        if self.fail_after_write:
            raise TimeoutError("reply lost")
        return result


class _DatasetClient:
    def __init__(self, digest: str) -> None:
        self.digest = digest
        self.lookups: list[tuple[DvcVersion, str]] = []

    def manifest_sha256(self, version: DvcVersion, dataset_id: str) -> str:
        self.lookups.append((version, dataset_id))
        return self.digest


class _StudyClient:
    def __init__(self) -> None:
        self.studies: dict[str, OptunaStudyProjection] = {}

    def project_once(self, projection: OptunaStudyProjection) -> OptunaStudyProjection:
        return self.studies.setdefault(projection.design.study_id, projection)


def _publication(root: Path) -> tuple[RegistryLayout, str, Path, str]:
    layout = RegistryLayout(root)
    blobs = BlobStore(layout.blobs)
    config = blobs.put_bytes(b"config", media_type="application/yaml")
    publication = publication_from_rows(
        "trial",
        {
            "run_attempts": [
                {
                    "attempt_id": "resume/attempt-001",
                    "run_id": "run",
                    "resume_id": "resume",
                    "attempt_number": 1,
                    "engineering_status": "failed",
                    "scientific_outcome": "not_evaluated",
                    "failure_reason": "worker failed",
                    "config_sha256": config.sha256,
                    "code_identity": "code",
                }
            ],
            "artifact_refs": [
                {"sha256": config.sha256, "media_type": config.media_type, "size_bytes": 6}
            ],
        },
    )
    path = store_publication(layout, publication)
    return layout, path.stem, blobs.verified_path(config.sha256), config.sha256


def _dataset(root: Path, *, include_report_day: bool = False) -> Path:
    start = datetime(2025, 1, 1, tzinfo=UTC)
    days = [start + timedelta(days=index) for index in range(10)]
    if include_report_day:
        days.append(datetime(2026, 1, 1, tzinfo=UTC))
    rows = [
        {
            "event_time": day,
            "available_at": day,
            "source_sequence": index,
            "instrument_id": "US100",
            "source_id": "fixture",
            "schema_id": NORMALIZED_EVENT_SCHEMA_ID,
            "bid": 100.0,
            "ask": 100.1,
            "bid_size": None,
            "ask_size": None,
            "source_flags": 0,
        }
        for index, day in enumerate(days)
    ]
    quotes = pa.Table.from_pylist(rows, schema=QUOTE_SCHEMA)
    return publish_quote_dataset(quotes, root, source_id="fixture", instrument_id="US100").path


def _validated_optuna_study(
    root: Path,
) -> tuple[bytes, OptunaDesign, object, Path, OptunaStudyProjection]:
    cfg = OmegaConf.create(
        {
            "data": {
                "split": {
                    "train_end": "2025-01-06",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
            "evaluation": {
                "period_role": "development_validation",
                "development_start": "2025-01-07",
                "development_end": "2025-12-31",
            },
        }
    )
    objective = b"frozen objective and search space"
    design = OptunaDesign("study", 17, 4, hashlib.sha256(objective).hexdigest(), 2, 0.4, 1, 1, 1)
    dataset_root = _dataset(root)
    study = project_development_study(_StudyClient(), dataset_root, cfg, design, objective)
    return objective, design, cfg, dataset_root, study


def _register_optuna_dependencies(
    layout: RegistryLayout, study: OptunaStudyProjection, *, include_dataset: bool = True
) -> None:
    rows: dict[str, list[dict[str, Any]]] = {
        "feature_sets": [
            {"feature_set_id": "features", "digest": "features", "description": "fixture"}
        ],
        "study_specs": [
            {
                "study_id": study.design.study_id,
                "dataset_id": study.dataset_id,
                "feature_set_id": "features",
                "question": "fixture",
                "expected_arm_seed_pairs": 0,
                "expected_unique_runs": 0,
            }
        ],
    }
    if include_dataset:
        rows["datasets"] = [
            {
                "dataset_id": study.dataset_id,
                "root": "dataset",
                "source_id": "fixture",
                "instrument_id": "US100",
                "event_kind": "quote",
                "row_count": 10,
            }
        ]
    store_publication(
        layout,
        publication_from_rows("test-registration", rows),
    )


def test_tracking_retry_projects_one_snapshot_and_keeps_failed_outcome(tmp_path: Path) -> None:
    layout, digest, _, artifact_digest = _publication(tmp_path)
    client = _TrackingClient()
    client.fail_after_write = True

    with pytest.raises(TrackingError, match="MLflow projection failed"):
        project_run(client, layout, digest, "resume/attempt-001")
    client.fail_after_write = False
    result = project_run(client, layout, digest, "resume/attempt-001")

    assert len(client.runs) == 1
    assert result.run_id == "run"
    assert result.engineering_status == "failed"
    assert result.artifact_sha256 == (artifact_digest,)


def test_tracking_refuses_remote_identity_mismatch(tmp_path: Path) -> None:
    layout, digest, _, _ = _publication(tmp_path)
    client = _TrackingClient()
    projection = project_run(client, layout, digest, "resume/attempt-001")
    client.runs[(digest, projection.attempt_id)] = replace(projection, run_id="champion")

    with pytest.raises(TrackingError, match="MLflow projection identity mismatch"):
        project_run(client, layout, digest, "resume/attempt-001")


def test_tracking_metadata_cannot_promote_an_artifact(tmp_path: Path) -> None:
    layout, digest, blob, _ = _publication(tmp_path)
    projection = project_run(_TrackingClient(), layout, digest, "resume/attempt-001")
    manifest = ArtifactManifest(
        kind="config", artifact_id=projection.artifact_sha256[0], parents=(projection.run_id,)
    )
    destination = tmp_path / "baseline"

    with pytest.raises(ValueError, match="artifact is not baseline-promotable"):
        promote_to_baseline(
            blob,
            destination,
            manifest,
            validate=lambda _: BaselineValidation("test", ("passed",)),
        )
    assert not destination.exists()


def test_tracking_refuses_artifact_mismatch_before_publication(tmp_path: Path) -> None:
    layout, digest, blob, _ = _publication(tmp_path)
    blob.chmod(0o644)
    blob.write_bytes(b"mutated")
    client = _TrackingClient()

    with pytest.raises(ArtifactChecksumError):
        project_run(client, layout, digest, "resume/attempt-001")
    assert not client.runs


def test_dvc_requires_an_approved_remote_and_pinned_revision(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    client = _DatasetClient(root.name)
    pinned = DvcVersion("approved", "a" * 40)

    with pytest.raises(TrackingError, match="remote is not approved"):
        verify_dataset_version(client, root, pinned, approved_remotes=frozenset())
    with pytest.raises(TrackingError, match="immutable Git revision"):
        verify_dataset_version(
            client, root, replace(pinned, revision="main"), approved_remotes=frozenset({"approved"})
        )
    assert client.lookups == []


def test_dvc_verifies_the_same_manifest_at_the_pinned_version(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    client = _DatasetClient(root.name)
    version = DvcVersion("approved", "a" * 40)
    remotes = frozenset({"approved"})

    assert verify_dataset_version(client, root, version, approved_remotes=remotes) == root.name
    client.digest = "0" * 64
    with pytest.raises(TrackingError, match="remote manifest identity mismatch"):
        verify_dataset_version(client, root, version, approved_remotes=remotes)
    (root / MANIFEST_NAME).write_bytes(b"changed")
    with pytest.raises(TrackingError, match="local manifest identity mismatch"):
        verify_dataset_version(client, root, version, approved_remotes=remotes)
    assert client.lookups == [(version, root.name), (version, root.name)]


def test_optuna_freezes_purged_development_folds_and_rejects_locked_data(tmp_path: Path) -> None:
    cfg = OmegaConf.create(
        {
            "data": {
                "split": {
                    "train_end": "2025-01-06",
                    "test_start": "2026-01-01",
                    "test_end": "2026-10-16",
                }
            },
            "evaluation": {
                "period_role": "development_validation",
                "development_start": "2025-01-07",
                "development_end": "2025-12-31",
            },
        }
    )
    objective = b"frozen objective and search space"
    design = OptunaDesign("study", 17, 4, hashlib.sha256(objective).hexdigest(), 2, 0.4, 1, 1, 1)
    development = _dataset(tmp_path)
    contains_report = _dataset(tmp_path, include_report_day=True)
    client = _StudyClient()

    with pytest.raises(TrackingError, match="beyond the development end"):
        project_development_study(client, contains_report, cfg, design, objective)
    assert not client.studies

    projected = project_development_study(client, development, cfg, design, objective)

    assert projected.dataset_id == development.name
    assert projected.folds == ((3, 6, 8), (5, 8, 10))
    assert project_development_study(client, development, cfg, design, objective) == projected
    with pytest.raises(TrackingError, match="objective identity mismatch"):
        project_development_study(client, development, cfg, design, b"updated objective")
    with pytest.raises(TrackingError, match="Optuna study identity mismatch"):
        project_development_study(
            client, development, cfg, replace(design, sampler_seed=18), objective
        )


@pytest.mark.parametrize(
    ("state", "value", "reason"),
    [
        ("complete", 0.25, None),
        ("failed", None, "worker exception"),
        ("pruned", None, "development budget exhausted"),
        ("rejected", None, "invalid candidate"),
    ],
)
def test_optuna_trial_publication_preserves_every_terminal_outcome(
    tmp_path: Path,
    state: Literal["complete", "failed", "pruned", "rejected"],
    value: float | None,
    reason: str | None,
) -> None:
    objective, _design, cfg, dataset_root, study = _validated_optuna_study(tmp_path / "data")
    result = OptunaTrialResult(2, state, {"threshold": 0.5}, value, reason)
    layout = RegistryLayout(tmp_path / state)
    _register_optuna_dependencies(layout, study)

    digest = publish_optuna_trial(layout, dataset_root, cfg, objective, study, result)
    assert publish_optuna_trial(layout, dataset_root, cfg, objective, study, result) == digest
    publication_path = layout.publications / f"{digest}.json"
    assert publication_path.is_file()
    document = publication_path.read_bytes()
    assert b"optuna_trials" in document
    assert state.encode("utf-8") in document
    assert (b"null" if value is None else str(value).encode("ascii")) in document


def test_optuna_trial_publication_rejects_missing_outcome_and_non_json_params(
    tmp_path: Path,
) -> None:
    objective, _design, cfg, dataset_root, study = _validated_optuna_study(tmp_path / "data")
    layout = RegistryLayout(tmp_path)
    with pytest.raises(TrackingError, match="requires either a value or a failure reason"):
        publish_optuna_trial(
            layout,
            dataset_root,
            cfg,
            objective,
            study,
            OptunaTrialResult(0, "failed", {}, None, None),
        )
    with pytest.raises(TrackingError, match="finite JSON data"):
        publish_optuna_trial(
            layout,
            dataset_root,
            cfg,
            objective,
            study,
            OptunaTrialResult(0, "complete", {"bad": float("nan")}, 0.25),
        )


def test_optuna_trial_publication_revalidates_objective_folds_and_locked_data(
    tmp_path: Path,
) -> None:
    objective, _design, cfg, dataset_root, study = _validated_optuna_study(tmp_path / "data")
    layout = RegistryLayout(tmp_path / "registry")
    result = OptunaTrialResult(0, "complete", {"threshold": 0.5}, 0.25)

    with pytest.raises(TrackingError, match="objective identity mismatch"):
        publish_optuna_trial(layout, dataset_root, cfg, b"changed objective", study, result)
    forged = replace(study, folds=((0, 1, 2),))
    with pytest.raises(TrackingError, match="revalidated development inputs"):
        publish_optuna_trial(layout, dataset_root, cfg, objective, forged, result)
    locked_dataset = _dataset(tmp_path / "locked", include_report_day=True)
    with pytest.raises(TrackingError, match="beyond the development end"):
        publish_optuna_trial(layout, locked_dataset, cfg, objective, study, result)
    assert not layout.publications.exists()


def test_optuna_trial_requires_registered_dependencies_before_publication(tmp_path: Path) -> None:
    objective, _design, cfg, dataset_root, study = _validated_optuna_study(tmp_path / "data")
    layout = RegistryLayout(tmp_path / "registry")
    result = OptunaTrialResult(0, "complete", {"x": 1}, 0.5)
    with pytest.raises(RegistryIntegrityError, match="study is not registered"):
        publish_optuna_trial(layout, dataset_root, cfg, objective, study, result)
    _register_optuna_dependencies(layout, study, include_dataset=False)
    with pytest.raises(RegistryIntegrityError, match="dataset is not registered"):
        publish_optuna_trial(layout, dataset_root, cfg, objective, study, result)
    assert len(list(layout.publications.glob("*.json"))) == 1
    (layout.publications / next(layout.publications.iterdir()).name).unlink()
    _register_optuna_dependencies(layout, study)
    publish_optuna_trial(layout, dataset_root, cfg, objective, study, result)
    assert len(list(layout.publications.glob("*.json"))) == 2
    rebuild_registry(layout, BlobStore(layout.blobs))


def test_optuna_trial_replay_is_idempotent_and_conflicts_fail_before_publication(
    tmp_path: Path,
) -> None:
    objective, _design, cfg, dataset_root, study = _validated_optuna_study(tmp_path / "data")
    layout = RegistryLayout(tmp_path / "registry")
    _register_optuna_dependencies(layout, study)
    result = OptunaTrialResult(0, "complete", {"x": 1}, 0.5)
    first = publish_optuna_trial(layout, dataset_root, cfg, objective, study, result)
    assert publish_optuna_trial(layout, dataset_root, cfg, objective, study, result) == first
    count = len(list(layout.publications.glob("*.json")))
    with pytest.raises(RegistryConflictError, match="conflicts with publication"):
        publish_optuna_trial(
            layout, dataset_root, cfg, objective, study, replace(result, value=0.6)
        )
    assert len(list(layout.publications.glob("*.json"))) == count


def test_importing_tracking_does_not_require_optional_clients() -> None:
    root = Path(__file__).resolve().parents[3]
    source = """
import sys

sys.modules.update(dict.fromkeys(('mlflow', 'dvc', 'optuna')))
import experiments.tracking
"""
    subprocess.run(
        [sys.executable, "-c", source],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        check=True,
    )
