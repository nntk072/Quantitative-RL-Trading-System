"""Local-only conformance checks for optional experiment tracking backends."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

import pytest

from experiments.registry.records import RegistryLayout
from experiments.tracking import (
    DvcVersion,
    OptunaStudyProjection,
    RunProjection,
    TrackingError,
    project_development_study,
    project_run,
    verify_dataset_version,
)
from market_data.partitioned_bars import MANIFEST_NAME
from tests.unit.experiments.test_tracking_adapters import (
    _publication,
    _register_optuna_dependencies,
    _validated_optuna_study,
)


def test_mlflow_local_file_store_projection_retry_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlflow = pytest.importorskip("mlflow", reason="optional MLflow backend is not installed")
    mlflow_api = import_module("mlflow")
    MlflowClient = mlflow_api.MlflowClient

    from experiments.tracking.mlflow_adapter import MetricProjection

    layout, digest, _blob, _config_digest = _publication(tmp_path / "registry")
    publication_path = layout.publications / f"{digest}.json"
    canonical_before = publication_path.read_bytes()
    previous_tracking_uri = mlflow.get_tracking_uri()
    try:
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        tracking_root = (tmp_path / "mlruns").resolve()
        tracking_uri = tracking_root.as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment_id = client.create_experiment("qrl-local-conformance")

        class LocalFileStoreClient:
            fail_after_write = True

            def project_once(self, projection: RunProjection) -> RunProjection:
                filter_string = (
                    f"tags.qrl.publication_sha256 = '{projection.publication_sha256}' "
                    f"and tags.qrl.attempt_id = '{projection.attempt_id}'"
                )
                existing = client.search_runs([experiment_id], filter_string=filter_string)
                if existing:
                    raw = json.loads(existing[0].data.tags["qrl.projection_json"])
                    return RunProjection(
                        raw["publication_sha256"],
                        raw["run_id"],
                        raw["attempt_id"],
                        raw["engineering_status"],
                        raw["scientific_outcome"],
                        tuple(raw["artifact_sha256"]),
                        tuple(MetricProjection(**metric) for metric in raw["metrics"]),
                    )
                run = client.create_run(
                    experiment_id,
                    tags={
                        "qrl.publication_sha256": projection.publication_sha256,
                        "qrl.attempt_id": projection.attempt_id,
                        "qrl.projection_json": json.dumps(asdict(projection), sort_keys=True),
                    },
                )
                client.set_terminated(run.info.run_id)
                if self.fail_after_write:
                    self.fail_after_write = False
                    raise TimeoutError("simulated lost local-store reply")
                return projection

        bridge = LocalFileStoreClient()
        with pytest.raises(TrackingError, match="projection failed"):
            project_run(bridge, layout, digest, "resume/attempt-001")
        assert project_run(bridge, layout, digest, "resume/attempt-001").attempt_id == (
            "resume/attempt-001"
        )
        assert len(client.search_runs([experiment_id])) == 1
        assert publication_path.read_bytes() == canonical_before
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)


def test_dvc_without_approved_remote_fails_before_client_access(tmp_path: Path) -> None:
    pytest.importorskip("dvc", reason="optional DVC backend is not installed")
    payload = b"local dataset manifest"
    dataset_id = hashlib.sha256(payload).hexdigest()
    dataset_root = tmp_path / dataset_id
    dataset_root.mkdir()
    (dataset_root / MANIFEST_NAME).write_bytes(payload)

    class NoRemoteClient:
        called = False

        def manifest_sha256(self, version: DvcVersion, requested_id: str) -> str:
            self.called = True
            raise AssertionError("no DVC remote may be accessed in this test")

    client = NoRemoteClient()
    with pytest.raises(TrackingError, match="remote is not approved"):
        verify_dataset_version(
            client,
            dataset_root,
            DvcVersion("origin", "a" * 40),
            approved_remotes=frozenset(),
        )
    assert not client.called


def test_optuna_in_memory_projection_retry_does_not_change_registry(tmp_path: Path) -> None:
    optuna = pytest.importorskip("optuna", reason="optional Optuna backend is not installed")
    objective, design, cfg, dataset_root, expected = _validated_optuna_study(tmp_path / "data")
    layout = RegistryLayout(tmp_path / "registry")
    _register_optuna_dependencies(layout, expected)
    before = tuple(sorted(path.read_bytes() for path in layout.publications.glob("*.json")))
    storage = optuna.storages.InMemoryStorage()
    study = optuna.create_study(study_name=design.study_id, storage=storage)

    class InMemoryClient:
        fail_after_write = True

        def project_once(self, projection: OptunaStudyProjection) -> OptunaStudyProjection:
            stored = study.user_attrs.get("qrl_projection")
            if stored is not None:
                if json.dumps(stored, sort_keys=True) != json.dumps(
                    asdict(projection), sort_keys=True
                ):
                    from dataclasses import replace

                    return replace(projection, dataset_id="conflicting-dataset")
                return projection
            study.set_user_attr("qrl_projection", asdict(projection))
            if self.fail_after_write:
                self.fail_after_write = False
                raise TimeoutError("simulated lost in-memory reply")
            return projection

    client = InMemoryClient()
    with pytest.raises(TrackingError, match="projection failed"):
        project_development_study(client, dataset_root, cfg, design, objective)
    actual = project_development_study(client, dataset_root, cfg, design, objective)
    assert actual == expected
    assert tuple(sorted(path.read_bytes() for path in layout.publications.glob("*.json"))) == before
