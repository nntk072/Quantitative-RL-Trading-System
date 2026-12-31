"""Rebuildable read model: rebuild equality, reconciliation, outcomes, locking, migration and concurrency."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import pytest

from artifacts.blobs import BlobStore
from experiments.registry import queries
from experiments.registry.projection import (
    ensure_registry,
    open_registry,
    rebuild_registry,
    registry_is_current,
)
from experiments.registry.publish import (
    attempt_rows,
    attempt_with_evaluation_rows,
    merge_rows,
    plan_rows,
    publish_rows,
)
from experiments.registry.records import (
    RegistryConflictError,
    RegistryIntegrityError,
    RegistryLayout,
    list_publication_files,
)
from experiments.registry.schema import REGISTRY_SCHEMA_VERSION, ddl_statements
from market_data.dataset_sql import ReadModelBusyError, writer_lock
from tests.integration.parity import result_registry_support as support
from tests.integration.parity.result_registry_support import (
    CODE,
    STUDY,
    WINDOW,
    config_bytes,
    scalar,
)


def _published(tmp_path: Path) -> tuple[RegistryLayout, BlobStore]:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "work"
    work.mkdir(parents=True)
    support.publish_study(layout, work)
    return layout, BlobStore(layout.blobs)


def _snapshot(layout: RegistryLayout, blobs: BlobStore) -> dict[str, Any]:
    con = open_registry(layout, blobs)
    try:
        counts = {
            name: scalar(con, f"SELECT count(*) FROM {name}")
            for name in (
                "run_specs",
                "run_attempts",
                "evaluations",
                "metrics",
                "ledger_artifacts",
                "artifact_refs",
            )
        }
        metrics = con.execute(
            "SELECT evaluation_id, metric_name, metric_window, aggregation, value, unit, "
            "definition, validity, validity_reason FROM metrics "
            "ORDER BY evaluation_id, metric_name"
        ).fetchall()
        return {"counts": counts, "metrics": metrics, "compare": queries.compare_metrics(con).rows}
    finally:
        con.close()


def test_rebuild_after_deleting_the_read_model_reproduces_counts_and_metrics(
    tmp_path: Path,
) -> None:
    layout, blobs = _published(tmp_path)
    first = rebuild_registry(layout, blobs)
    before = _snapshot(layout, blobs)
    layout.database.unlink()
    second = rebuild_registry(layout, blobs)
    assert _snapshot(layout, blobs) == before
    assert second.fingerprint == first.fingerprint
    assert dict(second.row_counts) == dict(first.row_counts)
    assert registry_is_current(layout)
    assert ensure_registry(layout, blobs) is False


def test_identical_duplicates_are_reconciled_and_different_attempts_are_refused(
    tmp_path: Path,
) -> None:
    layout, blobs = _published(tmp_path)
    report = rebuild_registry(layout, blobs)
    assert report.duplicate_rows["run_attempts"] == 1
    assert report.duplicate_rows["evaluations"] == 1
    assert report.row_counts["run_attempts"] == 3

    failed_copy = merge_rows(
        {
            "run_attempts": [
                {
                    **_attempt_row(layout, "complete"),
                    "engineering_status": "failed",
                    "scientific_outcome": "not_evaluated",
                    "failure_reason": "retried elsewhere",
                }
            ]
        }
    )
    publish_rows(layout, "conflicting-worker", failed_copy)
    with pytest.raises(RegistryConflictError, match="stated differently"):
        rebuild_registry(layout, blobs)


def test_different_optuna_trial_outcomes_for_same_identity_are_refused(
    tmp_path: Path,
) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        study_row = con.execute("SELECT study_id, dataset_id FROM study_specs LIMIT 1").fetchone()
        assert study_row is not None
        study_id, dataset_id = study_row
    finally:
        con.close()

    objective_sha256 = hashlib.sha256(b"frozen objective").hexdigest()
    design_sha256 = hashlib.sha256(b"frozen study design").hexdigest()
    params_refs = [
        blobs.put_bytes(
            b'{"threshold":0.4}',
            media_type="application/vnd.qrl.optuna-trial-params+json",
        ),
        blobs.put_bytes(
            b'{"threshold":0.5}',
            media_type="application/vnd.qrl.optuna-trial-params+json",
        ),
    ]
    for params_ref, value in zip(params_refs, (0.25, 0.5), strict=True):
        publish_rows(
            layout,
            "optuna-trial",
            {
                "artifact_refs": [
                    {
                        "sha256": params_ref.sha256,
                        "media_type": params_ref.media_type,
                        "size_bytes": blobs.path_for(params_ref.sha256).stat().st_size,
                    }
                ],
                "optuna_trials": [
                    {
                        "study_id": study_id,
                        "trial_number": 0,
                        "trial_id": f"{study_id}/trial-000000",
                        "dataset_id": dataset_id,
                        "study_design_sha256": design_sha256,
                        "objective_sha256": objective_sha256,
                        "sampler_seed": 17,
                        "state": "complete",
                        "params_sha256": params_ref.sha256,
                        "value": value,
                        "failure_reason": None,
                    }
                ],
            },
        )

    with pytest.raises(RegistryConflictError, match="stated differently"):
        rebuild_registry(layout, blobs)


@pytest.mark.parametrize(
    ("identity_field", "other_value"),
    [
        ("study_design_sha256", "d" * 64),
        ("objective_sha256", "e" * 64),
        ("dataset_id", "another-development-dataset"),
        ("sampler_seed", 18),
    ],
)
def test_optuna_trial_publications_cannot_mix_frozen_study_identity(
    tmp_path: Path, identity_field: str, other_value: str | int
) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        study_row = con.execute("SELECT study_id, dataset_id FROM study_specs LIMIT 1").fetchone()
        assert study_row is not None
        study_id, dataset_id = study_row
    finally:
        con.close()

    shared = {
        "study_id": study_id,
        "dataset_id": dataset_id,
        "study_design_sha256": hashlib.sha256(b"frozen study design").hexdigest(),
        "objective_sha256": hashlib.sha256(b"frozen objective").hexdigest(),
        "sampler_seed": 17,
    }
    for trial_number in (0, 1):
        params_ref = blobs.put_bytes(
            f'{{"trial":{trial_number}}}'.encode(),
            media_type="application/vnd.qrl.optuna-trial-params+json",
        )
        trial_identity = dict(shared)
        if trial_number == 1:
            trial_identity[identity_field] = other_value
        rows: dict[str, list[dict[str, Any]]] = {
            "artifact_refs": [
                {
                    "sha256": params_ref.sha256,
                    "media_type": params_ref.media_type,
                    "size_bytes": blobs.path_for(params_ref.sha256).stat().st_size,
                }
            ],
            "optuna_trials": [
                {
                    **trial_identity,
                    "trial_number": trial_number,
                    "trial_id": f"{study_id}/trial-{trial_number:06d}",
                    "state": "complete",
                    "params_sha256": params_ref.sha256,
                    "value": 0.25,
                    "failure_reason": None,
                }
            ],
        }
        if trial_identity["dataset_id"] != dataset_id:
            rows["datasets"] = [
                {
                    "dataset_id": str(trial_identity["dataset_id"]),
                    "root": "another-development-dataset",
                    "source_id": "fixture",
                    "instrument_id": "US100",
                    "event_kind": "quote",
                    "row_count": 10,
                }
            ]
        publish_rows(layout, f"optuna-trial-{trial_number}", rows)

    with pytest.raises(RegistryIntegrityError, match="mix frozen study identities"):
        rebuild_registry(layout, blobs)


def _attempt_row(layout: RegistryLayout, outcome: str) -> dict[str, Any]:
    for _, path in list_publication_files(layout):
        document = json.loads(path.read_text(encoding="utf-8"))
        for attempt in document["tables"].get("run_attempts", []):
            if attempt["scientific_outcome"] == outcome:
                return dict(attempt)
    raise AssertionError(f"no attempt with outcome {outcome} published")


def _rewrite_plan(layout: RegistryLayout, mutate: Any) -> None:
    """Replace the planner publication with a mutated copy, keeping its schema."""
    for _digest, path in list_publication_files(layout):
        document = json.loads(path.read_text(encoding="utf-8"))
        if "comparison_memberships" in document["tables"]:
            mutate(document["tables"])
            body = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
            path.chmod(0o644)
            path.unlink()
            new = path.with_name(hashlib.sha256(body).hexdigest() + ".json")
            new.write_bytes(body)
            return
    raise AssertionError("planner publication not found")


def test_arm_reconciliation_refuses_a_missing_membership(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    _rewrite_plan(layout, lambda tables: tables["comparison_memberships"].pop())
    with pytest.raises(RegistryIntegrityError, match="arm-seed memberships"):
        rebuild_registry(layout, blobs)


def test_arm_reconciliation_refuses_a_membership_on_the_wrong_seed(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)

    def wrong_seed(tables: dict[str, Any]) -> None:
        for row in tables["comparison_memberships"]:
            if row["seed"] == 2:
                row["seed"] = 1
                row["arm_label"] = "A2"
                return

    _rewrite_plan(layout, wrong_seed)
    with pytest.raises(RegistryIntegrityError, match="membership seed differs"):
        rebuild_registry(layout, blobs)


def test_failed_and_no_trade_outcomes_are_retained(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        outcomes = dict(
            con.execute("SELECT status, count(*) FROM evaluations GROUP BY status").fetchall()
        )
        assert outcomes == {"complete": 1, "no_trade": 1}
        incomplete = queries.incomplete_attempts(con).records()
        assert [row["engineering_status"] for row in incomplete] == ["failed"]
        assert incomplete[0]["failure_reason"] == "worker exited with status 137"
        failed_arm = queries.compare_metrics(con, study_id=STUDY).records()
        rows_for_failed = [row for row in failed_arm if row["arm_label"] == "B"]
        assert rows_for_failed
        assert all(row["evaluation_id"] is None and row["value"] is None for row in rows_for_failed)
        summary = {
            (row["dimension"], row["state"]): row["attempts"]
            for row in queries.status_summary(con).records()
        }
        assert summary[("scientific", "not_evaluated")] == 1
        assert summary[("scientific", "no_trade")] == 1
    finally:
        con.close()


def test_missing_values_stay_null_and_are_never_zero(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        not_valid = scalar(
            con, "SELECT count(*) FROM metrics WHERE validity <> 'valid' AND value IS NOT NULL"
        )
        assert not_valid == 0
        missing = con.execute(
            "SELECT metric_name, validity FROM metrics WHERE validity <> 'valid' ORDER BY 1"
        ).fetchall()
        assert ("daily_return_std_pct", "missing") in missing
        infinite = con.execute(
            "SELECT validity, validity_reason FROM metrics WHERE metric_name = 'profit_factor' "
            "AND evaluation_id IN (SELECT evaluation_id FROM evaluations WHERE status = 'complete')"
        ).fetchall()
        assert infinite == [("non_finite", "infinite")]
    finally:
        con.close()


def test_a_corrupt_blob_refuses_the_rebuild_and_keeps_the_previous_model(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    before = layout.database.read_bytes()
    con = duckdb.connect(str(layout.database), read_only=True)
    try:
        sha = scalar(con, "SELECT sha256 FROM artifact_refs ORDER BY sha256 LIMIT 1")
    finally:
        con.close()
    target = blobs.path_for(sha)
    target.chmod(0o644)
    target.write_bytes(b"tampered bytes")
    # Force a rebuild by adding a publication, so the stale model is not reused.
    support.dataset_only_publication(layout, "ds-later", "later")
    with pytest.raises(RegistryIntegrityError, match="fails verification"):
        rebuild_registry(layout, blobs)
    assert layout.database.read_bytes() == before


def test_a_stale_model_is_rebuilt_on_open(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    assert registry_is_current(layout)
    support.dataset_only_publication(layout, "ds-extra", "extra-worker")
    assert not registry_is_current(layout)
    con = open_registry(layout, blobs)
    try:
        assert scalar(con, "SELECT count(*) FROM datasets") == 2
    finally:
        con.close()


def test_a_model_with_another_schema_version_is_rebuilt(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    con = duckdb.connect(str(layout.database))
    try:
        con.execute(
            "UPDATE registry_meta SET value = 'result-registry.v0' WHERE key = 'schema_version'"
        )
    finally:
        con.close()
    assert not registry_is_current(layout)
    ensure_registry(layout, blobs)
    assert registry_is_current(layout)
    con = duckdb.connect(str(layout.database), read_only=True)
    try:
        version = scalar(con, "SELECT value FROM registry_meta WHERE key = 'schema_version'")
        assert version == REGISTRY_SCHEMA_VERSION
    finally:
        con.close()


def test_a_second_writer_is_refused_while_the_lock_is_held(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    with writer_lock(layout.database), pytest.raises(ReadModelBusyError):
        rebuild_registry(layout, blobs)


def test_a_stale_model_is_not_read_while_a_writer_holds_the_lock(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    support.dataset_only_publication(layout, "ds-extra", "extra-worker")
    with writer_lock(layout.database), pytest.raises(ReadModelBusyError):
        open_registry(layout, blobs)


def test_the_schema_enforces_vocabularies_and_projection_refuses_dangling_references(
    tmp_path: Path,
) -> None:
    con = duckdb.connect(":memory:")
    try:
        for statement in ddl_statements():
            con.execute(statement)
        with pytest.raises(duckdb.Error):
            con.execute(
                "INSERT INTO run_attempts VALUES (?, ?, ?, 1, 'exploded', 'complete', NULL, ?, 'c')",
                ["x/attempt-001", "x", "x", "s"],
            )
    finally:
        con.close()
    layout, blobs = _published(tmp_path)
    publish_rows(
        layout,
        "dangling",
        {
            "metrics": [
                {
                    "evaluation_id": "f" * 64,
                    "metric_name": "sharpe",
                    "metric_window": "holdout",
                    "aggregation": "episode",
                    "value": 1.0,
                    "unit": "ratio",
                    "definition": "d",
                    "validity": "valid",
                    "validity_reason": None,
                }
            ]
        },
    )
    with pytest.raises(RegistryIntegrityError, match="dangling"):
        rebuild_registry(layout, blobs)


@pytest.mark.parametrize("missing_reference", ["source_run_id", "artifact_manifest_sha256"])
def test_baseline_promotion_with_unresolved_reference_is_refused(
    tmp_path: Path, missing_reference: str
) -> None:
    layout, blobs = _published(tmp_path)
    rebuild_registry(layout, blobs)
    manifest_ref = blobs.put_bytes(
        b"manifest", media_type="application/vnd.qrl.artifact-manifest+json"
    )
    validation_ref = blobs.put_bytes(
        b"validation", media_type="application/vnd.qrl.baseline-validation+json"
    )
    con = open_registry(layout, blobs)
    try:
        run_row = con.execute("SELECT run_id FROM run_specs LIMIT 1").fetchone()
        assert run_row is not None
        run_id = run_row[0]
    finally:
        con.close()
    row = {
        "promotion_id": "p" * 64,
        "source_run_id": run_id,
        "artifact_manifest_sha256": manifest_ref.sha256,
        "validation_evidence_sha256": validation_ref.sha256,
        "status": "blocked",
        "decided_at": "2026-12-19T00:00:00Z",
    }
    row[missing_reference] = "f" * 64
    publish_rows(
        layout,
        "baseline-promotion",
        {
            "artifact_refs": [
                {
                    "sha256": ref.sha256,
                    "media_type": ref.media_type,
                    "size_bytes": blobs.path_for(ref.sha256).stat().st_size,
                }
                for ref in (manifest_ref, validation_ref)
            ],
            "baseline_promotions": [row],
        },
    )
    with pytest.raises(RegistryIntegrityError, match="dangling"):
        rebuild_registry(layout, blobs)


@pytest.mark.parametrize(
    ("wrong_role", "expected_manifest_type", "expected_validation_type"),
    [
        (
            "artifact_manifest_sha256",
            "application/yaml",
            "application/vnd.qrl.baseline-validation+json",
        ),
        (
            "validation_evidence_sha256",
            "application/vnd.qrl.artifact-manifest+json",
            "application/yaml",
        ),
    ],
)
def test_baseline_promotion_rejects_artifacts_with_wrong_media_roles(
    tmp_path: Path,
    wrong_role: str,
    expected_manifest_type: str,
    expected_validation_type: str,
) -> None:
    layout, blob_store = _published(tmp_path)
    rebuild_registry(layout, blob_store)
    con = open_registry(layout, blob_store)
    try:
        run_row = con.execute("SELECT run_id FROM run_specs LIMIT 1").fetchone()
        assert run_row is not None
        run_id = run_row[0]
    finally:
        con.close()

    manifest_ref = blob_store.put_bytes(b"manifest", media_type=expected_manifest_type)
    validation_ref = blob_store.put_bytes(b"validation", media_type=expected_validation_type)
    row = {
        "promotion_id": "p" * 64,
        "source_run_id": run_id,
        "artifact_manifest_sha256": manifest_ref.sha256,
        "validation_evidence_sha256": validation_ref.sha256,
        "status": "blocked",
        "decided_at": "2026-12-19T00:00:00Z",
    }
    publish_rows(
        layout,
        "baseline-promotion",
        {
            "artifact_refs": [
                {
                    "sha256": ref.sha256,
                    "media_type": ref.media_type,
                    "size_bytes": blob_store.path_for(ref.sha256).stat().st_size,
                }
                for ref in (manifest_ref, validation_ref)
            ],
            "baseline_promotions": [row],
        },
    )
    with pytest.raises(RegistryIntegrityError, match="must reference"):
        rebuild_registry(layout, blob_store)


def _publish_worker(root: str, worker: int, count: int) -> None:
    layout = RegistryLayout(Path(root))
    for index in range(count):
        support.dataset_only_publication(layout, f"ds-{worker}-{index}", f"worker-{worker}")


def test_concurrent_worker_publications_are_all_projected(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    context = multiprocessing.get_context("spawn")
    workers = [
        context.Process(target=_publish_worker, args=(str(layout.root), worker, 6))
        for worker in range(3)
    ]
    for process in workers:
        process.start()
    while any(process.is_alive() for process in workers):
        try:
            rebuild_registry(layout, blobs)
        except ReadModelBusyError:
            time.sleep(0.01)
        time.sleep(0.01)
    for process in workers:
        process.join()
        assert process.exitcode == 0
    report = rebuild_registry(layout, blobs)
    assert report.row_counts["datasets"] == 18
    assert report.publications == 18


def test_version_zero_metric_publications_backfill_to_the_same_read_model(tmp_path: Path) -> None:
    current, blobs = _published(tmp_path / "current")
    rebuild_registry(current, blobs)
    legacy = RegistryLayout(tmp_path / "legacy" / "registry")
    shutil.copytree(current.blobs, legacy.blobs)
    _republish_metrics_as_version_zero(current, legacy)
    rebuild_registry(legacy, BlobStore(legacy.blobs))
    expected = _snapshot(current, blobs)
    actual = _snapshot(legacy, BlobStore(legacy.blobs))
    assert actual["counts"] == expected["counts"]
    # Version 0 cannot state why a value is unavailable or non-finite. Those rows keep
    # their value state and their reason is backfilled empty; unavailable becomes missing.
    for expected_row, actual_row in zip(expected["metrics"], actual["metrics"], strict=True):
        expected_validity = expected_row[7]
        if expected_validity == "unavailable":
            assert actual_row[7:] == ("missing", None)
            assert actual_row[:7] == expected_row[:7]
        elif expected_validity == "non_finite":
            assert actual_row[7:] == ("non_finite", None)
            assert actual_row[:7] == expected_row[:7]
        else:
            assert actual_row == expected_row


def _republish_metrics_as_version_zero(source: RegistryLayout, target: RegistryLayout) -> None:
    """Copy every publication, rewriting metric rows in the version 0 shape."""
    target.publications.mkdir(parents=True)
    for _digest, path in list_publication_files(source):
        document = json.loads(path.read_text(encoding="utf-8"))
        if "metrics" in document["tables"]:
            rows = []
            for row in document["tables"]["metrics"]:
                legacy = {k: v for k, v in row.items() if k not in {"validity", "validity_reason"}}
                if row["validity"] == "non_finite":
                    legacy["value"] = float("nan")
                rows.append(legacy)
            document["tables"]["metrics"] = rows
            document.pop("schema_version", None)
        body = json.dumps(document, sort_keys=True).encode("utf-8")
        new_digest = hashlib.sha256(body).hexdigest()
        (target.publications / f"{new_digest}.json").write_bytes(body)


def test_an_attempt_whose_outcome_disagrees_with_its_evaluation_is_refused(tmp_path: Path) -> None:
    families, plan, effective = support.synthetic_effective()
    layout = RegistryLayout(tmp_path / "registry")
    blobs = BlobStore(layout.blobs)
    work = tmp_path / "work"
    work.mkdir()
    publish_rows(
        layout,
        "planner",
        merge_rows(
            support.dataset_and_feature_rows(),
            plan_rows(families["families"], plan, effective, support.study_fields()),
        ),
    )
    run = next(r for r in plan.runs if r.identity.seed == 1 and r.variants == ("shared",))
    ledger = support.write_scenario(work / "ledger", "complete")
    rows = attempt_with_evaluation_rows(
        blobs,
        identity=run.identity,
        attempt_number=1,
        ledger_dir=ledger,
        window=WINDOW,
        config_bytes=support.config_bytes("shared", 1),
        code_identity=CODE,
    )
    rows["run_attempts"][0]["scientific_outcome"] = "breached"
    publish_rows(layout, "bad-outcome", rows)
    with pytest.raises(RegistryIntegrityError, match="reports breached"):
        rebuild_registry(layout, blobs)


def test_cross_checks_hold_for_the_projected_study(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    report = rebuild_registry(layout, blobs)
    assert report.row_counts["comparison_memberships"] == 3
    assert report.row_counts["study_specs"] == 1
    assert report.blobs_verified == report.row_counts["artifact_refs"]


def test_an_attempt_must_carry_the_resume_identity_of_its_run(tmp_path: Path) -> None:
    layout, blobs = _published(tmp_path)
    _families, plan, _effective = support.synthetic_effective()
    shared = next(r for r in plan.runs if r.identity.seed == 1 and r.variants == ("shared",))
    other = next(r for r in plan.runs if r.variants == ("other",))
    rows = attempt_rows(
        blobs,
        identity=shared.identity,
        attempt_number=2,
        engineering_status="failed",
        config_bytes=config_bytes("shared", 1),
        code_identity=CODE,
        failure_reason="worker exited with status 137",
    )
    # Name the other run's id while keeping the shared run's resume identity: the row
    # is internally consistent, so only the cross-table check can refuse it.
    rows["run_attempts"][0]["run_id"] = other.identity.run_id
    publish_rows(layout, "misfiled-attempt", rows)
    with pytest.raises(RegistryIntegrityError, match="resume identity that is not its run's"):
        rebuild_registry(layout, blobs)
