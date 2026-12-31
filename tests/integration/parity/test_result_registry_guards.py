"""Guard branches of the result registry: each refusal is exercised with a minimal synthetic input."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import pytest

from artifacts.blobs import BlobStore
from evaluation.ledger import evaluate_episode_ledger, open_episode_ledger, write_episode_ledger
from experiments.registry import projection, publish, queries
from experiments.registry.catalog import METRIC_CATALOG
from experiments.registry.projection import open_registry, rebuild_registry
from experiments.registry.publish import (
    EvaluationLedgerInput,
    _metric_value,
    attempt_rows,
    attempt_with_evaluation_ledgers_rows,
    attempt_with_evaluation_rows,
    merge_rows,
    plan_rows,
    publish_rows,
)
from experiments.registry.records import (
    RegistryIntegrityError,
    RegistryLayout,
    list_publication_files,
    normalize_row,
    parse_publication,
    publication_from_rows,
    store_publication,
)
from experiments.registry.schema import PUBLICATION_SCHEMA, TABLE_BY_NAME
from tests.integration.parity import result_registry_support as support
from tests.integration.parity.result_registry_support import CODE, WINDOW, config_bytes, scalar

RUN_ID = "a" * 64
RESUME_ID = "d" * 64


def _planner(layout: RegistryLayout) -> tuple[Any, dict[str, Any], Any]:
    """Publish only the planner rows and return the plan, effective variants and families."""
    families, plan, effective = support.synthetic_effective()
    publish_rows(
        layout,
        "planner",
        merge_rows(
            support.dataset_and_feature_rows(),
            plan_rows(families["families"], plan, effective, support.study_fields()),
        ),
    )
    return plan, effective, families


def _attempt(layout: RegistryLayout, work: Path, scenario: str, **edits: Any) -> dict[str, Any]:
    """Publish one attempt of the shared seed-1 run, after applying optional row edits."""
    _, plan, _ = support.synthetic_effective()
    run = next(r for r in plan.runs if r.identity.seed == 1 and r.variants == ("shared",))
    ledger = support.write_scenario(work / f"ledger-{scenario}", scenario)
    rows: dict[str, Any] = attempt_with_evaluation_rows(
        BlobStore(layout.blobs),
        identity=run.identity,
        attempt_number=1,
        ledger_dir=ledger,
        window=WINDOW,
        config_bytes=config_bytes("shared", 1),
        code_identity=CODE,
    )
    for table, mutate in edits.items():
        rows = {**rows, table: mutate(rows[table])}
    publish_rows(layout, "guard-attempt", rows)
    return rows


def _rewrite_table(layout: RegistryLayout, table: str, mutate: Callable[[list[Any]], None]) -> None:
    """Rewrite the first publication holding a table, with its rows mutated in place."""
    for _digest, path in list_publication_files(layout):
        document = json.loads(path.read_text(encoding="utf-8"))
        if table in document["tables"]:
            mutate(document["tables"][table])
            body = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
            path.chmod(0o644)
            path.unlink()
            (path.with_name(hashlib.sha256(body).hexdigest() + ".json")).write_bytes(body)
            return
    raise AssertionError(f"no publication holds {table}")


def test_an_outcome_without_any_evaluation_is_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)
    work = tmp_path / "work"
    work.mkdir()
    _attempt(
        layout,
        work,
        "complete",
        evaluations=lambda _rows: [],
        ledger_artifacts=lambda _rows: [],
        metrics=lambda _rows: [],
    )
    with pytest.raises(RegistryIntegrityError, match="evaluations require not_evaluated"):
        rebuild_registry(layout, BlobStore(layout.blobs))


def test_an_evaluation_missing_one_metric_row_is_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)
    work = tmp_path / "work"
    work.mkdir()
    _attempt(layout, work, "complete", metrics=lambda rows: rows[1:])
    with pytest.raises(RegistryIntegrityError, match="metric rows, expected"):
        rebuild_registry(layout, BlobStore(layout.blobs))


def test_an_artifact_whose_recorded_size_is_wrong_is_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)
    work = tmp_path / "work"
    work.mkdir()

    def wrong_size(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**row, "size_bytes": row["size_bytes"] + 1} for row in rows]

    _attempt(layout, work, "complete", artifact_refs=wrong_size)
    with pytest.raises(RegistryIntegrityError, match="has another size"):
        rebuild_registry(layout, BlobStore(layout.blobs))


def test_a_membership_on_an_unregistered_run_is_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)
    _rewrite_table(layout, "run_specs", lambda rows: rows.pop())
    with pytest.raises(RegistryIntegrityError, match="unregistered run"):
        rebuild_registry(layout, BlobStore(layout.blobs))


def test_a_study_with_the_wrong_number_of_unique_runs_is_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)

    def fewer_runs(rows: list[dict[str, Any]]) -> None:
        rows[0]["expected_unique_runs"] = 2

    _rewrite_table(layout, "study_specs", fewer_runs)
    with pytest.raises(RegistryIntegrityError, match="unique runs, expected 2"):
        rebuild_registry(layout, BlobStore(layout.blobs))


def test_a_failed_rebuild_removes_its_staging_file_and_keeps_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    work = tmp_path / "work"
    work.mkdir()
    support.publish_study(layout, work)
    rebuild_registry(layout, BlobStore(layout.blobs))
    before = layout.database.read_bytes()

    def explode(*_args: Any, **_kwargs: Any) -> dict[str, int]:
        raise RuntimeError("disk full while staging")

    monkeypatch.setattr(projection, "_build_database", explode)
    support.dataset_only_publication(layout, "ds-next", "next")
    with pytest.raises(RuntimeError, match="disk full"):
        rebuild_registry(layout, BlobStore(layout.blobs))
    assert layout.database.read_bytes() == before
    assert not list(layout.root.glob(".registry.duckdb.*.staging"))


def test_the_planner_refuses_inconsistent_inputs() -> None:
    families, plan, effective = support.synthetic_effective()
    with pytest.raises(ValueError, match="has no study fields"):
        plan_rows(families["families"], plan, effective, {})
    with pytest.raises(ValueError, match="arm-seed pairs"):
        plan_rows(
            families["families"],
            dataclasses.replace(plan, arm_memberships=plan.arm_memberships + 1),
            effective,
            support.study_fields(),
        )
    with pytest.raises(ValueError, match="has no effective configuration"):
        plan_rows(families["families"], plan, {}, support.study_fields())


def test_evaluation_rows_refuse_empty_identity_and_mismatched_ledgers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    blobs = BlobStore(layout.blobs)
    plan, _, _ = _planner(layout)
    identity = plan.runs[0].identity
    ledger = support.write_scenario(tmp_path / "ledger", "complete")
    kwargs: dict[str, Any] = {
        "identity": identity,
        "attempt_number": 1,
        "ledger_dir": ledger,
        "window": WINDOW,
        "config_bytes": b"x: 1\n",
        "code_identity": CODE,
    }
    with pytest.raises(ValueError, match="must be non-empty"):
        attempt_with_evaluation_rows(blobs, **{**kwargs, "window": ""})

    record = evaluate_episode_ledger(ledger)
    monkeypatch.setattr(
        publish,
        "evaluate_episode_ledger",
        lambda _dir: dataclasses.replace(record, ledger_identity="0" * 64),
    )
    with pytest.raises(ValueError, match="manifest digest"):
        attempt_with_evaluation_rows(blobs, **kwargs)

    monkeypatch.undo()
    real = open_episode_ledger(ledger)
    first = next(name for name in real.table_chunks if real.table_chunks[name])
    chunks = {
        **real.table_chunks,
        first: (dataclasses.replace(real.table_chunks[first][0], sha256="0" * 64),),
    }
    monkeypatch.setattr(
        publish, "open_episode_ledger", lambda _dir: dataclasses.replace(real, table_chunks=chunks)
    )
    with pytest.raises(ValueError, match="differs from its manifest"):
        attempt_with_evaluation_rows(blobs, **kwargs)


def test_model_artifact_digest_joins_published_evaluation_attempt_and_ledger(
    tmp_path: Path,
) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    work = tmp_path / "work"
    work.mkdir()
    plan, _ = support.publish_study(layout, work)
    run_identity = plan.runs[0].identity
    blobs = BlobStore(layout.blobs)
    model_ref = blobs.put_bytes(b"synthetic-model-bundle", media_type="application/octet-stream")
    ledger_dir = support.write_scenario(tmp_path / "joined-ledger", "complete")
    for media_type in ("   ", "application"):
        with pytest.raises(ValueError, match="media_type must be a type/subtype token"):
            attempt_with_evaluation_rows(
                blobs,
                identity=run_identity,
                attempt_number=2,
                ledger_dir=ledger_dir,
                window=WINDOW,
                config_bytes=b"x: model-identity\n",
                code_identity=CODE,
                model_artifact_sha256=model_ref.sha256,
                model_artifact_media_type=media_type,
            )
    rows = attempt_with_evaluation_rows(
        blobs,
        identity=run_identity,
        attempt_number=2,
        ledger_dir=ledger_dir,
        window=WINDOW,
        config_bytes=b"x: model-identity\n",
        code_identity=CODE,
        model_artifact_sha256=model_ref.sha256,
    )
    publish_rows(layout, "model-artifact-join", rows)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        joined = con.execute(
            "SELECT e.model_artifact_sha256, r.run_id, a.attempt_id, e.ledger_identity, "
            "ar.sha256, la.evaluation_id FROM evaluations e "
            "JOIN run_attempts a ON a.attempt_id = e.attempt_id "
            "JOIN run_specs r ON r.run_id = a.run_id "
            "JOIN artifact_refs ar ON ar.sha256 = e.model_artifact_sha256 "
            "JOIN ledger_artifacts la ON la.evaluation_id = e.evaluation_id "
            "WHERE e.model_artifact_sha256 = ?",
            [model_ref.sha256],
        ).fetchall()
    finally:
        con.close()
    assert joined
    assert all(row[0] == model_ref.sha256 and row[1] == run_identity.run_id for row in joined)
    assert all(row[2].endswith("/attempt-002") and row[4] == model_ref.sha256 for row in joined)
    assert all(row[3] == evaluate_episode_ledger(ledger_dir).ledger_identity for row in joined)


def test_multiple_registered_arm_evaluations_share_one_attempt_and_keep_artifact_identity(
    tmp_path: Path,
) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    work = tmp_path / "work"
    work.mkdir()
    plan, _ = support.publish_study(layout, work)
    run_identity = plan.runs[0].identity
    blobs = BlobStore(layout.blobs)
    con = open_registry(layout, blobs)
    try:
        canonical_identity = queries.registered_run_identity(
            con, study_id=support.STUDY, run_id=run_identity.run_id
        )
        with pytest.raises(RegistryIntegrityError, match="exact study/run membership"):
            queries.registered_run_identity(
                con, study_id="unregistered-study", run_id=run_identity.run_id
            )
    finally:
        con.close()
    assert canonical_identity == run_identity
    model_a = blobs.put_bytes(b"multi-arm-test-model-a", media_type="application/octet-stream")
    model_b = blobs.put_bytes(b"multi-arm-test-model-b", media_type="application/octet-stream")
    ledger_a = support.write_scenario(tmp_path / "ledger-a", "complete")
    ledger_b = support.write_scenario(tmp_path / "ledger-b", "no_trade")

    rows = attempt_with_evaluation_ledgers_rows(
        blobs,
        identity=run_identity,
        attempt_number=2,
        evaluations=(
            EvaluationLedgerInput(
                ledger_dir=ledger_a,
                window="development_validation/arm-a",
                model_artifact_sha256=model_a.sha256,
            ),
            EvaluationLedgerInput(
                ledger_dir=ledger_b,
                window="development_validation/arm-b",
                model_artifact_sha256=model_b.sha256,
            ),
        ),
        config_bytes=config_bytes("shared", 1),
        code_identity=CODE,
    )
    assert len(rows["run_attempts"]) == 1
    assert len(rows["evaluations"]) == 2
    assert rows["run_attempts"][0]["scientific_outcome"] == "mixed"
    assert {row["status"] for row in rows["evaluations"]} == {"complete", "no_trade"}
    assert {row["model_artifact_sha256"] for row in rows["evaluations"]} == {
        model_a.sha256,
        model_b.sha256,
    }
    publish_rows(layout, "multi-arm-model-artifact-join", rows)

    partial_rows = attempt_with_evaluation_ledgers_rows(
        blobs,
        identity=run_identity,
        attempt_number=3,
        evaluations=(
            EvaluationLedgerInput(
                ledger_dir=ledger_a,
                window="development_validation/arm-a",
                model_artifact_sha256=model_a.sha256,
            ),
        ),
        config_bytes=config_bytes("shared", 1),
        code_identity=CODE,
        engineering_status="failed",
        failure_reason="second arm ledger could not be staged",
    )
    assert partial_rows["run_attempts"][0]["engineering_status"] == "failed"
    assert partial_rows["run_attempts"][0]["scientific_outcome"] == "complete"
    publish_rows(layout, "partial-multi-arm-failure", partial_rows)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        joined = con.execute(
            "SELECT DISTINCT e.metric_window, e.model_artifact_sha256, e.ledger_identity, "
            "a.attempt_id FROM evaluations e "
            "JOIN run_attempts a ON a.attempt_id = e.attempt_id "
            "JOIN artifact_refs ar ON ar.sha256 = e.model_artifact_sha256 "
            "JOIN ledger_artifacts la ON la.evaluation_id = e.evaluation_id "
            "WHERE a.run_id = ? AND a.attempt_number = ? "
            "AND e.model_artifact_sha256 IN (?, ?) "
            "ORDER BY e.metric_window",
            [run_identity.run_id, 2, model_a.sha256, model_b.sha256],
        ).fetchall()
        failed_attempt = con.execute(
            "SELECT engineering_status, scientific_outcome, failure_reason "
            "FROM run_attempts WHERE attempt_id = ?",
            [partial_rows["run_attempts"][0]["attempt_id"]],
        ).fetchone()
        failed_evaluations = con.execute(
            "SELECT metric_window FROM evaluations WHERE attempt_id = ? ORDER BY metric_window",
            [partial_rows["run_attempts"][0]["attempt_id"]],
        ).fetchall()
    finally:
        con.close()
    assert len(joined) == 2
    assert [row[0] for row in joined] == [
        "development_validation/arm-a",
        "development_validation/arm-b",
    ]
    assert {row[1] for row in joined} == {model_a.sha256, model_b.sha256}
    assert len({row[3] for row in joined}) == 1
    assert failed_attempt == (
        "failed",
        "complete",
        "second arm ledger could not be staged",
    )
    assert failed_evaluations == [("development_validation/arm-a",)]


def test_registered_failed_attempt_is_retained_without_an_evaluation(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    work = tmp_path / "work"
    work.mkdir()
    plan, _ = support.publish_study(layout, work)
    identity = plan.runs[0].identity
    blobs = BlobStore(layout.blobs)

    rows = attempt_rows(
        blobs,
        identity=identity,
        attempt_number=3,
        engineering_status="failed",
        config_bytes=config_bytes("shared", 1),
        code_identity=CODE,
        failure_reason="synthetic pre-ledger validation failure",
    )
    publish_rows(layout, "registered-pre-ledger-failure", rows)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        retained = con.execute(
            "SELECT engineering_status, scientific_outcome, failure_reason "
            "FROM run_attempts WHERE attempt_id = ?",
            [rows["run_attempts"][0]["attempt_id"]],
        ).fetchall()
        evaluation_row = con.execute(
            "SELECT count(*) FROM evaluations WHERE attempt_id = ?",
            [rows["run_attempts"][0]["attempt_id"]],
        ).fetchone()
        assert evaluation_row is not None
        evaluations = evaluation_row[0]
    finally:
        con.close()
    assert retained == [("failed", "not_evaluated", "synthetic pre-ledger validation failure")]
    assert evaluations == 0


def test_an_unavailable_metric_keeps_its_reason_and_a_missing_one_has_none(tmp_path: Path) -> None:
    record = evaluate_episode_ledger(support.write_scenario(tmp_path / "ledger", "complete"))
    assert record.metrics is not None
    unavailable = dataclasses.replace(
        record.metrics,
        breach_event_count=None,
        breach_event_count_availability="breach history was not recorded",
    )
    assert _metric_value(unavailable, "breach_event_count", "breach_event_count_availability") == {
        "value": None,
        "validity": "unavailable",
        "validity_reason": "breach history was not recorded",
    }
    missing = dataclasses.replace(record.metrics, breach_rate=None, breach_rate_availability=None)
    assert _metric_value(missing, "breach_rate", "breach_rate_availability") == {
        "value": None,
        "validity": "missing",
        "validity_reason": None,
    }


def test_an_invalid_episode_keeps_one_not_evaluated_row_per_metric(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    _planner(layout)
    work = tmp_path / "work"
    work.mkdir()
    ledger = work / "empty-equity"
    write_episode_ledger(
        ledger,
        support.spec(),
        equity=[],
        trades=[],
        account_state=[],
        breach_events=[],
        chunk_rows=2,
    )
    _, plan, _ = support.synthetic_effective()
    run = next(r for r in plan.runs if r.identity.seed == 1 and r.variants == ("shared",))
    rows = attempt_with_evaluation_rows(
        BlobStore(layout.blobs),
        identity=run.identity,
        attempt_number=1,
        ledger_dir=ledger,
        window=WINDOW,
        config_bytes=config_bytes("shared", 1),
        code_identity=CODE,
    )
    publish_rows(layout, "invalid-attempt", rows)
    report = rebuild_registry(layout, BlobStore(layout.blobs))
    assert report.row_counts["metrics"] >= len(METRIC_CATALOG)
    con = open_registry(layout, BlobStore(layout.blobs))
    try:
        states = con.execute(
            "SELECT validity, count(*) FROM metrics WHERE evaluation_id IN "
            "(SELECT evaluation_id FROM evaluations WHERE status = 'invalid') GROUP BY validity"
        ).fetchall()
        assert states == [("not_evaluated", len(METRIC_CATALOG))]
        outcome = con.execute(
            "SELECT status, reasons FROM evaluations WHERE status = 'invalid'"
        ).fetchall()
        assert outcome and json.loads(outcome[0][1]) == ["no_equity_observations"]
    finally:
        con.close()


def test_a_normalized_row_must_match_its_table_key_rules() -> None:
    with pytest.raises(RegistryIntegrityError, match="attempt numbers start at 1"):
        normalize_row(
            TABLE_BY_NAME["run_attempts"],
            {
                "attempt_id": f"{RESUME_ID}/attempt-000",
                "run_id": RUN_ID,
                "resume_id": RESUME_ID,
                "attempt_number": 0,
                "engineering_status": "succeeded",
                "scientific_outcome": "complete",
                "failure_reason": None,
                "config_sha256": "b" * 64,
                "code_identity": "code",
            },
        )


def test_publication_builder_refuses_an_empty_producer_and_unknown_tables() -> None:
    with pytest.raises(RegistryIntegrityError, match="producer must be non-empty"):
        publication_from_rows("", {"datasets": []})
    with pytest.raises(RegistryIntegrityError, match="unknown registry table"):
        publication_from_rows("worker", {"nonexistent": []})


def test_publish_rows_accepts_a_publication_stored_before_the_writer_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    store = store_publication

    def store_then_raise(target: RegistryLayout, publication: Any) -> None:
        store(target, publication)
        raise OSError("writer acknowledgement lost")

    monkeypatch.setattr(publish, "store_publication", store_then_raise)

    result = publish.publish_rows(layout, "ambiguous-store", {})

    publication_files = list_publication_files(layout)
    assert len(publication_files) == 1
    assert publication_files[0][1].read_bytes() == result.to_bytes()


def _document_bytes(body: dict[str, Any]) -> tuple[bytes, str]:
    data = json.dumps(body, sort_keys=True).encode("utf-8")
    return data, hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not json at all", "not valid JSON"),
        (
            json.dumps({"schema": PUBLICATION_SCHEMA, "schema_version": 1, "tables": {}}).encode(),
            "no producer",
        ),
        (
            json.dumps(
                {"schema": PUBLICATION_SCHEMA, "schema_version": 1, "producer": "p", "tables": []}
            ).encode(),
            "tables must be a mapping",
        ),
        (
            json.dumps(
                {
                    "schema": PUBLICATION_SCHEMA,
                    "schema_version": 1,
                    "producer": "p",
                    "tables": {"datasets": {}},
                }
            ).encode(),
            "must be a list of objects",
        ),
        (json.dumps([1, 2]).encode(), "wrong schema"),
    ],
)
def test_malformed_publications_are_refused(data: bytes, message: str) -> None:
    with pytest.raises(RegistryIntegrityError, match=message):
        parse_publication(data, digest=hashlib.sha256(data).hexdigest())


def test_a_version_zero_row_that_already_has_validity_is_left_as_written() -> None:
    row = {
        "evaluation_id": "e" * 64,
        "metric_name": "sharpe",
        "metric_window": "holdout",
        "aggregation": "episode",
        "value": None,
        "unit": "ratio",
        "definition": "d",
        "validity": "unavailable",
        "validity_reason": "stated",
    }
    data, digest = _document_bytes(
        {"schema": PUBLICATION_SCHEMA, "producer": "old", "tables": {"metrics": [row]}}
    )
    parsed = parse_publication(data, digest=digest)
    assert parsed.tables["metrics"][0]["validity"] == "unavailable"
    assert parsed.tables["metrics"][0]["validity_reason"] == "stated"


def _built_evaluation(tmp_path: Path) -> tuple[RegistryLayout, BlobStore, str, Path]:
    layout = RegistryLayout(tmp_path / "reg")
    work = tmp_path / "work"
    work.mkdir()
    support.publish_study(layout, work)
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    con = open_registry(layout, blobs)
    try:
        evaluation_id = str(
            scalar(con, "SELECT evaluation_id FROM evaluations WHERE status = 'complete'")
        )
        config_sha = str(
            scalar(
                con,
                "SELECT a.config_sha256 FROM run_attempts AS a JOIN evaluations AS e "
                "ON e.attempt_id = a.attempt_id WHERE e.evaluation_id = ?",
                [evaluation_id],
            )
        )
    finally:
        con.close()
    return layout, blobs, evaluation_id, blobs.path_for(config_sha)


def test_lineage_refuses_a_missing_configuration_blob(tmp_path: Path) -> None:
    layout, blobs, evaluation_id, config_path = _built_evaluation(tmp_path)
    con = open_registry(layout, blobs)
    try:
        config_path.chmod(0o644)
        config_path.unlink()
        with pytest.raises(RegistryIntegrityError, match="configuration blob"):
            queries.lineage(con, blobs, evaluation_id=evaluation_id, metric="sharpe")
    finally:
        con.close()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("row_count", "row_count + 1", "row count differs"), ("first_row", "7", "out of order")],
)
def test_lineage_detects_a_read_model_that_disagrees_with_its_chunks(
    tmp_path: Path, column: str, value: str, message: str
) -> None:
    layout, blobs, evaluation_id, _ = _built_evaluation(tmp_path)
    writer = duckdb.connect(str(layout.database))
    try:
        writer.execute(
            f"UPDATE ledger_artifacts SET {column} = {value} "
            "WHERE evaluation_id = ? AND table_name = 'trades'",
            [evaluation_id],
        )
    finally:
        writer.close()
    con = duckdb.connect(str(layout.database), read_only=True)
    try:
        with pytest.raises(RegistryIntegrityError, match=message):
            queries.lineage(con, blobs, evaluation_id=evaluation_id, metric="sharpe")
    finally:
        con.close()


def test_the_read_model_stores_the_exact_publication_fingerprint(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    support.dataset_only_publication(layout, "ds-only", "only")
    report = rebuild_registry(layout, BlobStore(layout.blobs))
    digests = [digest for digest, _ in list_publication_files(layout)]
    assert report.fingerprint == projection.fingerprint_of(digests)
    assert report.publications == 1


def test_merge_rows_keeps_the_order_of_its_parts() -> None:
    merged = merge_rows({"datasets": [{"a": 1}]}, {"datasets": [{"a": 2}], "feature_sets": []})
    assert merged == {"datasets": [{"a": 1}, {"a": 2}], "feature_sets": []}


def test_a_corrupt_read_model_file_is_not_current_and_is_rebuilt(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    support.dataset_only_publication(layout, "ds-one", "one")
    blobs = BlobStore(layout.blobs)
    rebuild_registry(layout, blobs)
    layout.database.write_bytes(b"this is not a duckdb file")
    assert not projection.registry_is_current(layout)
    assert projection.ensure_registry(layout, blobs) is True
    assert projection.registry_is_current(layout)
    con = open_registry(layout, blobs)
    try:
        assert scalar(con, "SELECT count(*) FROM datasets") == 1
    finally:
        con.close()


def test_a_database_without_registry_metadata_is_not_current(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    support.dataset_only_publication(layout, "ds-one", "one")
    layout.root.mkdir(parents=True, exist_ok=True)
    empty = duckdb.connect(str(layout.database))
    empty.close()
    assert not projection.registry_is_current(layout)


def test_a_boolean_column_refuses_a_number() -> None:
    with pytest.raises(RegistryIntegrityError, match="must be a boolean"):
        normalize_row(
            TABLE_BY_NAME["evaluations"],
            {
                "evaluation_id": "e" * 64,
                "attempt_id": f"{RESUME_ID}/attempt-001",
                "ledger_identity": "b" * 64,
                "model_artifact_sha256": None,
                "engine_version": "engine",
                "metric_definition_version": "metrics",
                "metric_window": "holdout",
                "status": "complete",
                "is_invalid": 0,
                "is_breached": False,
                "is_incomplete": False,
                "is_no_trade": False,
                "is_negative": False,
                "reasons": "[]",
                "ledger_rows": "{}",
            },
        )


def test_a_dataset_row_records_the_resolved_identity(tmp_path: Path) -> None:
    from types import SimpleNamespace

    resolved = SimpleNamespace(
        identity="d" * 64,
        root=tmp_path,
        source_id="mt5-export",
        instrument_id="US100.cash",
        event_kind="bar",
        row_count=42,
    )
    rows = publish.dataset_row(resolved)  # type: ignore[arg-type]
    assert rows == {
        "datasets": [
            {
                "dataset_id": "d" * 64,
                "root": str(tmp_path.resolve()),
                "source_id": "mt5-export",
                "instrument_id": "US100.cash",
                "event_kind": "bar",
                "row_count": 42,
            }
        ]
    }
