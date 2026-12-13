"""Row validation, canonical publications and the v0 backfill of the result registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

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

RUN_ID = "a" * 64
RESUME_ID = "d" * 64
ATTEMPT_ID = f"{RESUME_ID}/attempt-001"
SHA = "b" * 64


def _metric(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "evaluation_id": "e" * 64,
        "metric_name": "sharpe",
        "metric_window": "holdout",
        "aggregation": "episode",
        "value": 0.5,
        "unit": "ratio",
        "definition": "Annualised Sharpe ratio of bar returns.",
        "validity": "valid",
        "validity_reason": None,
    }
    row.update(over)
    return row


def _attempt(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "attempt_id": ATTEMPT_ID,
        "run_id": RUN_ID,
        "resume_id": RESUME_ID,
        "attempt_number": 1,
        "engineering_status": "succeeded",
        "scientific_outcome": "complete",
        "failure_reason": None,
        "config_sha256": SHA,
        "code_identity": "code-1",
    }
    row.update(over)
    return row


def _evaluation(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "evaluation_id": "e" * 64,
        "attempt_id": ATTEMPT_ID,
        "ledger_identity": SHA,
        "engine_version": "engine-1",
        "metric_definition_version": "metrics-1",
        "metric_window": "holdout",
        "status": "complete",
        "is_invalid": False,
        "is_breached": False,
        "is_incomplete": False,
        "is_no_trade": False,
        "is_negative": False,
        "reasons": "[]",
        "ledger_rows": '{"trades": 2}',
    }
    row.update(over)
    return row


def test_a_valid_metric_row_is_normalized_with_a_float_value() -> None:
    row = normalize_row(TABLE_BY_NAME["metrics"], _metric(value=3))
    assert row["value"] == 3.0
    assert isinstance(row["value"], float)


@pytest.mark.parametrize(
    ("table", "row", "message"),
    [
        ("metrics", {**_metric(), "extra": 1}, "columns differ"),
        ("metrics", {k: v for k, v in _metric().items() if k != "unit"}, "columns differ"),
        ("metrics", _metric(unit=None), "may not be null"),
        ("metrics", _metric(value=float("nan"), validity="non_finite"), "not finite"),
        ("metrics", _metric(value=float("inf"), validity="non_finite"), "not finite"),
        ("metrics", _metric(value=True), "must be a number or null"),
        ("metrics", _metric(validity="guessed"), "must be one of"),
        ("metrics", _metric(metric_name=""), "non-empty string"),
        ("metrics", _metric(value=None), "present exactly when"),
        ("metrics", _metric(validity="missing", value=0.0), "present exactly when"),
        ("metrics", _metric(validity="unavailable", value=None), "needs a reason"),
        (
            "run_specs",
            {
                "run_id": RUN_ID,
                "design_id": "d",
                "seed": -1,
                "resume_id": "r",
                "variant_names": "[]",
                "implementation_digests": "{}",
            },
            "non-negative",
        ),
        (
            "run_specs",
            {
                "run_id": RUN_ID,
                "design_id": "d",
                "seed": True,
                "resume_id": "r",
                "variant_names": "[]",
                "implementation_digests": "{}",
            },
            "non-negative",
        ),
    ],
)
def test_rows_outside_the_declared_domain_are_refused(
    table: str, row: dict[str, Any], message: str
) -> None:
    with pytest.raises(RegistryIntegrityError, match=message):
        normalize_row(TABLE_BY_NAME[table], row)


def test_attempt_ids_must_name_their_resume_identity_and_number() -> None:
    with pytest.raises(RegistryIntegrityError, match="attempt_id must name"):
        normalize_row(TABLE_BY_NAME["run_attempts"], _attempt(attempt_number=2))


def test_attempt_ids_name_the_resume_identity_not_the_run() -> None:
    table = TABLE_BY_NAME["run_attempts"]
    run_named = _attempt(attempt_id=f"{RUN_ID}/attempt-001")
    with pytest.raises(RegistryIntegrityError, match="attempt_id must name"):
        normalize_row(table, run_named)
    row = normalize_row(table, _attempt())
    assert row["run_id"] == RUN_ID
    assert row["resume_id"] == RESUME_ID
    assert row["attempt_id"] == f"{RESUME_ID}/attempt-001"


def test_run_attempts_without_a_resume_identity_are_refused() -> None:
    row = _attempt()
    row.pop("resume_id")
    with pytest.raises(RegistryIntegrityError, match="columns differ"):
        normalize_row(TABLE_BY_NAME["run_attempts"], row)


def test_only_succeeded_attempts_carry_an_outcome() -> None:
    row = _attempt(engineering_status="failed", failure_reason="oom")
    with pytest.raises(RegistryIntegrityError, match="only succeeded attempts"):
        normalize_row(TABLE_BY_NAME["run_attempts"], row)
    failed = _attempt(
        engineering_status="failed", scientific_outcome="not_evaluated", failure_reason="oom"
    )
    assert normalize_row(TABLE_BY_NAME["run_attempts"], failed)["failure_reason"] == "oom"


def test_failed_attempts_need_a_reason() -> None:
    row = _attempt(engineering_status="interrupted", scientific_outcome="not_evaluated")
    with pytest.raises(RegistryIntegrityError, match="need a failure reason"):
        normalize_row(TABLE_BY_NAME["run_attempts"], row)


def test_evaluation_flags_agree_with_status_and_json_fields() -> None:
    table = TABLE_BY_NAME["evaluations"]
    with pytest.raises(RegistryIntegrityError, match="disagree"):
        normalize_row(table, _evaluation(status="invalid"))
    with pytest.raises(RegistryIntegrityError, match="no outcome flags"):
        normalize_row(table, _evaluation(is_breached=True))
    with pytest.raises(RegistryIntegrityError, match="is not JSON"):
        normalize_row(table, _evaluation(reasons="[oops"))
    with pytest.raises(RegistryIntegrityError, match="wrong JSON type"):
        normalize_row(table, _evaluation(reasons="{}"))


def test_publication_bytes_are_canonical_and_named_by_their_digest() -> None:
    publication = publication_from_rows(
        "worker-a", {"datasets": [_dataset("ds-b"), _dataset("ds-a")]}
    )
    payload = publication.to_bytes()
    assert payload == publication.to_bytes()
    assert publication.digest() == hashlib.sha256(payload).hexdigest()
    ids = [row["dataset_id"] for row in publication.tables["datasets"]]
    assert ids == ["ds-a", "ds-b"]
    parsed = parse_publication(payload, digest=publication.digest())
    assert parsed.tables == publication.tables


def test_a_publication_whose_bytes_do_not_match_its_name_is_refused() -> None:
    payload = publication_from_rows("worker", {"datasets": [_dataset("ds")]}).to_bytes()
    with pytest.raises(RegistryIntegrityError, match="do not match their name"):
        parse_publication(payload, digest="c" * 64)


def _document(body: dict[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True).encode("utf-8")


def test_unknown_schema_version_or_table_is_refused() -> None:
    future = {"schema": PUBLICATION_SCHEMA, "schema_version": 7, "producer": "p", "tables": {}}
    data = _document(future)
    with pytest.raises(RegistryIntegrityError, match="unsupported version"):
        parse_publication(data, digest=hashlib.sha256(data).hexdigest())
    unknown = {
        "schema": PUBLICATION_SCHEMA,
        "schema_version": 1,
        "producer": "p",
        "tables": {"not_a_table": []},
    }
    data = _document(unknown)
    with pytest.raises(RegistryIntegrityError, match="unknown table"):
        parse_publication(data, digest=hashlib.sha256(data).hexdigest())
    wrong = {"schema": "other", "schema_version": 1, "producer": "p", "tables": {}}
    data = _document(wrong)
    with pytest.raises(RegistryIntegrityError, match="wrong schema"):
        parse_publication(data, digest=hashlib.sha256(data).hexdigest())


def test_version_zero_metric_rows_are_backfilled_from_their_values() -> None:
    """A v0 publication had no validity. Null stays missing; NaN becomes non_finite."""
    row_nan = _metric(metric_name="profit_factor", value=float("nan"))
    row_none = _metric(metric_name="sortino", value=None)
    row_value = _metric(metric_name="sharpe", value=0.25)
    for row in (row_nan, row_none, row_value):
        row.pop("validity")
        row.pop("validity_reason")
    body = {
        "schema": PUBLICATION_SCHEMA,
        "producer": "old-writer",
        "tables": {"metrics": [row_nan, row_none, row_value]},
    }
    data = _document(body)
    parsed = parse_publication(data, digest=hashlib.sha256(data).hexdigest())
    by_name = {row["metric_name"]: row for row in parsed.tables["metrics"]}
    assert by_name["profit_factor"]["validity"] == "non_finite"
    assert by_name["profit_factor"]["value"] is None
    assert by_name["sortino"]["validity"] == "missing"
    assert by_name["sharpe"]["validity"] == "valid"
    assert by_name["sharpe"]["value"] == 0.25


def test_store_writes_once_and_refuses_a_corrupted_name(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    publication = publication_from_rows("worker", {"datasets": [_dataset("ds")]})
    path = store_publication(layout, publication)
    assert store_publication(layout, publication) == path
    path.chmod(0o644)
    path.write_bytes(b"{}")
    with pytest.raises(RegistryIntegrityError, match="different bytes"):
        store_publication(layout, publication)


def test_stray_files_in_the_publication_store_are_refused(tmp_path: Path) -> None:
    layout = RegistryLayout(tmp_path / "reg")
    layout.publications.mkdir(parents=True)
    (layout.publications / ".partial.tmp").write_bytes(b"ignored")
    assert list_publication_files(layout) == []
    (layout.publications / "notes.txt").write_bytes(b"x")
    with pytest.raises(RegistryIntegrityError, match="unexpected file"):
        list_publication_files(layout)


def _dataset(dataset_id: str) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "root": "/synthetic",
        "source_id": "synthetic",
        "instrument_id": "US100.cash",
        "event_kind": "bar",
        "row_count": 1,
    }
