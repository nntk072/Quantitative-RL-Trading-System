"""The run-metric view over the registry projection matches values computed from the publications.

The fixture is published through the existing study publisher and the run-completion producer, then
rebuilt into the read model. The expected rows are computed in Python from the publication files
themselves, not from the read model, and the source row counts are checked against them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from artifacts.blobs import BlobStore
from experiments.registry import queries
from experiments.registry.catalog import METRIC_CATALOG
from experiments.registry.projection import RebuildReport, open_registry, rebuild_registry
from experiments.registry.records import (
    RegistryLayout,
    list_publication_files,
    parse_publication,
    row_key,
)
from experiments.registry.run_completion import record_run_completion
from experiments.registry.schema import TABLE_BY_NAME
from tests.integration.parity import result_registry_support as support

COLUMNS = (
    "evaluation_id",
    "attempt_id",
    "run_id",
    "seed",
    "evaluation_status",
    "metric_name",
    "metric_window",
    "aggregation",
    "value",
    "unit",
    "validity",
    "validity_reason",
)
Tables = dict[str, dict[tuple[Any, ...], dict[str, Any]]]


@pytest.fixture
def registry(tmp_path: Path) -> tuple[RegistryLayout, BlobStore, RebuildReport]:
    layout = RegistryLayout(tmp_path / "registry")
    work = tmp_path / "work"
    work.mkdir()
    _plan, effective = support.publish_study(layout, work)
    other = effective["other"]
    # A second attempt of the failed run, published through the run-completion producer. It has no
    # evaluation, so it must add no metric rows.
    record_run_completion(
        layout.root,
        effective=other,
        identity=other.run_identity(1),
        attempt_number=2,
        engineering_status="interrupted",
        config_bytes=support.config_bytes("other", 1),
        failure_reason="controller ended while the worker was active",
    )
    blobs = BlobStore(layout.blobs)
    report = rebuild_registry(layout, blobs)
    return layout, blobs, report


def _published_tables(layout: RegistryLayout) -> tuple[Tables, dict[str, int]]:
    """Return the rows of every publication file, collapsed on their keys, and the stated counts.

    Args:
        layout: Registry layout.

    Returns:
        Rows keyed by table and primary key, and the number of rows each table states in total.
    """
    tables: Tables = {}
    stated: dict[str, int] = {}
    for digest, path in list_publication_files(layout):
        publication = parse_publication(path.read_bytes(), digest=digest)
        for name, rows in publication.tables.items():
            bucket = tables.setdefault(name, {})
            stated[name] = stated.get(name, 0) + len(rows)
            for row in rows:
                key = row_key(TABLE_BY_NAME[name], row)
                if key in bucket:
                    assert bucket[key] == row
                bucket[key] = row
    return tables, stated


def _expected_rows(tables: Tables) -> list[tuple[Any, ...]]:
    """Compute the run-metric rows in Python from the publication rows.

    Args:
        tables: Rows keyed by table and primary key.

    Returns:
        One tuple per metric row, in the view's column order.
    """
    expected: list[tuple[Any, ...]] = []
    for metric in tables["metrics"].values():
        evaluation = tables["evaluations"][(metric["evaluation_id"],)]
        attempt = tables["run_attempts"][(evaluation["attempt_id"],)]
        run = tables["run_specs"][(attempt["run_id"],)]
        expected.append(
            (
                evaluation["evaluation_id"],
                attempt["attempt_id"],
                attempt["run_id"],
                run["seed"],
                evaluation["status"],
                metric["metric_name"],
                metric["metric_window"],
                metric["aggregation"],
                metric["value"],
                metric["unit"],
                metric["validity"],
                metric["validity_reason"],
            )
        )
    return sorted(expected, key=_order)


def _order(row: tuple[Any, ...]) -> tuple[str, str, str, str, str]:
    """Return the sort key shared by the SQL ORDER BY and the Python expectation.

    Args:
        row: One run-metric row in the view's column order.

    Returns:
        Attempt, evaluation, metric name, window and aggregation.
    """
    return (row[1], row[0], row[5], row[6], row[7])


def test_run_metric_rows_match_the_publications_and_source_counts(
    registry: tuple[RegistryLayout, BlobStore, RebuildReport],
) -> None:
    layout, blobs, report = registry
    tables, stated = _published_tables(layout)

    con = open_registry(layout, blobs)
    try:
        table = queries.run_metrics(con)
    finally:
        con.close()

    assert table.columns == COLUMNS
    assert table.rows == tuple(sorted(table.rows, key=_order))
    assert list(table.rows) == _expected_rows(tables)

    # Source counts: metric rows as stated by the publications, after identical duplicates are
    # collapsed, equal the read model, and equal the evaluations times the metric catalogue.
    deduplicated = len(tables["metrics"])
    assert report.row_counts["metrics"] == deduplicated
    assert report.duplicate_rows["metrics"] == stated["metrics"] - deduplicated
    assert len(table.rows) == deduplicated
    assert len(table.rows) == len(tables["evaluations"]) * len(METRIC_CATALOG)

    # The interrupted completion adds an attempt but no evaluation, so it has no metric rows.
    evaluated_attempts = {row[1] for row in table.rows}
    assert len(evaluated_attempts) == len(tables["evaluations"])
    assert len(tables["run_attempts"]) == report.row_counts["run_attempts"] == 4
    assert {attempt["engineering_status"] for attempt in tables["run_attempts"].values()} == {
        "succeeded",
        "failed",
        "interrupted",
    }
    assert set(evaluated_attempts) < {key[0] for key in tables["run_attempts"]}

    # The fixture covers both a fully valued evaluation and one with missing values.
    values = [row[8] for row in table.rows]
    assert any(value is None for value in values)
    assert any(value is not None for value in values)
    assert {row[4] for row in table.rows} == {"complete", "no_trade"}


def test_run_metric_filter_is_a_bound_parameter(
    registry: tuple[RegistryLayout, BlobStore, RebuildReport],
) -> None:
    layout, blobs, _report = registry
    con = open_registry(layout, blobs)
    try:
        everything = queries.run_metrics(con).rows
        sharpe = queries.run_metrics(con, metric="sharpe").rows
        hostile = queries.run_metrics(con, metric="sharpe' OR '1'='1").rows
    finally:
        con.close()

    assert len(everything) == 2 * len(METRIC_CATALOG)
    assert [row[5] for row in sharpe] == ["sharpe", "sharpe"]
    assert {row[0] for row in sharpe} == {row[0] for row in everything}
    assert hostile == ()
