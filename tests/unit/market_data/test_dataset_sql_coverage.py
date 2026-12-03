"""Read-model guards, plan scan lookup, empty-selection and no-row summaries in market_data.dataset_sql."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest

from market_data import dataset_sql as dsql
from market_data.arrow_schemas import QUOTE_QUALITY_SCHEMA
from market_data.partitioned_bars import ResolvedDataset


class _Rows:
    """Result of one scripted ``execute`` call."""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _ScriptedConnection:
    """DuckDB stand-in that answers each ``execute`` with the next scripted result."""

    def __init__(self, *results: list[tuple[Any, ...]]) -> None:
        self._results = list(results)

    def execute(self, sql: str, params: Any = None) -> _Rows:
        return _Rows(self._results.pop(0))


def _empty_dataset(tmp_path: Path) -> ResolvedDataset:
    return ResolvedDataset(
        root=tmp_path,
        identity="0" * 64,
        source_id="unit_source",
        instrument_id="US100",
        event_kind="quote",
        row_count=0,
        partitions=(),
    )


def test_read_model_with_no_fingerprint_tables_does_not_match(tmp_path: Path) -> None:
    db_path = tmp_path / "read_model.duckdb"
    duckdb.connect(str(db_path)).close()

    assert dsql.read_model_matches(db_path, []) is False


def test_find_scan_searches_inside_nested_lists_of_plan_nodes() -> None:
    plan: list[Any] = [
        {"name": "PROJECTION"},
        {"extra_info": {"Filename(s)": "/data/part_0000.parquet"}},
    ]

    found = dsql._find_scan(plan)

    assert found == {"Filename(s)": "/data/part_0000.parquet"}


def test_find_scan_returns_none_when_no_node_reports_filenames() -> None:
    assert dsql._find_scan({"children": [{"name": "FILTER"}, ["plain", 1]]}) is None


def test_explain_range_refuses_a_plan_without_a_parquet_scan() -> None:
    plan = {"children": [{"name": "FILTER"}], "io": {"total_bytes_read": 0}}
    con: Any = _ScriptedConnection(
        [("/data/part_0000.parquet",)],
        [("explain", json.dumps(plan))],
    )

    with pytest.raises(RuntimeError, match="EXPLAIN ANALYZE reported no Parquet scan"):
        dsql.explain_date_range(
            con, "unit-identity", start_date="2026-01-02", end_date="2026-01-02"
        )


def test_failed_population_closes_the_ephemeral_connection_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse_population(con: duckdb.DuckDBPyConnection, datasets: Any) -> None:
        raise RuntimeError("population refused")

    monkeypatch.setattr(dsql, "_populate", refuse_population)

    with pytest.raises(RuntimeError, match="population refused"):
        dsql.open_ephemeral_read_model([])


def test_quote_quality_with_no_selected_partitions_returns_an_empty_schema_table(
    tmp_path: Path,
) -> None:
    con = duckdb.connect(":memory:")

    table = dsql.quote_quality_by_day_sql(con, _empty_dataset(tmp_path))

    assert table.num_rows == 0
    assert table.schema.equals(QUOTE_QUALITY_SCHEMA)


def test_equity_summary_without_a_row_is_refused() -> None:
    con: Any = _ScriptedConnection([])

    with pytest.raises(RuntimeError, match="equity summary returned no row"):
        dsql.equity_run_metrics_sql(con, ["/data/equity_0000.parquet"])


def test_trade_summary_without_a_row_is_refused() -> None:
    con: Any = _ScriptedConnection([])

    with pytest.raises(RuntimeError, match="trade summary returned no row"):
        dsql.trade_run_metrics_sql(con, ["/data/trades_0000.parquet"])
