"""Quote and feature publishers, quality and coverage views, ledger run metrics (DATA-QUERY).

All fixtures are synthetic. Every DuckDB value is compared with an independent Python value that is
computed from the inputs with pandas or NumPy, not from the view code under test.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from evaluation.ledger.reader import open_episode_ledger
from evaluation.ledger.schema import TABLE_SCHEMAS, EpisodeLedgerSpec
from evaluation.ledger.writer import write_episode_ledger
from market_data import dataset_sql as sql
from market_data import dataset_views as dv
from market_data import partitioned_bars as pb
from market_data.arrow_schemas import FEATURE_ROW_SCHEMA_ID, QUOTE_SCHEMA
from market_data.event_schemas import FEATURE_ROW_SCHEMA

_UTC_NS = pa.timestamp("ns", tz="UTC")

INSTRUMENT = "US100.cash"
QUOTE_SOURCE = "fixture-quotes"
FEATURE_SET = "fixture-features"
FEATURE_NAMES = ["f0", "f1", "f2"]


def _ns(text: str) -> int:
    return int(pd.Timestamp(text, tz="UTC").value)


def _quote_table(
    rows: Sequence[tuple[str, float | None, float | None]], *, source: str = QUOTE_SOURCE
) -> pa.Table:
    """Build a normalized quote table; None marks a missing side, never a zero."""
    count = len(rows)
    times = pa.array([_ns(stamp) for stamp, _, _ in rows], type=pa.int64()).cast(_UTC_NS)
    return pa.table(
        {
            "event_time": times,
            "available_at": times,
            "source_sequence": pa.array(range(count), type=pa.int64()),
            "instrument_id": pa.array([INSTRUMENT] * count, type=pa.string()),
            "source_id": pa.array([source] * count, type=pa.string()),
            "schema_id": pa.array(["market-event.v1"] * count, type=pa.string()),
            "bid": pa.array([bid for _, bid, _ in rows], type=pa.float64()),
            "ask": pa.array([ask for _, _, ask in rows], type=pa.float64()),
            "bid_size": pa.array([None] * count, type=pa.float64()),
            "ask_size": pa.array([None] * count, type=pa.float64()),
            "source_flags": pa.array([0] * count, type=pa.int32()),
        },
        schema=QUOTE_SCHEMA,
    )


VALID_QUOTES: list[tuple[str, float | None, float | None]] = [
    ("2024-12-30T10:00:00Z", 100.0, 100.5),
    ("2024-12-30T10:00:01Z", 100.1, None),
    ("2024-12-30T10:00:02Z", None, None),
    ("2024-12-30T10:00:03Z", 100.2, 100.9),
    ("2024-12-31T00:00:00Z", 99.0, 99.25),
    ("2024-12-31T23:59:59Z", None, 99.75),
]


def _independent_quote_quality(
    rows: Sequence[tuple[str, float | None, float | None]],
) -> pd.DataFrame:
    """Per-day quote quality from raw inputs with pandas, independent of the views."""
    frame = pd.DataFrame(rows, columns=["stamp", "bid", "ask"])
    frame["date"] = pd.to_datetime(frame["stamp"], utc=True).dt.strftime("%Y-%m-%d")
    out = []
    for day, group in frame.groupby("date", sort=True):
        both = group["bid"].notna() & group["ask"].notna()
        spread = (group.loc[both, "ask"] - group.loc[both, "bid"]).astype(float)
        out.append(
            {
                "date": day,
                "row_count": len(group),
                "one_sided_count": int((group["bid"].isna() != group["ask"].isna()).sum()),
                "empty_count": int((group["bid"].isna() & group["ask"].isna()).sum()),
                "crossed_count": int((group.loc[both, "bid"] > group.loc[both, "ask"]).sum()),
                "min_spread": float(spread.min()) if len(spread) else None,
                "max_spread": float(spread.max()) if len(spread) else None,
            }
        )
    return pd.DataFrame(out)


def _publish_quotes(
    store: Path, rows: Sequence[tuple[str, float | None, float | None]]
) -> pb.ResolvedDataset:
    published = pb.publish_quote_dataset(
        _quote_table(rows), store, instrument_id=INSTRUMENT, source_id=QUOTE_SOURCE
    )
    return pb.resolve_dataset(published.path)


def _feature_table(
    stamps: Sequence[str],
    values: Sequence[list[float | None]],
    *,
    available: Sequence[str] | None = None,
) -> pa.Table:
    count = len(stamps)
    times = pa.array([_ns(stamp) for stamp in stamps], type=pa.int64()).cast(_UTC_NS)
    known = pa.array([_ns(s) for s in available or stamps], type=pa.int64()).cast(_UTC_NS)
    return pa.table(
        {
            "event_time": times,
            "available_at": known,
            "instrument_id": pa.array([INSTRUMENT] * count, type=pa.string()),
            "feature_set_id": pa.array([FEATURE_SET] * count, type=pa.string()),
            "feature_version": pa.array(["v1"] * count, type=pa.string()),
            "content_hash": pa.array(["h" * 8] * count, type=pa.string()),
            "schema_id": pa.array([FEATURE_ROW_SCHEMA_ID] * count, type=pa.string()),
            "session_eligible": pa.array([True] * count, type=pa.bool_()),
            "values": pa.array(list(values), type=FEATURE_ROW_SCHEMA.field("values").type),
        },
        schema=FEATURE_ROW_SCHEMA,
    )


FEATURE_STAMPS = [
    "2024-12-30T09:00:00Z",
    "2024-12-30T09:01:00Z",
    "2024-12-31T09:00:00Z",
    "2024-12-31T09:01:00Z",
]
FEATURE_VALUES: list[list[float | None]] = [
    [1.0, None, 3.0],
    [2.0, 5.0, None],
    [None, 6.0, 7.0],
    [4.0, 8.0, 9.0],
]


def _publish_features(store: Path) -> pb.ResolvedDataset:
    published = pb.publish_feature_row_dataset(
        _feature_table(FEATURE_STAMPS, FEATURE_VALUES),
        store,
        feature_set_id=FEATURE_SET,
        instrument_id=INSTRUMENT,
        feature_names=FEATURE_NAMES,
    )
    return pb.resolve_dataset(published.path)


def _con(dataset: pb.ResolvedDataset) -> duckdb.DuckDBPyConnection:
    return sql.open_ephemeral_read_model([dataset])


def test_quote_publish_verifies_and_sql_quality_matches_arrow_and_pandas(tmp_path: Path) -> None:
    dataset = _publish_quotes(tmp_path / "store", VALID_QUOTES)
    pb.verify_dataset(dataset)
    arrow = dv.quote_quality_by_day(dataset)
    con = _con(dataset)
    try:
        sql_view = sql.quote_quality_by_day_sql(con, dataset)
    finally:
        con.close()
    expected = _independent_quote_quality(VALID_QUOTES)
    assert arrow.schema == dv.QUOTE_QUALITY_SCHEMA
    assert sql_view.to_pylist() == arrow.to_pylist()
    assert arrow.column("date").to_pylist() == expected["date"].tolist()
    assert arrow.column("row_count").to_pylist() == expected["row_count"].tolist()
    assert arrow.column("one_sided_count").to_pylist() == expected["one_sided_count"].tolist()
    assert arrow.column("empty_count").to_pylist() == expected["empty_count"].tolist()
    assert arrow.column("crossed_count").to_pylist() == [0, 0]
    assert arrow.column("min_spread").to_pylist() == pytest.approx(expected["min_spread"].tolist())
    assert arrow.column("max_spread").to_pylist() == pytest.approx(expected["max_spread"].tolist())
    assert int(np.sum(arrow.column("row_count").to_numpy())) == len(VALID_QUOTES)


def test_quote_quality_counts_crossed_quotes_in_both_engines(tmp_path: Path) -> None:
    """Crossed quotes must show in the quality view even though the publisher refuses them.

    The helper below writes the layout without validation, the way an older unvalidated source
    would have.
    """
    rows = [("2024-12-30T10:00:00Z", 100.6, 100.4), ("2024-12-30T10:00:01Z", 100.0, 100.5)]
    table = _quote_table(rows)
    published = pb._publish_partitions(
        table,
        tmp_path / "store",
        source_sha256="0" * 64,
        source_id=QUOTE_SOURCE,
        instrument_id=INSTRUMENT,
        event_kind="quote",
    )
    dataset = pb.resolve_dataset(published.path)
    con = _con(dataset)
    try:
        sql_view = sql.quote_quality_by_day_sql(con, dataset)
    finally:
        con.close()
    arrow = dv.quote_quality_by_day(dataset)
    assert arrow.column("crossed_count").to_pylist() == [1]
    assert sql_view.column("crossed_count").to_pylist() == [1]
    assert arrow.column("min_spread").to_pylist() == pytest.approx([-0.2])
    assert arrow.column("max_spread").to_pylist() == pytest.approx([0.5])


def test_quote_quality_date_range_selects_the_same_partitions_in_both_engines(
    tmp_path: Path,
) -> None:
    dataset = _publish_quotes(tmp_path / "store", VALID_QUOTES)
    con = _con(dataset)
    try:
        sql_view = sql.quote_quality_by_day_sql(
            con, dataset, start_date="2024-12-31", end_date="2024-12-31"
        )
    finally:
        con.close()
    arrow = dv.quote_quality_by_day(dataset, start_date="2024-12-31", end_date="2024-12-31")
    assert arrow.column("date").to_pylist() == ["2024-12-31"]
    assert sql_view.to_pylist() == arrow.to_pylist()


def test_quote_publisher_refuses_invalid_inputs(tmp_path: Path) -> None:
    store = tmp_path / "store"
    with pytest.raises(ValueError, match="failed validation"):
        pb.publish_quote_dataset(
            _quote_table([("2024-12-30T10:00:00Z", 100.6, 100.4)]),
            store,
            instrument_id=INSTRUMENT,
            source_id=QUOTE_SOURCE,
        )
    with pytest.raises(ValueError, match="instrument_id must be"):
        pb.publish_quote_dataset(
            _quote_table(VALID_QUOTES), store, instrument_id="OTHER", source_id=QUOTE_SOURCE
        )
    with pytest.raises(ValueError, match="source_id must be"):
        pb.publish_quote_dataset(
            _quote_table(VALID_QUOTES), store, instrument_id=INSTRUMENT, source_id="other"
        )
    with pytest.raises(ValueError, match="QUOTE_SCHEMA"):
        pb.publish_quote_dataset(
            _quote_table(VALID_QUOTES).drop_columns(["bid_size"]),
            store,
            instrument_id=INSTRUMENT,
            source_id=QUOTE_SOURCE,
        )
    with pytest.raises(ValueError, match="no '/'"):
        pb.publish_quote_dataset(
            _quote_table(VALID_QUOTES), store, instrument_id="a/b", source_id=QUOTE_SOURCE
        )


def test_quote_publish_identity_is_stable_for_identical_input(tmp_path: Path) -> None:
    first = pb.publish_quote_dataset(
        _quote_table(VALID_QUOTES), tmp_path / "a", instrument_id=INSTRUMENT, source_id=QUOTE_SOURCE
    )
    again = pb.publish_quote_dataset(
        _quote_table(VALID_QUOTES), tmp_path / "a", instrument_id=INSTRUMENT, source_id=QUOTE_SOURCE
    )
    changed = pb.publish_quote_dataset(
        _quote_table(VALID_QUOTES[:-1]),
        tmp_path / "a",
        instrument_id=INSTRUMENT,
        source_id=QUOTE_SOURCE,
    )
    assert first.identity == again.identity
    assert changed.identity != first.identity


def test_tampered_quote_partition_fails_verification(tmp_path: Path) -> None:
    dataset = _publish_quotes(tmp_path / "store", VALID_QUOTES)
    target = dataset.root / dataset.partitions[0].path
    table = pq.read_table(target)
    bid = table.column("bid").to_pylist()
    bid[0] = 1.0
    pq.write_table(
        table.set_column(table.schema.get_field_index("bid"), "bid", pa.array(bid)), target
    )
    with pytest.raises(pb.DatasetResolutionError, match="content hash mismatch"):
        pb.verify_dataset(dataset)


def test_feature_publish_verifies_and_coverage_matches_sql_and_numpy(tmp_path: Path) -> None:
    dataset = _publish_features(tmp_path / "store")
    pb.verify_dataset(dataset)
    arrow = dv.feature_coverage_by_day(dataset)
    con = _con(dataset)
    try:
        sql_view = sql.feature_coverage_by_day_sql(con, dataset)
    finally:
        con.close()
    assert sql_view.to_pylist() == arrow.to_pylist()

    values = np.array(
        [[np.nan if v is None else v for v in row] for row in FEATURE_VALUES], dtype=float
    )
    expected: list[tuple[str, int, int, int, float]] = []
    for day, rows in (("2024-12-30", values[:2]), ("2024-12-31", values[2:])):
        present = (~np.isnan(rows)).sum(axis=0)
        for position in range(rows.shape[1]):
            expected.append(
                (day, position, len(rows), int(present[position]), present[position] / len(rows))
            )
    observed = [
        (
            r["date"],
            r["feature_index"],
            r["row_count"],
            r["non_null_count"],
            r["coverage"],
        )
        for r in arrow.to_pylist()
    ]
    assert observed == expected


def test_feature_publisher_refuses_width_mixed_sets_and_future_rows(tmp_path: Path) -> None:
    store = tmp_path / "store"
    stamps, values = FEATURE_STAMPS[:2], FEATURE_VALUES[:2]
    with pytest.raises(ValueError, match="width"):
        pb.publish_feature_row_dataset(
            _feature_table(stamps, values),
            store,
            feature_set_id=FEATURE_SET,
            instrument_id=INSTRUMENT,
            feature_names=["only_one"],
        )
    with pytest.raises(ValueError, match="feature_set_id must be"):
        pb.publish_feature_row_dataset(
            _feature_table(stamps, values),
            store,
            feature_set_id="other-set",
            instrument_id=INSTRUMENT,
            feature_names=FEATURE_NAMES,
        )
    future = _feature_table(stamps, values, available=["2024-12-31T00:00:00Z"] * 2)
    with pytest.raises(ValueError, match="after its event_time"):
        pb.publish_feature_row_dataset(
            future,
            store,
            feature_set_id=FEATURE_SET,
            instrument_id=INSTRUMENT,
            feature_names=FEATURE_NAMES,
        )


def test_feature_views_on_an_empty_dataset_are_empty(tmp_path: Path) -> None:
    published = pb.publish_feature_row_dataset(
        _feature_table([], []),
        tmp_path / "store",
        feature_set_id=FEATURE_SET,
        instrument_id=INSTRUMENT,
        feature_names=FEATURE_NAMES,
    )
    dataset = pb.resolve_dataset(published.path)
    con = _con(dataset)
    try:
        assert sql.feature_coverage_by_day_sql(con, dataset).num_rows == 0
    finally:
        con.close()
    assert dv.feature_coverage_by_day(dataset).num_rows == 0


def test_verify_rejects_a_partition_with_a_different_schema(tmp_path: Path) -> None:
    dataset = _publish_quotes(tmp_path / "store", VALID_QUOTES)
    target = dataset.root / dataset.partitions[0].path
    pq.write_table(pq.read_table(target).drop_columns(["bid_size"]), target)
    with pytest.raises(pb.DatasetResolutionError, match="schema differs"):
        pb.verify_dataset(dataset)


def test_verify_rejects_rows_whose_source_differs_from_the_manifest(tmp_path: Path) -> None:
    """The publisher refuses foreign sources, so this builds the layout without validation."""
    table = _quote_table(VALID_QUOTES, source="someone-else")
    published = pb._publish_partitions(
        table,
        tmp_path / "store",
        source_sha256="0" * 64,
        source_id=QUOTE_SOURCE,
        instrument_id=INSTRUMENT,
        event_kind="quote",
    )
    with pytest.raises(pb.DatasetResolutionError, match="partition source mismatch"):
        pb.verify_dataset(pb.resolve_dataset(published.path))


def _ledger(directory: Path, equity: list[float | None], trades: list[dict[str, Any]]) -> Any:
    spec = EpisodeLedgerSpec(
        initial_balance=100.0,
        periods_per_year=252,
        n_sessions=1,
        n_breach_sessions=0,
        breach_count=0,
        completed_data_split=True,
        account_state_trace_complete=True,
    )
    write_episode_ledger(directory, spec, equity=equity, trades=trades, chunk_rows=3)
    return open_episode_ledger(directory)


LEDGER_EQUITY: list[float | None] = [100.0, 105.0, None, 98.0, 110.0, 104.0, 120.0]
LEDGER_TRADES: list[dict[str, Any]] = [
    {
        "position_id": "p1",
        "type": "exit",
        "pnl": 5.0,
        "net_pnl": 4.0,
        "position_complete": True,
        "position_net_pnl": 4.0,
    },
    {
        "position_id": "p1",
        "type": "entry",
        "pnl": None,
        "net_pnl": 0.0,
        "position_complete": None,
        "position_net_pnl": None,
    },
    {
        "position_id": "p2",
        "type": "exit",
        "pnl": -2.0,
        "net_pnl": -3.0,
        "position_complete": False,
        "position_net_pnl": None,
    },
]


def _chunk_refs(ledger: Any, table: str) -> list[tuple[str, str, int]]:
    return [(c.relative_path, c.sha256, c.rows) for c in ledger.table_chunks[table]]


def test_ledger_run_metrics_sql_matches_python_and_pandas(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path / "ledger", LEDGER_EQUITY, LEDGER_TRADES)
    equity_files = sql.verified_chunk_files(
        ledger.directory, _chunk_refs(ledger, "equity"), TABLE_SCHEMAS["equity"]
    )
    trade_files = sql.verified_chunk_files(
        ledger.directory, _chunk_refs(ledger, "trades"), TABLE_SCHEMAS["trades"]
    )
    con = sql.open_ephemeral_connection()
    try:
        equity_sql = sql.equity_run_metrics_sql(con, equity_files)
        trade_sql = sql.trade_run_metrics_sql(con, trade_files)
    finally:
        con.close()

    equity_table = pa.Table.from_pylist(
        [{"bar_index": i, "equity": v} for i, v in enumerate(LEDGER_EQUITY)],
        schema=TABLE_SCHEMAS["equity"],
    )
    trade_table = pa.Table.from_pylist(LEDGER_TRADES, schema=TABLE_SCHEMAS["trades"])
    assert dv.equity_run_metrics(equity_table) == equity_sql

    series = pd.Series(LEDGER_EQUITY, dtype=float)
    expected_dd = float((series.cummax() - series).max())
    assert equity_sql.rows == len(LEDGER_EQUITY)
    assert equity_sql.valued_rows == int(series.notna().sum())
    assert equity_sql.first_equity == 100.0
    assert equity_sql.last_equity == 120.0
    assert equity_sql.min_equity == float(series.min())
    assert equity_sql.max_equity == float(series.max())
    assert equity_sql.max_drawdown == pytest.approx(expected_dd)
    assert expected_dd == pytest.approx(7.0)

    assert dv.trade_run_metrics(trade_table) == trade_sql
    assert trade_sql.trade_rows == 3
    assert trade_sql.positions == 2
    assert trade_sql.net_pnl_sum == pytest.approx(1.0)
    assert trade_sql.complete_rows == 1
    assert trade_sql.losing_rows == 1


def test_ledger_views_on_empty_chunk_list_are_zero_and_none(tmp_path: Path) -> None:
    con = sql.open_ephemeral_connection()
    try:
        assert sql.equity_run_metrics_sql(con, []) == dv.EquityRunMetrics(
            0, 0, None, None, None, None, None
        )
        assert sql.trade_run_metrics_sql(con, []) == dv.TradeRunMetrics(0, 0, None, 0, 0)
    finally:
        con.close()


def test_verified_chunk_files_refuses_altered_escaping_or_mismatched_chunks(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path / "ledger", LEDGER_EQUITY, LEDGER_TRADES)
    chunks = _chunk_refs(ledger, "equity")
    schema = TABLE_SCHEMAS["equity"]
    root = ledger.directory
    relative, digest, rows = chunks[0]

    assert len(sql.verified_chunk_files(root, chunks, schema)) == len(chunks)
    with pytest.raises(ValueError, match="escapes the ledger"):
        sql.verified_chunk_files(root, [("../escape.parquet", digest, rows)], schema)
    with pytest.raises(ValueError, match="escapes the ledger"):
        sql.verified_chunk_files(root, [("/etc/passwd", digest, rows)], schema)
    with pytest.raises(ValueError, match="is missing"):
        sql.verified_chunk_files(root, [("nope.parquet", digest, rows)], schema)
    with pytest.raises(ValueError, match="checksum mismatch"):
        sql.verified_chunk_files(root, [(relative, "0" * 64, rows)], schema)
    with pytest.raises(ValueError, match="row count mismatch"):
        sql.verified_chunk_files(root, [(relative, digest, rows + 1)], schema)
    with pytest.raises(ValueError, match="schema mismatch"):
        sql.verified_chunk_files(root, chunks, TABLE_SCHEMAS["trades"])

    target = root / relative
    target.write_bytes(target.read_bytes() + b"\0")
    altered = _chunk_refs(ledger, "equity")[0]
    with pytest.raises(ValueError, match="checksum mismatch"):
        sql.verified_chunk_files(root, [altered], schema)


def _holder_script() -> str:
    return (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from market_data.dataset_sql import writer_lock\n"
        "db, ready, release = (Path(a) for a in sys.argv[1:4])\n"
        "with writer_lock(db):\n"
        "    ready.write_text('held', encoding='utf-8')\n"
        "    deadline = time.time() + 60\n"
        "    while not release.exists() and time.time() < deadline:\n"
        "        time.sleep(0.05)\n"
    )


def _contender_script() -> str:
    return (
        "import sys\n"
        "from pathlib import Path\n"
        "from market_data.dataset_sql import ReadModelBusyError, writer_lock\n"
        "try:\n"
        "    with writer_lock(Path(sys.argv[1])):\n"
        "        print('acquired')\n"
        "except ReadModelBusyError:\n"
        "    print('busy')\n"
    )


def test_writer_lock_refuses_a_second_process_until_release(tmp_path: Path) -> None:
    """Two real processes contend for the read-model lock; the lock is released on exit."""
    db = tmp_path / "read_model.duckdb"
    ready = tmp_path / "ready.flag"
    release = tmp_path / "release.flag"
    holder = subprocess.Popen(
        [sys.executable, "-c", _holder_script(), str(db), str(ready), str(release)]
    )
    try:
        deadline = time.time() + 60
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "holder never acquired the lock"
        busy = subprocess.run(
            [sys.executable, "-c", _contender_script(), str(db)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert busy.stdout.strip() == "busy"
        release.write_text("go", encoding="utf-8")
        assert holder.wait(timeout=60) == 0
        free = subprocess.run(
            [sys.executable, "-c", _contender_script(), str(db)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert free.stdout.strip() == "acquired"
    finally:
        if holder.poll() is None:
            release.write_text("go", encoding="utf-8")
            holder.wait(timeout=60)


def test_ephemeral_read_model_matches_published_read_model_views(tmp_path: Path) -> None:
    dataset = _publish_quotes(tmp_path / "store", VALID_QUOTES)
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    published = sql.open_read_model(db)
    try:
        expected = sql.coverage_by_day_sql(published, dataset.identity)
    finally:
        published.close()
    ephemeral = sql.open_ephemeral_read_model([dataset])
    try:
        observed = sql.coverage_by_day_sql(ephemeral, dataset.identity)
    finally:
        ephemeral.close()
    assert observed.to_pylist() == expected.to_pylist()
    assert observed.num_rows == 2


def test_explain_scans_only_the_manifest_partition_for_one_quote_day(tmp_path: Path) -> None:
    """Pruning evidence for the quote view: EXPLAIN ANALYZE reports one scanned file per day."""
    dataset = _publish_quotes(tmp_path / "store", VALID_QUOTES)
    con = _con(dataset)
    try:
        one_day = sql.explain_date_range(
            con, dataset.identity, start_date="2024-12-31", end_date="2024-12-31"
        )
        whole = sql.explain_date_range(
            con, dataset.identity, start_date="2024-12-30", end_date="2024-12-31"
        )
    finally:
        con.close()
    assert len(one_day.selected_files) == 1
    assert one_day.scanned_files == one_day.selected_files
    assert len(whole.selected_files) == 2
    assert set(whole.scanned_files) == set(whole.selected_files)
