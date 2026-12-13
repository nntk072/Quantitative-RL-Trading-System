"""DuckDB views, SQL-vs-Python parity, EXPLAIN pruning evidence and the rebuildable read model."""

from __future__ import annotations

import ast
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from market_data import dataset_sql as sql
from market_data import dataset_views as dv
from market_data import partitioned_bars as pb

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
INSTRUMENT = "US100.cash"
M1_NS = 60 * 1_000_000_000
HEADER = "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>"


def _resolved(store: Path) -> pb.ResolvedDataset:
    published = pb.publish_bars_dataset(EXAMPLE, store, instrument_id=INSTRUMENT, timeframe="M1")
    return pb.resolve_dataset(published.path)


def _write_export(path: Path, rows: list[tuple[str, str]]) -> Path:
    lines = [HEADER]
    for date_text, time_text in rows:
        lines.append(f"{date_text}\t{time_text}\t1\t2\t0.5\t1.5\t10\t0\t20")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _source_gap_intervals() -> list[int]:
    """Independent source-side values: off-grid consecutive deltas in nanoseconds, via pandas."""
    frame = pb.read_mt5_export(EXAMPLE)
    local = pd.to_datetime(frame["DATE"] + " " + frame["TIME"], format="%Y.%m.%d %H:%M:%S")
    utc = local.dt.tz_localize("Europe/Helsinki").dt.tz_convert("UTC")
    ordered = pd.Series(utc.to_numpy()).sort_values(kind="stable")
    deltas = ordered.diff().dropna()
    return [int(value.value) for value in deltas if value != pd.Timedelta(minutes=1)]


def test_sql_coverage_matches_arrow_view_and_date_range(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        assert (
            sql.coverage_by_day_sql(con, dataset.identity).to_pylist()
            == dv.coverage_by_day(dataset).to_pylist()
        )
        ranged = sql.coverage_by_day_sql(
            con, dataset.identity, start_date="2024-12-31", end_date="2025-01-01"
        )
        assert (
            ranged.to_pylist()
            == dv.coverage_by_day(
                dataset, start_date="2024-12-31", end_date="2025-01-01"
            ).to_pylist()
        )
        assert ranged.num_rows == 2
    finally:
        con.close()


def test_sql_coverage_totals_match_source_rows(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        total = sum(sql.coverage_by_day_sql(con, dataset.identity).column("row_count").to_pylist())
    finally:
        con.close()
    assert total == len(pb.read_mt5_export(EXAMPLE)) == 2880


def test_sql_bar_gaps_match_arrow_view_and_pandas_deltas(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    con = duckdb.connect()
    try:
        via_sql = sql.bar_gaps_sql(con, dataset, timeframe_ns=M1_NS).to_pylist()
    finally:
        con.close()
    assert via_sql == dv.bar_gaps(dataset, timeframe_ns=M1_NS).to_pylist()
    assert [row["delta_ns"] for row in via_sql] == _source_gap_intervals()
    assert all(row["aligned"] for row in via_sql)


def test_sql_bar_gaps_report_gap_and_unaligned_interval(tmp_path: Path) -> None:
    export = _write_export(
        tmp_path / "export.tsv",
        [
            ("2025.01.06", "10:00:00"),
            ("2025.01.06", "10:01:00"),
            ("2025.01.06", "10:03:00"),
            ("2025.01.06", "10:04:30"),
        ],
    )
    published = pb.publish_bars_dataset(
        export, tmp_path / "store", instrument_id="X", timeframe="M1"
    )
    dataset = pb.resolve_dataset(published.path)
    con = duckdb.connect()
    try:
        rows = sql.bar_gaps_sql(con, dataset, timeframe_ns=M1_NS).to_pylist()
    finally:
        con.close()
    assert [(r["delta_ns"], r["aligned"], r["missing_bars"]) for r in rows] == [
        (2 * M1_NS, True, 1),
        (90 * 1_000_000_000, False, None),
    ]


def test_sql_bar_gaps_reject_non_positive_timeframe(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    con = duckdb.connect()
    try:
        with pytest.raises(ValueError, match="positive"):
            sql.bar_gaps_sql(con, dataset, timeframe_ns=0)
    finally:
        con.close()


def test_explain_reports_only_manifest_selected_files_for_one_day(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        plan = sql.explain_date_range(
            con, dataset.identity, start_date="2024-12-31", end_date="2024-12-31"
        )
    finally:
        con.close()
    expected = tuple(
        str(dataset.root.resolve() / part.path)
        for part in dataset.partitions
        if part.date == "2024-12-31"
    )
    assert plan.selected_files == expected
    assert plan.scanned_files == expected
    assert len(plan.scanned_files) == 1
    assert plan.bytes_read > 0


def test_explain_intraday_window_pushes_the_timestamp_predicate_into_the_scan(
    tmp_path: Path,
) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        whole_day = sql.explain_date_range(
            con, dataset.identity, start_date="2024-12-31", end_date="2024-12-31"
        )
        window = sql.explain_date_range(
            con,
            dataset.identity,
            start_date="2024-12-31",
            end_date="2024-12-31",
            time_window=("2024-12-31 12:00:00+00", "2024-12-31 13:00:00+00"),
        )
    finally:
        con.close()
    assert window.scanned_files == window.selected_files == whole_day.selected_files
    assert "event_time" in window.pushed_filters
    assert "TIMESTAMPTZ" in window.pushed_filters


def test_explain_full_range_scans_every_manifest_partition_and_empty_range_scans_none(
    tmp_path: Path,
) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        full = sql.explain_date_range(
            con, dataset.identity, start_date="2024-12-29", end_date="2025-01-02"
        )
        empty = sql.explain_date_range(
            con, dataset.identity, start_date="2025-02-01", end_date="2025-02-02"
        )
    finally:
        con.close()
    assert len(full.scanned_files) == len(dataset.partitions) == 5
    assert set(full.scanned_files) == set(full.selected_files)
    assert empty.selected_files == () and empty.scanned_files == ()


def test_explain_rejects_inverted_range(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        with pytest.raises(ValueError, match="after"):
            sql.explain_date_range(
                con, dataset.identity, start_date="2025-01-02", end_date="2024-12-30"
            )
    finally:
        con.close()


def test_empty_dataset_gives_empty_sql_views(tmp_path: Path) -> None:
    export = _write_export(tmp_path / "export.tsv", [])
    published = pb.publish_bars_dataset(
        export, tmp_path / "store", instrument_id="X", timeframe="M1"
    )
    dataset = pb.resolve_dataset(published.path)
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        assert sql.coverage_by_day_sql(con, dataset.identity).num_rows == 0
        assert sql.explain_date_range(
            con, dataset.identity, start_date="2025-01-01", end_date="2025-01-01"
        ) == sql.DateRangePlan((), (), "", 0)
    finally:
        con.close()
    empty_con = duckdb.connect()
    try:
        assert sql.bar_gaps_sql(empty_con, dataset, timeframe_ns=M1_NS).num_rows == 0
    finally:
        empty_con.close()


def test_read_model_matches_after_rebuild_and_ensure_is_idempotent(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    assert sql.read_model_matches(db, [dataset]) is False
    assert sql.ensure_read_model(db, [dataset]) is True
    assert sql.read_model_matches(db, [dataset]) is True
    assert sql.ensure_read_model(db, [dataset]) is False


def test_changed_dataset_set_makes_read_model_stale_and_it_is_rebuilt(tmp_path: Path) -> None:
    first = _resolved(tmp_path / "store")
    export = _write_export(
        tmp_path / "small.tsv", [("2025.01.06", "10:00:00"), ("2025.01.06", "10:01:00")]
    )
    second = pb.resolve_dataset(
        pb.publish_bars_dataset(export, tmp_path / "store", instrument_id="X", timeframe="M1").path
    )
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [first])
    assert sql.read_model_matches(db, [first, second]) is False
    assert sql.ensure_read_model(db, [first, second]) is True
    con = sql.open_read_model(db)
    try:
        assert sql.coverage_by_day_sql(con, second.identity).num_rows == 1
    finally:
        con.close()


def test_corrupt_read_model_is_detected_and_rebuilt_from_manifests(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    reference = dv.coverage_by_day(dataset).to_pylist()

    db.write_bytes(b"this is not a duckdb file" * 100)
    assert sql.read_model_matches(db, [dataset]) is False
    assert sql.ensure_read_model(db, [dataset]) is True

    con = sql.open_read_model(db)
    try:
        assert sql.coverage_by_day_sql(con, dataset.identity).to_pylist() == reference
    finally:
        con.close()


def test_missing_read_model_directory_is_created_on_rebuild(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "nested" / "dir" / "read_model.duckdb"
    assert sql.ensure_read_model(db, [dataset]) is True
    assert db.is_file()
    assert sorted(p.name for p in db.parent.iterdir()) == [
        "read_model.duckdb",
        "read_model.duckdb.lock",
    ]


def test_second_writer_is_refused_while_the_lock_is_held(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    with sql.writer_lock(db):
        with pytest.raises(sql.ReadModelBusyError):
            sql.rebuild_read_model(db, [dataset])
        assert not db.exists()
    sql.rebuild_read_model(db, [dataset])
    assert db.is_file()


def test_readers_cannot_write_to_the_read_model(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    con = sql.open_read_model(db)
    try:
        with pytest.raises(duckdb.Error):
            con.execute("DELETE FROM datasets")
    finally:
        con.close()


def test_failed_rebuild_leaves_the_previous_read_model_in_place(tmp_path: Path) -> None:
    dataset = _resolved(tmp_path / "store")
    db = tmp_path / "read_model.duckdb"
    sql.rebuild_read_model(db, [dataset])
    before = db.read_bytes()

    broken = pb.ResolvedDataset(
        root=tmp_path / "missing_root",
        identity="0" * 64,
        source_id="mt5-export",
        instrument_id=INSTRUMENT,
        event_kind="bar",
        row_count=1,
        partitions=(
            pb.PartitionEntry(
                "source=x/instrument=y/event_kind=bar/date=2024-12-30/part-0000.parquet",
                "2024-12-30",
                1,
                "x",
            ),
        ),
    )
    with pytest.raises(duckdb.Error):
        sql.rebuild_read_model(db, [dataset, broken])
    assert db.read_bytes() == before
    assert sql.read_model_matches(db, [dataset]) is True


def test_sql_text_is_parameterized_and_never_formatted() -> None:
    """SQL constants are literal text; execute calls take a constant or a constant name only."""
    tree = ast.parse(Path(sql.__file__).read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name.endswith(("_SQL", "_STATEMENTS")) for name in names):
                for inner in ast.walk(node.value):
                    if not isinstance(inner, (ast.Constant, ast.Tuple, ast.Load)):
                        offenders.append(f"{names[0]} is not literal text at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            offenders.append(f"%-format at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "format":
                offenders.append(f".format at line {node.lineno}")
            is_execute = node.func.attr in {"execute", "executemany"}
            if is_execute and node.args and not isinstance(node.args[0], (ast.Name, ast.Constant)):
                offenders.append(f"non-constant SQL at line {node.lineno}")
    assert offenders == []


def test_views_do_not_enter_environment_step_code() -> None:
    forbidden = {"market_data.dataset_sql", "duckdb"}
    offenders: list[str] = []
    for source in sorted((REPO / "simulation" / "environment").rglob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            if any(name in forbidden or name.startswith("duckdb.") for name in names):
                offenders.append(f"{source.relative_to(REPO)}: {names}")
    assert offenders == []
