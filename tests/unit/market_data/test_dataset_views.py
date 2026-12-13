"""Analytical views over published partitioned bars match independent Python values (DATA-QUERY)."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from market_data import dataset_views as dv
from market_data import partitioned_bars as pb

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
INSTRUMENT = "US100.cash"
M1_NS = 60 * 1_000_000_000
HEADER = "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>"


def _utc_frame() -> pd.DataFrame:
    """Independent source-side view: UTC event times in file order, computed with pandas only."""
    frame = pb.read_mt5_export(EXAMPLE)
    local = pd.to_datetime(frame["DATE"] + " " + frame["TIME"], format="%Y.%m.%d %H:%M:%S")
    utc = local.dt.tz_localize("Europe/Helsinki").dt.tz_convert("UTC")
    out = pd.DataFrame({"event_time": utc.dt.tz_localize(None), "seq": range(len(frame))})
    return out.sort_values(["event_time", "seq"], kind="stable").reset_index(drop=True)


def _write_export(path: Path, rows: list[tuple[str, str]]) -> Path:
    lines = [HEADER]
    for date_text, time_text in rows:
        lines.append(f"{date_text}\t{time_text}\t1\t2\t0.5\t1.5\t10\t0\t20")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _publish_example(store: Path) -> pb.ResolvedDataset:
    published = pb.publish_bars_dataset(EXAMPLE, store, instrument_id=INSTRUMENT, timeframe="M1")
    return pb.resolve_dataset(published.path)


def test_coverage_matches_source_counts_and_pandas_per_day(tmp_path: Path) -> None:
    dataset = _publish_example(tmp_path)
    coverage = dv.coverage_by_day(dataset)
    source = _utc_frame()
    assert coverage.schema.equals(dv.COVERAGE_SCHEMA)
    assert sum(coverage.column("row_count").to_pylist()) == len(source) == 2880

    expected = source.assign(day=source["event_time"].dt.strftime("%Y-%m-%d")).groupby("day")
    rows = coverage.to_pylist()
    assert [row["date"] for row in rows] == list(expected.size().index)
    assert [row["row_count"] for row in rows] == expected.size().tolist()
    first = [ts.tz_localize("UTC").to_pydatetime() for ts in expected["event_time"].min()]
    last = [ts.tz_localize("UTC").to_pydatetime() for ts in expected["event_time"].max()]
    assert [row["first_event_time"] for row in rows] == first
    assert [row["last_event_time"] for row in rows] == last


def test_bar_gaps_match_pandas_consecutive_differences(tmp_path: Path) -> None:
    dataset = _publish_example(tmp_path)
    gaps = dv.bar_gaps(dataset, timeframe_ns=M1_NS)
    source = _utc_frame()
    deltas = source["event_time"].diff().dropna()
    off_grid = deltas[deltas != pd.Timedelta(minutes=1)]
    assert gaps.num_rows == len(off_grid)
    assert [row["delta_ns"] for row in gaps.to_pylist()] == [int(value.value) for value in off_grid]
    assert all(row["aligned"] for row in gaps.to_pylist())
    assert [row["missing_bars"] for row in gaps.to_pylist()] == [
        int(value.value) // M1_NS - 1 for value in off_grid
    ]


def test_synthetic_gap_and_unaligned_interval_are_reported(tmp_path: Path) -> None:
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
    gaps = dv.bar_gaps(dataset, timeframe_ns=M1_NS).to_pylist()
    assert [(row["delta_ns"], row["aligned"], row["missing_bars"]) for row in gaps] == [
        (2 * M1_NS, True, 1),
        (90 * 1_000_000_000, False, None),
    ]
    coverage = dv.coverage_by_day(dataset).to_pylist()
    assert [row["row_count"] for row in coverage] == [4]


def test_duplicate_timestamps_are_rejected_before_publish(tmp_path: Path) -> None:
    export = _write_export(
        tmp_path / "export.tsv",
        [("2025.01.06", "10:00:00"), ("2025.01.06", "10:01:00"), ("2025.01.06", "10:01:00")],
    )
    with pytest.raises(ValueError, match="duplicate bar open time"):
        pb.publish_bars_dataset(export, tmp_path / "store", instrument_id="X", timeframe="M1")


def test_empty_dataset_yields_empty_views(tmp_path: Path) -> None:
    export = _write_export(tmp_path / "export.tsv", [])
    published = pb.publish_bars_dataset(
        export, tmp_path / "store", instrument_id="X", timeframe="M1"
    )
    dataset = pb.resolve_dataset(published.path)
    assert dataset.partitions == ()
    assert dv.coverage_by_day(dataset).num_rows == 0
    assert dv.bar_gaps(dataset, timeframe_ns=M1_NS).schema.equals(dv.GAP_SCHEMA)


def test_date_range_prunes_partitions_without_opening_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _publish_example(tmp_path)
    opened: list[str] = []
    real = pq.read_table

    def spy(path: object, *args: object, **kwargs: object) -> pa.Table:
        opened.append(Path(str(path)).parent.name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", spy)
    rows = dv.coverage_by_day(dataset, start_date="2024-12-31", end_date="2024-12-31").to_pylist()
    assert [row["date"] for row in rows] == ["2024-12-31"]
    assert opened == ["date=2024-12-31"]


def test_select_partitions_validates_dates(tmp_path: Path) -> None:
    dataset = _publish_example(tmp_path)
    assert len(dv.select_partitions(dataset)) == len(dataset.partitions) == 5
    with pytest.raises(ValueError):
        dv.select_partitions(dataset, start_date="2025-01-02", end_date="2024-12-30")
    with pytest.raises(ValueError):
        dv.select_partitions(dataset, start_date="30.12.2024")


def test_bar_gaps_rejects_non_positive_timeframe(tmp_path: Path) -> None:
    dataset = _publish_example(tmp_path)
    with pytest.raises(ValueError, match="positive"):
        dv.bar_gaps(dataset, timeframe_ns=0)


def test_views_do_not_enter_environment_step_code() -> None:
    forbidden = {"market_data.dataset_views", "duckdb", "sqlite3"}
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


def test_unlisted_files_in_a_published_directory_are_never_read(tmp_path: Path) -> None:
    dataset = _publish_example(tmp_path)
    before = dv.coverage_by_day(dataset).to_pylist()
    listed = dataset.partitions[0].path
    stray = dataset.root / listed.replace("part-0000.parquet", "part-0001.parquet")
    pq.write_table(pq.read_table(dataset.root / listed).slice(0, 1), stray)
    assert dv.coverage_by_day(dataset).to_pylist() == before
    pb.verify_dataset(dataset)
    assert len(dataset.partitions) == 5
