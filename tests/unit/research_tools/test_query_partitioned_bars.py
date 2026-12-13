"""Command-line query of a published partitioned bar dataset (DATA-QUERY)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pytest
from research_tools.market_data.market_data import query_partitioned_bars as query

from market_data import partitioned_bars as pb
from market_data.arrow_schemas import QUOTE_SCHEMA

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"


def _publish(store: Path) -> pb.PublishedDataset:
    return pb.publish_bars_dataset(EXAMPLE, store, instrument_id="US100.cash", timeframe="M1")


def test_main_prints_verified_views_as_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = _publish(tmp_path)
    code = query.main([str(published.path), "--timeframe-minutes", "1", "--verify"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["identity"] == published.identity
    assert report["content_verified"] is True
    assert report["row_count"] == 2880
    assert sum(row["row_count"] for row in report["coverage"]) == 2880
    expected = query.build_report(published.path, timeframe_minutes=1)
    assert report["gaps"] == json.loads(json.dumps(expected["gaps"], default=str))
    assert report["gaps"], "the example export has intraday gaps"


def test_main_applies_coverage_date_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = _publish(tmp_path)
    code = query.main(
        [
            str(published.path),
            "--timeframe-minutes",
            "1",
            "--start-date",
            "2025-01-01",
            "--end-date",
            "2025-01-01",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert [row["date"] for row in report["coverage"]] == ["2025-01-01"]
    assert report["content_verified"] is False


def test_main_rejects_corrupted_dataset_with_exit_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = _publish(tmp_path)
    sorted(published.path.rglob("*.parquet"))[0].write_bytes(b"corrupted")
    code = query.main([str(published.path), "--timeframe-minutes", "1", "--verify"])
    assert code == 2
    assert "unreadable" in capsys.readouterr().err


def test_main_rejects_non_positive_timeframe(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        query.main([str(published.path), "--timeframe-minutes", "0"])
    assert excinfo.value.code == 2


def test_main_rejects_unresolvable_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_dataset = tmp_path / "missing"
    shutil.rmtree(not_a_dataset, ignore_errors=True)
    code = query.main([str(not_a_dataset), "--timeframe-minutes", "1"])
    assert code == 2
    assert "manifest unreadable" in capsys.readouterr().err


def test_duckdb_engine_prints_the_same_bar_views_as_arrow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = _publish(tmp_path)
    assert query.main([str(published.path), "--timeframe-minutes", "1"]) == 0
    arrow = json.loads(capsys.readouterr().out)
    assert query.main([str(published.path), "--timeframe-minutes", "1", "--engine", "duckdb"]) == 0
    duck = json.loads(capsys.readouterr().out)
    assert duck["engine"] == "duckdb"
    assert arrow["engine"] == "arrow"
    for key in ("identity", "row_count", "coverage", "gaps", "timeframe_minutes"):
        assert duck[key] == arrow[key]
    assert duck["gaps"], "the example export has intraday gaps"


def _quote_fixture(store: Path) -> Path:
    stamps = ["2024-12-30T10:00:00Z", "2024-12-30T10:00:01Z", "2024-12-31T00:00:00Z"]
    times = pa.array([pd.Timestamp(s).value for s in stamps], type=pa.int64()).cast(
        pa.timestamp("ns", tz="UTC")
    )
    count = len(stamps)
    table = pa.table(
        {
            "event_time": times,
            "available_at": times,
            "source_sequence": pa.array(range(count), type=pa.int64()),
            "instrument_id": pa.array(["US100.cash"] * count, type=pa.string()),
            "source_id": pa.array(["fixture-quotes"] * count, type=pa.string()),
            "schema_id": pa.array(["market-event.v1"] * count, type=pa.string()),
            "bid": pa.array([100.0, 100.1, None], type=pa.float64()),
            "ask": pa.array([100.5, None, 99.75], type=pa.float64()),
            "bid_size": pa.array([None] * count, type=pa.float64()),
            "ask_size": pa.array([None] * count, type=pa.float64()),
            "source_flags": pa.array([0] * count, type=pa.int32()),
        },
        schema=QUOTE_SCHEMA,
    )
    published = pb.publish_quote_dataset(
        table, store, instrument_id="US100.cash", source_id="fixture-quotes"
    )
    return published.path


def test_quote_dataset_views_agree_between_engines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _quote_fixture(tmp_path / "quotes")
    arrow = query.build_report(root, verify=True)
    duck = query.build_report(root, verify=True, engine="duckdb")
    assert arrow["event_kind"] == duck["event_kind"] == "quote"
    assert arrow["quote_quality"] == duck["quote_quality"]
    assert arrow["coverage"] == duck["coverage"]
    assert "gaps" not in arrow
    assert [row["date"] for row in arrow["quote_quality"]] == ["2024-12-30", "2024-12-31"]
    assert arrow["quote_quality"][0]["one_sided_count"] == 1
    assert arrow["quote_quality"][1]["one_sided_count"] == 1


def test_main_requires_timeframe_for_bar_datasets_and_rejects_unknown_engine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = _publish(tmp_path)
    assert query.main([str(published.path)]) == 2
    assert "--timeframe-minutes is required" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        query.main([str(published.path), "--timeframe-minutes", "1", "--engine", "polars"])
    assert excinfo.value.code == 2
    with pytest.raises(ValueError, match="unknown engine"):
        query.build_report(published.path, timeframe_minutes=1, engine="polars")
