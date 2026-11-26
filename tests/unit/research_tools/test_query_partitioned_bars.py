"""Command-line query of a published partitioned bar dataset (DATA-QUERY)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from research_tools.market_data.market_data import query_partitioned_bars as query

from market_data import partitioned_bars as pb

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
