"""DST and quarantine mismatch accounting in market_data.reconciliation, and the Parquet round trip."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data import reconciliation as rec
from market_data.arrow_schemas import RowProblem

# 2025.10.26 03:30 Helsinki repeats at the autumn fall-back, so the label is ambiguous.
AMBIGUOUS_DATE = "2025.10.26"
AMBIGUOUS_TIME = "03:30:00"
PLAIN_DATE = "2025.01.06"
PLAIN_TIME = "10:00:00"


def _frame(*rows: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "DATE": [date for date, _ in rows],
            "TIME": [time for _, time in rows],
            "OPEN": ["1.0"] * len(rows),
            "HIGH": ["2.0"] * len(rows),
            "LOW": ["0.5"] * len(rows),
            "CLOSE": ["1.5"] * len(rows),
            "TICKVOL": ["10"] * len(rows),
        }
    )


def _bars(sequences: list[int]) -> pa.Table:
    count = len(sequences)
    return pa.table(
        {
            "source_sequence": pa.array(sequences, type=pa.int64()),
            "event_time": pa.array([0] * count, type=pa.int64()).cast(pa.timestamp("ns", tz="UTC")),
            "open": pa.array([1.0] * count, type=pa.float64()),
            "high": pa.array([2.0] * count, type=pa.float64()),
            "low": pa.array([0.5] * count, type=pa.float64()),
            "close": pa.array([1.5] * count, type=pa.float64()),
            "volume": pa.array([10.0] * count, type=pa.float64()),
        }
    )


def test_converted_row_with_an_ambiguous_label_counts_as_a_dst_class_mismatch() -> None:
    frame = _frame((AMBIGUOUS_DATE, AMBIGUOUS_TIME))

    result = rec.reconcile_export_to_bars(frame, _bars([0]), [])

    assert result.converted_rows == 1
    assert result.dst_class_mismatches == 1


def test_quarantined_ambiguous_row_with_a_different_reason_counts_as_a_mismatch() -> None:
    frame = _frame((AMBIGUOUS_DATE, AMBIGUOUS_TIME))
    problems = [RowProblem(0, "OHLC bounds violated")]

    result = rec.reconcile_export_to_bars(frame, _bars([]), problems)

    assert result.quarantined_rows == 1
    assert result.dst_class_mismatches == 1


def test_quarantined_row_whose_oracle_has_no_instant_counts_as_a_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real classifications pair a missing instant with a DST class, so the oracle is stubbed to
    # return the inconsistent combination (no instant, class "ok") that this guard defends against.
    monkeypatch.setattr(
        rec,
        "independent_utc_open",
        lambda date_label, time_label: rec.OracleInstant(None, "ok"),
    )
    frame = _frame((PLAIN_DATE, PLAIN_TIME))
    problems = [RowProblem(0, "bid exceeds ask")]

    result = rec.reconcile_export_to_bars(frame, _bars([]), problems)

    assert result.quarantined_rows == 1
    assert result.dst_class_mismatches == 1


def test_parquet_round_trip_reports_identical_rows_and_values(tmp_path: Path) -> None:
    table = pa.table({"value": pa.array([1, 2], type=pa.int64())})

    result = rec.parquet_round_trip(table, tmp_path / "round_trip.parquet")

    assert result.rows == 2
    assert result.schema_equal is True
    assert result.values_equal is True
    assert result.polars_values_equal is True
