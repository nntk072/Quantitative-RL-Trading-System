"""Tick export scan, numeric parsing, oracle disagreement and reconciliation accounting guards."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from market_data import reconciliation as rec
from market_data import tick_reconciliation as tr

HEADER = "<DATE>\t<TIME>\t<BID>\t<ASK>\t<LAST>\t<VOLUME>\t<FLAGS>"
PLAIN_ROW = "2026.01.02\t10:00:00.000\t100.00\t100.20\t\t\t6"


def _write_export(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8", newline="")
    return path


def _frame(*rows: tuple[str, str, str, str]) -> pd.DataFrame:
    """Build a string frame with the columns convert_chunk reads: DATE, TIME, BID, ASK, FLAGS."""
    return pd.DataFrame(
        {
            "DATE": [row[0] for row in rows],
            "TIME": [row[1] for row in rows],
            "BID": [row[2] for row in rows],
            "ASK": [row[3] for row in rows],
            "FLAGS": ["6" for _ in rows],
        },
        dtype=str,
    )


def test_scan_skips_blank_lines_when_counting_body_rows(tmp_path: Path) -> None:
    path = _write_export(
        tmp_path / "ticks.csv",
        [
            "2025.01.02\t10:00:00.000\t100.00\t100.20\t\t\t6",
            "",
            "2025.01.03\t10:00:00.000\t100.00\t100.20\t\t\t6",
        ],
    )

    scan = tr.scan_tick_window(path, "2025.01.03")

    assert (scan.pre_lines, scan.post_lines, scan.body_lines) == (1, 1, 2)


def test_non_numeric_bid_is_excluded_with_its_reason() -> None:
    frame = _frame(("2026.01.02", "10:00:00.000", "NOT_A_NUMBER", "100.20"))

    result = tr.convert_chunk(frame, 0, None)

    assert result.kept == 0
    assert result.excluded_by_reason["bid is not a number"] == 1


def test_oracle_disagreeing_with_pandas_on_a_dst_label_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # pandas sees 2025.10.26 03:30 as ambiguous; the oracle stub claims an ordinary instant, so
    # the disagreement must be counted instead of silently accepted.
    monkeypatch.setattr(
        tr,
        "independent_utc_open",
        lambda date_label, time_label: rec.OracleInstant(
            datetime(2025, 10, 26, 1, 30, tzinfo=UTC), "ok"
        ),
    )
    frame = _frame(("2025.10.26", "03:30:00.000", "100.00", "100.20"))

    result = tr.convert_chunk(frame, 0, None)

    assert result.oracle_dst_mismatches == 1


def test_reconcile_refuses_when_converted_rows_disagree_with_the_window_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _write_export(
        tmp_path / "ticks.csv", [PLAIN_ROW, PLAIN_ROW.replace("10:00:00", "10:00:01")]
    )
    real_scan = tr.scan_tick_window(export, "2026.01.03")
    assert real_scan.pre_lines == 2
    # The scan claims one more window row than the file holds, so converted rows cannot match.
    monkeypatch.setattr(
        tr,
        "scan_tick_window",
        lambda path, window_before: dataclasses.replace(real_scan, pre_lines=3),
    )

    with pytest.raises(RuntimeError, match="row accounting failed: converted 2 of 3"):
        tr.reconcile_tick_export(export, "2026.01.03", tmp_path / "out")


def test_reconcile_with_no_window_rows_writes_a_ledger_without_a_first_event(
    tmp_path: Path,
) -> None:
    export = _write_export(
        tmp_path / "ticks.csv", ["2026.02.01\t10:00:00.000\t100.00\t100.20\t\t\t6"]
    )

    ledger = tr.reconcile_tick_export(export, "2026.01.01", tmp_path / "out")

    assert ledger["reconciliation"]["window_rows"] == 0
    assert ledger["reconciliation"]["converted_rows"] == 0
    assert ledger["chronology"]["first_event_time_utc"] is None
    assert ledger["reconciliation"]["reconciles"] is True
