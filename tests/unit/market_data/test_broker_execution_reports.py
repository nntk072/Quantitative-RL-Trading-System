"""Broker execution report import: strict validation, idempotent publish and refusal without writes."""

from __future__ import annotations

from pathlib import Path

import pytest

from market_data.broker_execution_reports import (
    BrokerReportError,
    import_execution_report,
    import_execution_report_file,
)

HEADER = "execution_id,order_id,instrument_id,side,quantity,price,event_time,status\n"
GOOD_ROWS = (
    "E2,O2,US100.cash,SELL,1,19000.5,2024-12-30T10:05:00+00:00,FILLED\n"
    "E1,O1,US100.cash,buy,2,18999.0,2024-12-30T10:00:00Z,FILLED\n"
)


def _store(tmp_path: Path) -> Path:
    return tmp_path / "reports"


def test_valid_report_publishes_sorted_canonical_table_and_manifest(tmp_path: Path) -> None:
    result = import_execution_report(HEADER + GOOD_ROWS, _store(tmp_path), source_id="paste")
    assert result.row_count == 2
    lines = result.canonical_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "execution_id,order_id,instrument_id,side,quantity,price,event_time,status"
    assert lines[1].startswith("E1,O1,US100.cash,BUY,2.0,18999.0,2024-12-30T10:00:00+00:00")
    assert result.manifest_path.is_file()
    assert result.identity in str(result.canonical_path)


def test_repeated_identical_import_is_a_no_op_with_the_same_identity(tmp_path: Path) -> None:
    first = import_execution_report(HEADER + GOOD_ROWS, _store(tmp_path), source_id="paste")
    second = import_execution_report(HEADER + GOOD_ROWS, _store(tmp_path), source_id="paste")
    assert first.identity == second.identity
    assert sorted(p.name for p in _store(tmp_path).iterdir()) == [first.identity]


def test_file_and_pasted_text_publish_the_same_identity(tmp_path: Path) -> None:
    report = tmp_path / "exports.csv"
    report.write_text(HEADER + GOOD_ROWS, encoding="utf-8")
    from_file = import_execution_report_file(report, _store(tmp_path))
    from_text = import_execution_report(HEADER + GOOD_ROWS, _store(tmp_path), source_id="paste")
    assert from_file.identity == from_text.identity


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("execution_id,order_id,side\nE1,O1,BUY\n", "missing required columns"),
        (HEADER, "no execution rows"),
        (HEADER + "E1,O1,US100.cash,BUY,1,100,2024-12-30T10:00:00,FILLED\n", "timezone"),
        (HEADER + "E1,O1,US100.cash,BUY,1,100,not-a-time,FILLED\n", "ISO 8601"),
        (HEADER + "E1,O1,US100.cash,HOLD,1,100,2024-12-30T10:00:00+00:00,FILLED\n", "BUY or SELL"),
        (HEADER + "E1,O1,US100.cash,BUY,0,100,2024-12-30T10:00:00+00:00,FILLED\n", "positive"),
        (HEADER + "E1,O1,US100.cash,BUY,1,nan,2024-12-30T10:00:00+00:00,FILLED\n", "positive"),
        (HEADER + "E1,O1,US100.cash,BUY,1,abc,2024-12-30T10:00:00+00:00,FILLED\n", "not numeric"),
        (HEADER + GOOD_ROWS.splitlines()[0] + "\n" + GOOD_ROWS.splitlines()[0] + "\n", "duplicate"),
    ],
)
def test_bad_reports_are_refused_and_nothing_is_written(
    tmp_path: Path, text: str, message: str
) -> None:
    with pytest.raises(BrokerReportError, match=message):
        import_execution_report(text, _store(tmp_path), source_id="paste")
    assert not _store(tmp_path).exists() or not any(_store(tmp_path).iterdir())


def test_empty_source_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BrokerReportError, match="source_id"):
        import_execution_report(HEADER + GOOD_ROWS, _store(tmp_path), source_id="  ")
