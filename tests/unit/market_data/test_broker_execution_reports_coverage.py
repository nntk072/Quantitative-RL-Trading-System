"""Broker execution report parsing and publish-failure cleanup (error branches only)."""

from __future__ import annotations

from pathlib import Path

import pytest

from market_data import broker_execution_reports as broker
from market_data.broker_execution_reports import BrokerReportError, import_execution_report

HEADER = "execution_id,order_id,instrument_id,side,quantity,price,event_time,status"
GOOD_ROW = "E1,O1,US100.cash,BUY,1,100.0,2024-01-02T10:00:00+00:00,FILLED"


def _report(*rows: str) -> str:
    return "\n".join([HEADER, *rows]) + "\n"


def test_unparseable_csv_is_refused_as_a_report_error(tmp_path: Path) -> None:
    text = 'execution_id,order_id\n"E1,O1\n'

    with pytest.raises(BrokerReportError, match="not readable CSV"):
        import_execution_report(text, tmp_path / "store", source_id="unit")


def test_blank_order_id_is_refused_and_nothing_is_published(tmp_path: Path) -> None:
    store = tmp_path / "store"
    text = _report("E1,,US100.cash,BUY,1,100.0,2024-01-02T10:00:00+00:00,FILLED")

    with pytest.raises(BrokerReportError, match="must be non-empty"):
        import_execution_report(text, store, source_id="unit")

    assert not store.exists()


def test_blank_execution_id_is_refused(tmp_path: Path) -> None:
    text = _report(" ,O1,US100.cash,SELL,1,100.0,2024-01-02T10:00:00+00:00,FILLED")

    with pytest.raises(BrokerReportError, match="must be non-empty"):
        import_execution_report(text, tmp_path / "store", source_id="unit")


def test_failed_publish_rename_removes_staging_and_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"

    def refuse_rename(src: str, dst: str) -> None:
        raise OSError("rename refused by filesystem")

    monkeypatch.setattr(broker.os, "rename", refuse_rename)

    with pytest.raises(OSError, match="rename refused by filesystem"):
        import_execution_report(_report(GOOD_ROW), store, source_id="unit")

    assert list(store.iterdir()) == []
