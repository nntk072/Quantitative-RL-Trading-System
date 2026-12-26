from __future__ import annotations

import csv
import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from integrations.rithmic.historical import RithmicM1ArchiveReceipt, RithmicM1HistorySource
from market_data.arrow_schemas import FUTURES_BAR_SCHEMA_ID
from market_data.contracts import DatasetRef, MarketEventSchema
from market_data.event_schemas import FUTURES_BAR_SCHEMA
from market_data.futures.specs import InstrumentMaster, InstrumentSpec

_START = datetime(2026, 12, 17, 23, 0, tzinfo=UTC)
_END = datetime(2026, 12, 17, 23, 2, tzinfo=UTC)
_INSTRUMENT = "CME.NQH27"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _ns(value: datetime) -> int:
    delta = value - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _write_archive(root: Path) -> RithmicM1ArchiveReceipt:
    raw_path = root / "NQH7" / "LastM1" / "2026" / "12" / "NQH7_minutes_sample.csv"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text(
        "contract,exchange,timestamp_utc,open_price,high_price,low_price,close_price,volume\n"
        "NQH7,CME,2026-12-17T23:01:00Z,100.00,100.25,99.75,100.25,7\n"
        "NQH7,CME,2026-12-17T23:02:00Z,100.25,100.50,100.00,100.50,5\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    relative = raw_path.relative_to(root).as_posix()
    (root / "raw-data-sha256.txt").write_text(f"{digest}  {relative}\n", encoding="utf-8")
    (root / "_audit_latest_run.csv").write_text(
        "contract,kind,start_utc,end_utc_exclusive,status,duplicate_rows,warnings\n"
        "NQH7,minutes,2026-12-17T23:00:00.000000Z,2026-12-17T23:02:00.000000Z,verified,0,[]\n",
        encoding="utf-8",
    )
    return RithmicM1ArchiveReceipt(
        root=root,
        provider_contract="NQH7",
        instrument_id=_INSTRUMENT,
        cme_contract_code="NQH27",
        start=_START,
        end=_END,
        source_version="async-rithmic==1.6.6",
    )


def _replace_m1_csv(root: Path, text: str) -> None:
    raw_path = root / "NQH7" / "LastM1" / "2026" / "12" / "NQH7_minutes_sample.csv"
    raw_path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    relative = raw_path.relative_to(root).as_posix()
    (root / "raw-data-sha256.txt").write_text(f"{digest}  {relative}\n", encoding="utf-8")


def _source(root: Path) -> tuple[RithmicM1HistorySource, RithmicM1ArchiveReceipt]:
    receipt = _write_archive(root)
    master = InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id=_INSTRUMENT,
                venue="CME",
                root="NQ",
                contract_code="NQH27",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=20,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="CME.US_INDEX.v1",
                effective_from_ns=_ns(_START),
                effective_to_ns=_ns(_END),
                source_ref="test-fixture",
            ),
        )
    )
    return RithmicM1HistorySource(archives={"nq-smoke": receipt}, instrument_master=master), receipt


def _reference(source: RithmicM1HistorySource, receipt: RithmicM1ArchiveReceipt) -> DatasetRef:
    return DatasetRef(
        dataset_id="nq-smoke",
        instrument_id=_INSTRUMENT,
        start=_START,
        end=_END,
        timezone="UTC",
        schema=MarketEventSchema(
            event_type="futures_bar",
            version=FUTURES_BAR_SCHEMA_ID,
            fields=tuple(FUTURES_BAR_SCHEMA.names),
            time_field="event_time",
        ),
        provenance_id=source.provenance_id(receipt),
    )


def test_rithmic_m1_source_verifies_archive_and_maps_bar_end_to_availability(
    tmp_path: Path,
) -> None:
    source, receipt = _source(tmp_path)

    dataset = source.load(_reference(source, receipt))

    assert len(dataset.events) == 2
    first, second = dataset.events
    assert first["event_time"] == _ns(_START)
    assert first["available_at"] == _ns(_START + timedelta(minutes=1))
    assert first["source_sequence"] is None
    assert first["received_at"] is None
    assert first["open_ticks"] == 400
    assert first["high_ticks"] == 401
    assert first["low_ticks"] == 399
    assert first["close_ticks"] == 401
    assert first["volume"] == 7
    assert second["event_index"] == 1


def test_rithmic_m1_source_rejects_raw_file_changed_after_manifest(tmp_path: Path) -> None:
    source, receipt = _source(tmp_path)
    raw_path = tmp_path / "NQH7" / "LastM1" / "2026" / "12" / "NQH7_minutes_sample.csv"
    raw_path.write_text(raw_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checksum"):
        source.load(_reference(source, receipt))


def test_rithmic_m1_source_rejects_unverified_or_gapped_hour_audit(tmp_path: Path) -> None:
    source, receipt = _source(tmp_path)
    with (tmp_path / "_audit_latest_run.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["status"] = "needs_review"
    with (tmp_path / "_audit_latest_run.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="audit"):
        source.load(_reference(source, receipt))


def test_rithmic_m1_source_rejects_bar_end_off_minute_grid(tmp_path: Path) -> None:
    source, receipt = _source(tmp_path)
    raw_path = tmp_path / "NQH7" / "LastM1" / "2026" / "12" / "NQH7_minutes_sample.csv"
    _replace_m1_csv(
        tmp_path,
        raw_path.read_text(encoding="utf-8").replace(
            "2026-12-17T23:02:00Z", "2026-12-17T23:02:30Z"
        ),
    )

    with pytest.raises(ValueError, match="minute-aligned"):
        source.load(_reference(source, receipt))


def test_rithmic_m1_source_rejects_off_tick_prices(tmp_path: Path) -> None:
    source, receipt = _source(tmp_path)
    raw_path = tmp_path / "NQH7" / "LastM1" / "2026" / "12" / "NQH7_minutes_sample.csv"
    _replace_m1_csv(
        tmp_path,
        raw_path.read_text(encoding="utf-8").replace(
            "100.25,100.50,100.00,100.50,5", "100.10,100.50,100.00,100.50,5"
        ),
    )

    with pytest.raises(ValueError):
        source.load(_reference(source, receipt))


def test_rithmic_m1_source_accepts_audited_empty_windows_without_inventing_bars(
    tmp_path: Path,
) -> None:
    source, receipt = _source(tmp_path)
    raw_path = tmp_path / "NQH7" / "LastM1" / "2026" / "12" / "NQH7_minutes_sample.csv"
    lines = raw_path.read_text(encoding="utf-8").splitlines()
    _replace_m1_csv(tmp_path, f"{lines[0]}\n{lines[2]}\n")
    audit_path = tmp_path / "_audit_latest_run.csv"
    fieldnames = (
        "contract",
        "kind",
        "start_utc",
        "end_utc_exclusive",
        "status",
        "duplicate_rows",
        "warnings",
        "fetched_rows",
        "saved_rows",
    )
    rows = (
        {
            "contract": "NQH7",
            "kind": "minutes",
            "start_utc": "2026-12-17T23:00:00.000000Z",
            "end_utc_exclusive": "2026-12-17T23:01:00.000000Z",
            "status": "expected_empty",
            "duplicate_rows": 0,
            "warnings": "[]",
            "fetched_rows": 0,
            "saved_rows": 0,
        },
        {
            "contract": "NQH7",
            "kind": "minutes",
            "start_utc": "2026-12-17T23:01:00.000000Z",
            "end_utc_exclusive": "2026-12-17T23:02:00.000000Z",
            "status": "verified",
            "duplicate_rows": 0,
            "warnings": "[]",
            "fetched_rows": 1,
            "saved_rows": 1,
        },
    )
    with audit_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    dataset = source.load(_reference(source, receipt))

    assert len(dataset.events) == 1
    assert dataset.events[0]["event_time"] == _ns(_START + timedelta(minutes=1))

    rows[0]["saved_rows"] = 1
    with audit_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="expected-empty"):
        source.load(_reference(source, receipt))
