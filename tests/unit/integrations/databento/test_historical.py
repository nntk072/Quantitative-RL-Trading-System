"""Offline checks for approved downloads and checksum-bound Databento replay."""

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest

import integrations.databento.historical as historical_module
from artifacts.atomic import fsync_tree
from integrations.databento import (
    DatabentoDatasetSource,
    DatabentoSchema,
    HistoricalBudget,
    HistoricalRequest,
)
from market_data import dataset_sql
from market_data.contracts import DatasetRef, MarketEventSchema
from market_data.event_schemas import DEPTH_EVENT_SCHEMA, DEPTH_EVENT_SCHEMA_ID
from market_data.futures.specs import InstrumentMaster, InstrumentSpec
from market_data.partitioned_bars import (
    publish_futures_trade_dataset,
    resolve_dataset,
    verify_dataset,
)

_START = 1_704_067_200_000_000_000
_PAGE = 1_000_000


class _Record(SimpleNamespace):
    def __bytes__(self) -> bytes:
        return repr(self).encode()


class _Store:
    def __init__(self, request_args: dict[str, Any], records: tuple[_Record, ...]) -> None:
        self.metadata: Any = SimpleNamespace(
            dataset=request_args["dataset"],
            schema=request_args["schema"],
            start=request_args["start"],
            end=request_args["end"],
            symbols=request_args["symbols"],
            stype_in=request_args["stype_in"],
            stype_out=request_args["stype_out"],
            version=3,
            ts_out=False,
            partial=[],
            not_found=[],
            mappings={
                "NQH4": [
                    {"start_date": date(2024, 1, 1), "end_date": date(2024, 1, 2), "symbol": "74"}
                ]
            },
        )
        self._records = records

    def __iter__(self) -> Iterator[object]:
        return iter(self._records)


class _Client:
    def __init__(self) -> None:
        self.metadata = self
        self.timeseries = self
        self.costs: dict[int, float] = {}
        self.downloads: list[int] = []
        self.failure: int | None = None
        self._decoded: dict[int, _Store] = {}

    def get_cost(self, **args: Any) -> float:
        return self.costs.get(args["start"], 0.1)

    def get_range(self, **args: Any) -> _Store:
        start = args["start"]
        self.downloads.append(start)
        if self.failure == start:
            raise OSError("network interrupted")
        path: Path = args["path"]
        path.write_text(str(start), encoding="utf-8")
        order = _Record(
            rtype=160,
            ts_event=start + 11,
            ts_recv=start + 19,
            publisher_id=1,
            instrument_id=74,
            sequence=1166,
            channel_id=0,
            flags=32,
            action="A",
            side="B",
            order_id=15,
            price=16_001_250_000_000,
            size=1,
        )
        distinct = _Record(**{**vars(order), "order_id": 16})
        store = _Store(args, (order, order, distinct))
        self._decoded[start] = store
        return store

    def decode(self, path: Path) -> _Store:
        return self._decoded[int(path.read_text(encoding="utf-8"))]


def _request() -> HistoricalRequest:
    return HistoricalRequest(
        schema=DatabentoSchema.MBO,
        raw_symbols=("NQH4",),
        start_ns=_START,
        end_ns=_START + 2 * _PAGE,
        entitlement_id="fixture-rights",
        page_span_ns=_PAGE,
        allow_order_ids=True,
    )


def _feed_request(schema: DatabentoSchema) -> HistoricalRequest:
    return HistoricalRequest(
        schema=schema,
        raw_symbols=("NQH4",),
        start_ns=_START,
        end_ns=_START + _PAGE,
        entitlement_id="fixture-rights",
        page_span_ns=_PAGE,
        allow_order_ids=schema is DatabentoSchema.MBO,
    )


def _master() -> InstrumentMaster:
    return InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id="XCME:NQH4",
                venue="XCME",
                root="NQ",
                contract_code="NQH4",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=20,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="fixture-calendar",
                effective_from_ns=0,
                effective_to_ns=None,
                source_ref="synthetic fixture",
            ),
        )
    )


class _FeedClient:
    def __init__(self, record: _Record, schema: DatabentoSchema) -> None:
        self.metadata = self
        self.timeseries = self
        self.record = record
        self.schema = schema
        self.decoded: dict[str, _Store] = {}

    def get_cost(self, **args: Any) -> float:
        return 0.1

    def get_range(self, **args: Any) -> _Store:
        path: Path = args["path"]
        path.write_bytes(b"synthetic-db n-page")
        store = _Store(args, (self.record,))
        self.decoded[str(path)] = store
        return store

    def decode(self, path: Path) -> _Store:
        return next(iter(self.decoded.values()))


def test_dry_run_and_requotes_block_unapproved_spend(tmp_path: Path) -> None:
    """Require the same approved scope and destination before making paid requests."""
    client = _Client()
    source = DatabentoDatasetSource(client=client)
    request = _request()
    quote = source.quote(request)
    assert quote.total_usd == Decimal("0.2")
    assert client.downloads == []
    with pytest.raises(ValueError, match="spend ceiling"):
        HistoricalBudget(quote, "approval", Decimal("0.19"), tmp_path)
    budget = HistoricalBudget(quote, "approval", Decimal("0.20"), tmp_path)
    with pytest.raises(ValueError, match="approval does not match"):
        source.fetch(replace(request, raw_symbols=("ESH4",)), budget, tmp_path)
    with pytest.raises(ValueError, match="approval does not match"):
        source.fetch(request, budget, tmp_path / "different-destination")
    client.costs[_START] = 0.11
    with pytest.raises(ValueError, match="cost exceeds"):
        source.fetch(request, budget, tmp_path)
    assert client.downloads == []


def test_resume_only_missing_page_after_cost_change_and_detect_tampering(tmp_path: Path) -> None:
    """Keep finalized pages immutable and resume with the original approved quote."""
    client = _Client()
    source = DatabentoDatasetSource(client=client)
    request = _request()
    budget = HistoricalBudget(source.quote(request), "approval", Decimal("0.20"), tmp_path)
    client.costs[_START + _PAGE] = 0.11
    with pytest.raises(ValueError, match="cost exceeds"):
        source.fetch(request, budget, tmp_path)
    assert client.downloads == [_START]
    client.costs[_START + _PAGE] = 0.10
    receipt = source.fetch(request, budget, tmp_path)
    assert source.fetch(request, budget, tmp_path) == receipt
    assert client.downloads == [_START, _START + _PAGE]
    (tmp_path / "page-0000" / "raw.dbn.zst").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        source.read_receipt(request, tmp_path)


def test_fresh_source_resumes_verified_page_after_publish_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse a complete staged page after interruption before its final rename."""
    client = _Client()
    source = DatabentoDatasetSource(client=client)
    request = _request()
    budget = HistoricalBudget(source.quote(request), "approval", Decimal("0.2"), tmp_path)
    real_fsync_tree = fsync_tree

    def interrupt_before_page_rename(path: Path) -> None:
        if path.name == ".page-0000.pending":
            raise OSError("simulated interruption before page rename")
        real_fsync_tree(path)

    monkeypatch.setattr(historical_module, "fsync_tree", interrupt_before_page_rename)
    with pytest.raises(OSError, match="before page rename"):
        source.fetch(request, budget, tmp_path)

    staged_page = tmp_path / ".page-0000.pending"
    assert (staged_page / "page.json").is_file()
    assert client.downloads == [_START]

    monkeypatch.setattr(historical_module, "fsync_tree", real_fsync_tree)
    resumed_source = DatabentoDatasetSource(client=client)
    receipt = resumed_source.fetch(request, budget, tmp_path)

    assert client.downloads == [_START, _START + _PAGE]
    assert not staged_page.exists()
    assert (tmp_path / "page-0000" / "page.json").is_file()
    assert len(receipt.page_hashes) == len(request.pages)


def test_failed_paid_page_requires_reconciliation_before_retry(tmp_path: Path) -> None:
    """Keep a durable reservation when SDK charges are ambiguous."""
    client = _Client()
    source = DatabentoDatasetSource(client=client)
    request = _request()
    budget = HistoricalBudget(source.quote(request), "approval", Decimal("0.2"), tmp_path)
    client.failure = _START
    with pytest.raises(OSError, match="network interrupted"):
        source.fetch(request, budget, tmp_path)
    client.failure = None
    with pytest.raises(RuntimeError, match="unreconciled paid attempt"):
        source.fetch(request, budget, tmp_path)
    assert client.downloads == [_START]
    assert (tmp_path / ".page-0000.pending" / "attempt.json").is_file()


def test_logical_dataset_replays_archive_without_client_and_keeps_repeated_sequence(
    tmp_path: Path,
) -> None:
    """Collapse identical encodings and keep distinct orders sharing vendor sequences."""
    client = _Client()
    request = _request()
    fetcher = DatabentoDatasetSource(client=client)
    budget = HistoricalBudget(fetcher.quote(request), "approval", Decimal("0.2"), tmp_path)
    receipt = fetcher.fetch(request, budget, tmp_path)
    source = DatabentoDatasetSource(
        decoder=client.decode,
        archives={"offline": receipt},
        instrument_master=_master(),
        raw_symbol_aliases={"NQH4": "XCME:NQH4"},
    )
    start = datetime(2024, 1, 1, tzinfo=UTC)
    dataset_ref = DatasetRef(
        dataset_id="offline",
        instrument_id="XCME:NQH4",
        start=start,
        end=start + timedelta(milliseconds=2),
        timezone="UTC",
        schema=MarketEventSchema(
            "depth", DEPTH_EVENT_SCHEMA_ID, tuple(DEPTH_EVENT_SCHEMA.names), "event_time"
        ),
        provenance_id=source.normalized_provenance_id(receipt),
    )
    dataset = source.load(dataset_ref)
    assert [row["order_id"] for row in dataset.events] == ["15", "16", "15", "16"]
    assert [row["source_sequence"] for row in dataset.events] == [1166] * 4
    assert [row["event_index"] for row in dataset.events] == [0, 32, 64, 96]
    assert dataset.events[0]["event_time"] == _START + 11
    assert dataset.events[0]["received_at"] == _START + 19
    assert dataset.events[0]["price_ticks"] == 64_005
    assert source.load(dataset_ref) == dataset
    assert client.downloads == [_START, _START + _PAGE]


@pytest.mark.parametrize("schema", list(DatabentoSchema))
def test_verified_archive_publishes_and_queries_exact_event_rows(
    tmp_path: Path, schema: DatabentoSchema
) -> None:
    common = {
        "publisher_id": 1,
        "instrument_id": 74,
        "flags": 32,
    }
    if schema is DatabentoSchema.OHLCV_1M:
        record = _Record(
            **common,
            rtype=33,
            ts_event=_START,
            open=16_000_000_000_000,
            high=16_001_000_000_000,
            low=15_999_000_000_000,
            close=16_000_500_000_000,
            volume=3,
        )
    elif schema is DatabentoSchema.MBO:
        record = _Record(
            **common,
            rtype=160,
            ts_event=_START + 10,
            ts_recv=_START + 20,
            sequence=1166,
            channel_id=7,
            action="A",
            side="B",
            order_id=15,
            price=16_001_250_000_000,
            size=1,
        )
    else:
        record = _Record(
            **common,
            rtype=1 if schema is DatabentoSchema.TBBO else 10,
            ts_event=_START + 10,
            ts_recv=_START + 20,
            sequence=1166,
            channel_id=7,
            action="T" if schema is DatabentoSchema.TBBO else "A",
            side="B",
            price=16_001_250_000_000,
            size=1,
            levels=[
                SimpleNamespace(
                    bid_px=16_000_000_000_000,
                    bid_sz=2,
                    ask_px=16_002_500_000_000,
                    ask_sz=3,
                )
                for _ in range(10 if schema is DatabentoSchema.MBP_10 else 1)
            ],
        )
    request = _feed_request(schema)
    client = _FeedClient(record, schema)
    fetcher = DatabentoDatasetSource(client=client)
    archive_path = tmp_path / "archive"
    receipt = fetcher.fetch(
        request,
        HistoricalBudget(fetcher.quote(request), "fixture-approval", Decimal("0.10"), archive_path),
        archive_path,
    )
    source = DatabentoDatasetSource(
        decoder=client.decode,
        instrument_master=_master(),
        raw_symbol_aliases={"NQH4": "XCME:NQH4"},
    )
    published = source.publish_archive(receipt, tmp_path / "published")
    assert published
    con = duckdb.connect()
    try:
        tables = []
        for item in published:
            resolved = resolve_dataset(item.path)
            verify_dataset(resolved)
            tables.append(dataset_sql.futures_event_tape_sql(con, resolved))
        assert sum(table.num_rows for table in tables) == (
            3 if schema is DatabentoSchema.TBBO else 20 if schema is DatabentoSchema.MBP_10 else 1
        )
        for table in tables:
            assert table.column("instrument_id").to_pylist() == ["XCME:NQH4"] * table.num_rows
        if schema is DatabentoSchema.OHLCV_1M:
            assert tables[0].column("open_ticks").to_pylist() == [64_000]
            assert tables[0].column("available_at").cast("int64").to_pylist() == [
                _START + 60_000_000_000
            ]
            assert tables[0].column("channel_id").to_pylist() == [None]
        if schema is DatabentoSchema.TBBO:
            trade_table = next(
                dataset_sql.futures_event_tape_sql(con, resolve_dataset(item.path))
                for item in published
                if resolve_dataset(item.path).event_kind == "futures_trade"
            )
            assert trade_table.column("price_ticks").to_pylist() == [64_005]
            assert trade_table.column("received_at").cast("int64").to_pylist() == [_START + 20]
        if schema is DatabentoSchema.MBP_10:
            assert (
                sorted(tables[0].column("price_ticks").to_pylist()) == [64_000] * 10 + [64_010] * 10
            )
        if schema is DatabentoSchema.MBO:
            assert tables[0].column("price_ticks").to_pylist() == [64_005]
            assert tables[0].column("channel_id").to_pylist() == ["7"]
        replay = source.publish_archive(receipt, tmp_path / "published")
        assert replay == published
    finally:
        con.close()


def test_archive_publication_requires_instrument_alias_before_writing(tmp_path: Path) -> None:
    schema = DatabentoSchema.MBO
    record = _Record(
        rtype=160,
        ts_event=_START + 10,
        ts_recv=_START + 20,
        publisher_id=1,
        instrument_id=74,
        sequence=1166,
        channel_id=0,
        flags=32,
        action="A",
        side="B",
        order_id=15,
        price=16_001_250_000_000,
        size=1,
    )
    request = _feed_request(schema)
    client = _FeedClient(record, schema)
    fetcher = DatabentoDatasetSource(client=client)
    archive_path = tmp_path / "archive"
    receipt = fetcher.fetch(
        request,
        HistoricalBudget(fetcher.quote(request), "fixture-approval", Decimal("0.10"), archive_path),
        archive_path,
    )
    source = DatabentoDatasetSource(decoder=client.decode, instrument_master=_master())
    store = tmp_path / "published"
    with pytest.raises(KeyError):
        source.publish_archive(receipt, store)
    assert not store.exists()


def test_tbbo_publication_failure_does_not_expose_partial_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _Record(
        rtype=1,
        ts_event=_START + 10,
        ts_recv=_START + 20,
        publisher_id=1,
        instrument_id=74,
        flags=32,
        sequence=1166,
        channel_id=7,
        action="T",
        price=16_001_250_000_000,
        size=1,
        levels=[
            SimpleNamespace(
                bid_px=16_000_000_000_000,
                bid_sz=2,
                ask_px=16_002_500_000_000,
                ask_sz=3,
            )
        ],
    )
    request = _feed_request(DatabentoSchema.TBBO)
    client = _FeedClient(record, request.schema)
    fetcher = DatabentoDatasetSource(client=client)
    archive_path = tmp_path / "archive"
    receipt = fetcher.fetch(
        request,
        HistoricalBudget(fetcher.quote(request), "fixture-approval", Decimal("0.10"), archive_path),
        archive_path,
    )
    source = DatabentoDatasetSource(
        decoder=client.decode,
        instrument_master=_master(),
        raw_symbol_aliases={"NQH4": "XCME:NQH4"},
    )
    store = tmp_path / "published"
    real_trade_publisher = publish_futures_trade_dataset

    def fail_late_group(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("injected later-group validation failure")

    monkeypatch.setattr(historical_module, "publish_futures_trade_dataset", fail_late_group)
    with pytest.raises(ValueError, match="injected later-group"):
        source.publish_archive(receipt, store)
    assert list(store.iterdir()) == []

    monkeypatch.setattr(historical_module, "publish_futures_trade_dataset", real_trade_publisher)
    published = source.publish_archive(receipt, store)
    assert len(published) == 2
    for dataset in published:
        verify_dataset(resolve_dataset(dataset.path))
    assert source.publish_archive(receipt, store) == published


@pytest.mark.parametrize(
    "change",
    [
        {"raw_symbols": ("ALL_SYMBOLS",)},
        {"raw_symbols": ("NQH4", "NQH4")},
        {"page_span_ns": 1},
        {"allow_order_ids": False},
    ],
)
def test_request_requires_explicit_bounded_rights(change: dict[str, Any]) -> None:
    """Reject wildcard data scope, unbounded pagination, and missing MBO rights."""
    with pytest.raises(ValueError):
        replace(_request(), **change)


def test_new_quote_cannot_erase_previous_archive_spend(tmp_path: Path) -> None:
    """Count prior approved pages when re-approval changes the per-page quote."""
    client = _Client()
    source = DatabentoDatasetSource(client=client)
    request = _request()
    original = HistoricalBudget(source.quote(request), "first", Decimal("0.20"), tmp_path)
    client.costs[_START + _PAGE] = 0.15
    with pytest.raises(ValueError, match="cost exceeds"):
        source.fetch(request, original, tmp_path)
    client.costs[_START] = 0.01
    updated = HistoricalBudget(source.quote(request), "updated", Decimal("0.16"), tmp_path)
    with pytest.raises(ValueError, match="reserved costs"):
        source.fetch(request, updated, tmp_path)
    assert client.downloads == [_START]
