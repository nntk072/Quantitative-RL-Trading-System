"""Offline contract tests for scoped durable Databento live capture."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO, cast

import pyarrow as pa
import pytest

from artifacts.identity import file_sha256
from integrations.databento import DatabentoLiveCapture, DatabentoSchema, LiveStreamRequest
from integrations.databento.stream import EntitlementGrant
from market_data.event_schemas import FUTURES_TRADE_SCHEMA
from market_data.futures.specs import InstrumentMaster, InstrumentSpec
from market_data.partitioned_bars import (
    publish_futures_trade_dataset,
    resolve_dataset,
)


class _FakeLiveClient:
    def __init__(self) -> None:
        self.stream: BinaryIO | None = None
        self.stream_error: Callable[[Exception], None] | None = None
        self.reconnect: Callable[[object, object], None] | None = None
        self.reconnect_error: Callable[[Exception], None] | None = None
        self.subscription: dict[str, object] | None = None
        self.terminated = False
        self.fail_close = False
        self.wait_until_terminated = False
        self.terminated_event = threading.Event()
        self.reconnect_times = (100, 100)
        self.on_start: Callable[[], None] | None = None
        self.short_write = False

    def add_stream(
        self,
        stream: BinaryIO,
        exception_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        if self.short_write:
            stream._stream = _ShortWriteProxy(stream._stream)  # type: ignore[attr-defined]
        self.stream = stream
        self.stream_error = exception_callback

    def add_reconnect_callback(
        self,
        reconnect_callback: Callable[[object, object], None],
        exception_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        self.reconnect = reconnect_callback
        self.reconnect_error = exception_callback

    def subscribe(
        self,
        *,
        dataset: str,
        schema: str,
        symbols: tuple[str, ...],
        stype_in: str,
        start: int | None,
        snapshot: bool,
    ) -> int:
        self.subscription = {
            "dataset": dataset,
            "schema": schema,
            "symbols": symbols,
            "stype_in": stype_in,
            "start": start,
            "snapshot": snapshot,
        }
        return 0

    def start(self) -> None:
        assert self.stream is not None
        if self.on_start is not None:
            self.on_start()

    def block_for_close(self, timeout: float | None = None) -> None:
        if self.wait_until_terminated:
            self.terminated_event.wait()
            return
        if self.fail_close:
            assert self.stream is not None
            self._write(b"DBN-HEADER\n")
            raise OSError("synthetic disconnect")
        assert self.stream is not None
        self._write(b"DBN-HEADER\n")
        self._write(b"raw-record\n")
        assert self.reconnect is not None
        try:
            self.reconnect(*self.reconnect_times)
        except Exception as exc:
            if self.reconnect_error is not None:
                self.reconnect_error(exc)
            raise

    def _write(self, record: bytes) -> None:
        """Apply the SDK's stream error callback behavior to one record."""
        assert self.stream is not None
        try:
            self.stream.write(record)
        except Exception as exc:
            if self.stream_error is not None:
                self.stream_error(exc)
            raise

    def terminate(self) -> None:
        self.terminated = True
        self.terminated_event.set()


class _ShortWriteProxy:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream

    @property
    def closed(self) -> bool:
        return self.stream.closed

    def write(self, data: bytes) -> int:
        return self.stream.write(data[:2])

    def flush(self) -> None:
        self.stream.flush()

    def fileno(self) -> int:
        return self.stream.fileno()

    def close(self) -> None:
        self.stream.close()


def _request() -> LiveStreamRequest:
    return LiveStreamRequest(
        schema=DatabentoSchema.MBP_10,
        raw_symbols=("ESH6", "ESM6"),
        entitlement_id="synthetic-entitlement",
        max_bytes=1024,
        start_ns=1_700_000_000_000_000_000,
    )


class _FakeEntitlementVerifier:
    def __init__(self, grant: EntitlementGrant) -> None:
        self.grant = grant
        self.calls: list[tuple[str, int]] = []

    def verify(self, entitlement_id: str, now_ns: int) -> EntitlementGrant:
        self.calls.append((entitlement_id, now_ns))
        return self.grant


def _grant(request: LiveStreamRequest, **changes: object) -> EntitlementGrant:
    grant = {
        "entitlement_id": request.entitlement_id,
        "dataset": "GLBX.MDP3",
        "schemas": (request.schema.value,),
        "raw_symbols": request.raw_symbols,
        "valid_from_ns": 0,
        "valid_until_ns": (1 << 63) - 1,
        "order_ids_allowed": True,
        "evidence_sha256": "a" * 64,
    }
    grant.update(changes)
    return EntitlementGrant(
        entitlement_id=cast(str, grant["entitlement_id"]),
        dataset=cast(str, grant["dataset"]),
        schemas=cast(tuple[str, ...], grant["schemas"]),
        raw_symbols=cast(tuple[str, ...], grant["raw_symbols"]),
        valid_from_ns=cast(int, grant["valid_from_ns"]),
        valid_until_ns=cast(int, grant["valid_until_ns"]),
        order_ids_allowed=cast(bool, grant["order_ids_allowed"]),
        evidence_sha256=cast(str, grant["evidence_sha256"]),
    )


def _capture(client: _FakeLiveClient, request: LiveStreamRequest) -> DatabentoLiveCapture:
    verifier = _FakeEntitlementVerifier(_grant(request))
    return DatabentoLiveCapture(client, verifier, clock_ns=lambda: 1_700_000_000_000_000_000)


def test_live_capture_binds_subscription_raw_bytes_and_reconnect_gap(tmp_path: Path) -> None:
    client = _FakeLiveClient()
    request = _request()

    receipt = _capture(client, request).capture(request, tmp_path / "capture")

    assert client.subscription == {
        "dataset": "GLBX.MDP3",
        "schema": "mbp-10",
        "symbols": ("ESH6", "ESM6"),
        "stype_in": "raw_symbol",
        "start": request.start_ns,
        "snapshot": False,
    }
    raw_path = receipt.destination / "raw.dbn"
    journal_path = receipt.destination / "reconnects.jsonl"
    assert raw_path.read_bytes() == b"DBN-HEADER\nraw-record\n"
    assert receipt.raw_sha256 == file_sha256(raw_path)
    assert receipt.journal_sha256 == file_sha256(journal_path)
    assert receipt.coverage_verified is False
    assert receipt.sequence_gaps_checked is False
    assert receipt.reconnect_coverage_verified is False
    assert receipt.reconnect_count == 1
    marker = json.loads(journal_path.read_text(encoding="utf-8"))
    assert marker == {
        "event": "reconnected",
        "last_event_ns": 100,
        "resumed_start_ns": 100,
        "timestamp_discontinuity_candidate": False,
        "candidate_start_ns": None,
        "candidate_end_ns": None,
        "sequence_gap_verified": False,
    }
    manifest = json.loads((receipt.destination / "capture.json").read_text(encoding="utf-8"))
    assert manifest["capture_state"] == "closed"
    assert manifest["coverage_verified"] is False
    assert manifest["sequence_gaps_checked"] is False
    assert manifest["resume_supported"] is False
    assert manifest["reconnect_coverage_verified"] is False
    assert manifest["raw_bytes"] == raw_path.stat().st_size
    assert manifest["raw_sha256"] == file_sha256(raw_path)
    assert manifest["journal_bytes"] == journal_path.stat().st_size
    assert manifest["reconnect_journal_sha256"] == file_sha256(journal_path)
    assert manifest["total_spool_bytes"] == raw_path.stat().st_size + journal_path.stat().st_size
    assert manifest["sequence_continuity"]["status"] == "unknown"
    assert manifest["sequence_continuity"]["reason"] == "sequence_unavailable"
    assert manifest["capture_started_at_ns"] == manifest["capture_finished_at_ns"]
    assert manifest["databento_sdk_version"] is None or isinstance(
        manifest["databento_sdk_version"], str
    )


def test_live_capture_preserves_resume_discontinuity_as_unverified_provenance(
    tmp_path: Path,
) -> None:
    client = _FakeLiveClient()
    client.reconnect_times = (100, 105)
    request = _request()

    receipt = _capture(client, request).capture(request, tmp_path / "capture")

    destination = tmp_path / "capture"
    manifest = json.loads((destination / "capture.json").read_text(encoding="utf-8"))
    journal = json.loads((destination / "reconnects.jsonl").read_text(encoding="utf-8"))
    assert manifest["capture_state"] == "closed"
    assert (destination / "raw.dbn").read_bytes() == b"DBN-HEADER\nraw-record\n"
    assert manifest["coverage_verified"] is False
    assert manifest["sequence_gaps_checked"] is False
    assert manifest["reconnect_coverage_verified"] is False
    assert manifest["resume_supported"] is False
    assert manifest["sequence_continuity"]["status"] == "unknown"
    assert manifest["reconnect_count"] == 1
    assert receipt.coverage_verified is False
    assert receipt.sequence_gaps_checked is False
    assert receipt.reconnect_coverage_verified is False
    assert journal == {
        "event": "reconnected",
        "last_event_ns": 100,
        "resumed_start_ns": 105,
        "timestamp_discontinuity_candidate": True,
        "candidate_start_ns": 100,
        "candidate_end_ns": 105,
        "sequence_gap_verified": False,
    }


def test_finalized_capture_identity_flows_into_dataset_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from market_data.contracts import FinalizedCaptureIdentity

    request = _request()
    receipt = _capture(_FakeLiveClient(), request).capture(request, tmp_path / "capture")
    identity = FinalizedCaptureIdentity.from_manifest(receipt.destination / "capture.json")
    read_bytes = Path.read_bytes

    def reject_raw_payload_materialization(path: Path) -> bytes:
        if path == receipt.destination / "raw.dbn":
            raise AssertionError("capture verification must hash raw data in bounded memory")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_raw_payload_materialization)
    identity.verify()
    monkeypatch.undo()
    instrument_master = InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id="CME.ESH6",
                venue="CME",
                root="ES",
                contract_code="ESH6",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=50,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="CME.US_INDEX.v1",
                effective_from_ns=0,
                effective_to_ns=None,
                source_ref="fixture:instrument:v1",
            ),
        )
    )
    event_time = pa.scalar(1_767_350_000_000_000_000, type=pa.timestamp("ns", tz="UTC"))
    table = pa.Table.from_pydict(
        {
            "event_time": [event_time.as_py()],
            "received_at": [event_time.as_py()],
            "available_at": [event_time.as_py()],
            "source_sequence": pa.array([1], type=pa.int64()),
            "event_index": pa.array([0], type=pa.int64()),
            "instrument_id": ["CME.ESH6"],
            "venue": ["CME"],
            "source_id": ["fixture"],
            "channel_id": [None],
            "schema_id": ["futures-trade-v2"],
            "price_ticks": pa.array([100], type=pa.int64()),
            "quantity": pa.array([1], type=pa.int64()),
            "source_flags": pa.array([0], type=pa.int32()),
        },
        schema=FUTURES_TRADE_SCHEMA,
    )
    published = publish_futures_trade_dataset(
        table,
        tmp_path / "datasets",
        instrument_master=instrument_master,
        instrument_id="CME.ESH6",
        source_id="fixture",
        raw_source_sha256=receipt.raw_sha256,
        request_sha256=request.request_id,
        source_version="synthetic-test-v1",
        capture_identity=identity,
    )
    manifest = json.loads((published.path / "_manifest.json").read_text(encoding="utf-8"))
    resolved = resolve_dataset(published.path)
    assert manifest["raw_source_sha256"] == receipt.raw_sha256
    assert manifest["request_sha256"] == request.request_id
    assert manifest["source_capture_identity"] == identity.to_metadata()
    assert resolved.sequence_continuity is not None
    assert resolved.sequence_continuity.status == "unknown"

    with pytest.raises(ValueError, match="capture identity differs"):
        publish_futures_trade_dataset(
            table,
            tmp_path / "mismatched-datasets",
            instrument_master=instrument_master,
            instrument_id="CME.ESH6",
            source_id="fixture",
            raw_source_sha256=receipt.raw_sha256,
            request_sha256="f" * 64,
            source_version="synthetic-test-v1",
            capture_identity=identity,
        )

    raw_path = receipt.destination / "raw.dbn"
    raw_path.write_bytes(raw_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="raw payload size mismatch|raw payload digest mismatch"):
        publish_futures_trade_dataset(
            table,
            tmp_path / "tampered-datasets",
            instrument_master=instrument_master,
            instrument_id="CME.ESH6",
            source_id="fixture",
            raw_source_sha256=receipt.raw_sha256,
            request_sha256=request.request_id,
            source_version="synthetic-test-v1",
            capture_identity=identity,
        )


@pytest.mark.parametrize(
    ("symbols", "start_ns", "max_bytes"),
    [
        (("ALL_SYMBOLS",), None, 1024),
        (("ESH6", "ESH6"), None, 1024),
        ((), None, 1024),
        (("ESH6",), 0, 1024),
        (("ESH6",), None, 0),
    ],
)
def test_live_stream_request_rejects_unbounded_or_ambiguous_subscription(
    symbols: tuple[str, ...], start_ns: int | None, max_bytes: int
) -> None:
    with pytest.raises(ValueError):
        LiveStreamRequest(
            schema=DatabentoSchema.MBP_10,
            raw_symbols=symbols,
            entitlement_id="synthetic-entitlement",
            max_bytes=max_bytes,
            start_ns=start_ns,
        )


def test_live_stream_request_requires_order_id_rights_for_mbo() -> None:
    with pytest.raises(ValueError, match="order-ID rights request"):
        LiveStreamRequest(
            schema=DatabentoSchema.MBO,
            raw_symbols=("ESH6",),
            entitlement_id="synthetic-entitlement",
            max_bytes=1024,
        )


@pytest.mark.parametrize("max_duration", [0, -1, float("inf"), float("nan"), 86_401])
def test_live_stream_request_rejects_unbounded_duration(max_duration: float) -> None:
    with pytest.raises(ValueError, match="max_duration_seconds"):
        replace(_request(), max_duration_seconds=max_duration)


def test_failed_live_session_preserves_capture_as_incomplete(tmp_path: Path) -> None:
    from market_data.contracts import FinalizedCaptureIdentity

    client = _FakeLiveClient()
    client.fail_close = True

    request = _request()
    with pytest.raises(RuntimeError, match="did not close cleanly"):
        _capture(client, request).capture(request, tmp_path / "failed")

    manifest = json.loads((tmp_path / "failed" / "capture.json").read_text(encoding="utf-8"))
    assert manifest["capture_state"] == "failed"
    assert "source_capture_identity" not in manifest
    with pytest.raises(ValueError, match="lacks source_capture_identity"):
        FinalizedCaptureIdentity.from_manifest(tmp_path / "failed" / "capture.json")
    assert manifest["sequence_continuity"]["status"] == "unknown"
    assert manifest["coverage_verified"] is False
    assert (tmp_path / "failed" / "raw.dbn").is_file()
    assert manifest["raw_bytes"] == len(b"DBN-HEADER\n")
    assert manifest["raw_sha256"] == file_sha256(tmp_path / "failed" / "raw.dbn")
    assert manifest["journal_bytes"] == 0
    assert manifest["reconnect_journal_sha256"] == file_sha256(
        tmp_path / "failed" / "reconnects.jsonl"
    )
    assert manifest["capture_started_at_ns"] == manifest["capture_finished_at_ns"]


def test_short_raw_write_hashes_the_physical_partial_file(tmp_path: Path) -> None:
    client = _FakeLiveClient()
    client.short_write = True
    request = _request()

    with pytest.raises(RuntimeError, match="did not close cleanly"):
        _capture(client, request).capture(request, tmp_path / "short-write")

    raw_path = tmp_path / "short-write" / "raw.dbn"
    manifest = json.loads((tmp_path / "short-write" / "capture.json").read_text(encoding="utf-8"))
    assert raw_path.read_bytes() == b"DB"
    assert manifest["raw_bytes"] == raw_path.stat().st_size
    assert manifest["raw_sha256"] == file_sha256(raw_path)


def test_fsync_failure_hashes_bytes_already_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeLiveClient()
    failed = False
    real_fsync = os.fsync

    def fail_one_fsync(fd: int) -> None:
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("synthetic fsync failure")
        real_fsync(fd)

    client.on_start = lambda: monkeypatch.setattr(os, "fsync", fail_one_fsync)
    request = _request()

    with pytest.raises(RuntimeError, match="did not close cleanly"):
        _capture(client, request).capture(request, tmp_path / "fsync-failure")

    raw_path = tmp_path / "fsync-failure" / "raw.dbn"
    manifest = json.loads((tmp_path / "fsync-failure" / "capture.json").read_text(encoding="utf-8"))
    assert failed
    assert manifest["raw_bytes"] == raw_path.stat().st_size
    assert manifest["raw_sha256"] == file_sha256(raw_path)


def test_live_capture_stops_when_the_declared_spool_limit_is_reached(tmp_path: Path) -> None:
    client = _FakeLiveClient()
    request = LiveStreamRequest(
        schema=DatabentoSchema.MBP_10,
        raw_symbols=("ESH6",),
        entitlement_id="synthetic-entitlement",
        max_bytes=15,
    )

    with pytest.raises(RuntimeError):
        _capture(client, request).capture(request, tmp_path / "limited")

    manifest = json.loads((tmp_path / "limited" / "capture.json").read_text(encoding="utf-8"))
    assert manifest["capture_state"] == "failed"
    assert manifest["raw_bytes"] == len(b"DBN-HEADER\n")
    assert manifest["total_spool_bytes"] <= request.max_bytes
    assert client.terminated


def test_live_capture_refuses_to_overwrite_a_prior_capture(tmp_path: Path) -> None:
    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "capture.json").write_text("preserve", encoding="utf-8")
    request = _request()

    with pytest.raises(FileExistsError):
        _capture(_FakeLiveClient(), request).capture(request, destination)

    assert (destination / "capture.json").read_text(encoding="utf-8") == "preserve"


@pytest.mark.parametrize(
    "grant_changes",
    [
        {"dataset": "GLBX.MDP3-OTHER"},
        {"schemas": ("ohlcv-1m",)},
        {"raw_symbols": ("NQH6",)},
        {"valid_until_ns": 1},
    ],
)
def test_live_capture_denies_insufficient_or_expired_rights_before_sdk_calls(
    tmp_path: Path, grant_changes: dict[str, object]
) -> None:
    request = _request()
    client = _FakeLiveClient()
    verifier = _FakeEntitlementVerifier(_grant(request, **grant_changes))
    capture = DatabentoLiveCapture(client, verifier, clock_ns=lambda: 100)

    with pytest.raises(PermissionError, match="entitlement"):
        capture.capture(request, tmp_path / "denied")

    assert verifier.calls == [(request.entitlement_id, 100)]
    assert client.subscription is None
    assert not (tmp_path / "denied").exists()


def test_mbo_capture_requires_verified_order_id_rights(tmp_path: Path) -> None:
    request = LiveStreamRequest(
        schema=DatabentoSchema.MBO,
        raw_symbols=("ESH6",),
        entitlement_id="synthetic-entitlement",
        max_bytes=1024,
        allow_order_ids=True,
    )
    client = _FakeLiveClient()
    capture = DatabentoLiveCapture(
        client,
        _FakeEntitlementVerifier(_grant(request, order_ids_allowed=False)),
        clock_ns=lambda: 100,
    )

    with pytest.raises(PermissionError, match="entitlement"):
        capture.capture(request, tmp_path / "denied-mbo")
    assert client.subscription is None


def test_live_capture_stops_at_finite_duration(tmp_path: Path) -> None:
    client = _FakeLiveClient()
    client.wait_until_terminated = True
    request = replace(_request(), max_duration_seconds=0.01)

    with pytest.raises(RuntimeError, match="did not close cleanly"):
        _capture(client, request).capture(request, tmp_path / "timeout")

    manifest = json.loads((tmp_path / "timeout" / "capture.json").read_text(encoding="utf-8"))
    assert client.terminated
    assert manifest["capture_state"] == "failed"
    assert manifest["failure_type"] == "TimeoutError"
    assert "raw_sha256" in manifest and "reconnect_journal_sha256" in manifest


def test_live_capture_stops_when_entitlement_expires(tmp_path: Path) -> None:
    client = _FakeLiveClient()
    client.wait_until_terminated = True
    started_ns = 1_700_000_000_000_000_000
    request = replace(_request(), max_duration_seconds=0.2)
    verifier = _FakeEntitlementVerifier(_grant(request, valid_until_ns=started_ns + 50_000_000))
    capture = DatabentoLiveCapture(client, verifier, clock_ns=lambda: started_ns)

    with pytest.raises(RuntimeError, match="did not close cleanly"):
        capture.capture(request, tmp_path / "entitlement-expired")

    manifest = json.loads(
        (tmp_path / "entitlement-expired" / "capture.json").read_text(encoding="utf-8")
    )
    assert client.terminated
    assert manifest["capture_state"] == "failed"
    assert manifest["failure_type"] == "PermissionError"


def test_live_capture_rejects_raw_write_after_entitlement_expiry(tmp_path: Path) -> None:
    client = _FakeLiveClient()
    started_ns = 1_700_000_000_000_000_000
    expired_ns = started_ns + 10_000_000_000
    request = _request()
    verifier = _FakeEntitlementVerifier(_grant(request, valid_until_ns=expired_ns))
    clock_values = iter((started_ns, started_ns, expired_ns))

    def clock_ns() -> int:
        return next(clock_values, expired_ns)

    client.on_start = lambda: client._write(b"must-not-be-written\n")
    capture = DatabentoLiveCapture(client, verifier, clock_ns=clock_ns)

    with pytest.raises(RuntimeError, match="did not close cleanly"):
        capture.capture(request, tmp_path / "raw-expired")

    manifest = json.loads((tmp_path / "raw-expired" / "capture.json").read_text(encoding="utf-8"))
    assert client.terminated
    assert manifest["capture_state"] == "failed"
    assert manifest["failure_type"] == "PermissionError"
    assert manifest["raw_bytes"] == 0
    assert (tmp_path / "raw-expired" / "raw.dbn").read_bytes() == b""


def test_live_capture_rejects_reconnect_journal_after_entitlement_expiry(
    tmp_path: Path,
) -> None:
    client = _FakeLiveClient()
    started_ns = 1_700_000_000_000_000_000
    expired_ns = started_ns + 20_000_000_000
    request = _request()
    verifier = _FakeEntitlementVerifier(_grant(request, valid_until_ns=expired_ns))
    clock_values = iter((started_ns, started_ns, started_ns + 1, started_ns + 2, expired_ns))

    def clock_ns() -> int:
        return next(clock_values, expired_ns)

    capture = DatabentoLiveCapture(client, verifier, clock_ns=clock_ns)

    with pytest.raises(RuntimeError, match="did not close cleanly"):
        capture.capture(request, tmp_path / "reconnect-expired")

    manifest = json.loads(
        (tmp_path / "reconnect-expired" / "capture.json").read_text(encoding="utf-8")
    )
    assert client.terminated
    assert manifest["capture_state"] == "failed"
    assert manifest["failure_type"] == "PermissionError"
    assert manifest["raw_bytes"] == len(b"DBN-HEADER\nraw-record\n")
    assert manifest["reconnect_count"] == 0
    assert (tmp_path / "reconnect-expired" / "reconnects.jsonl").read_text(encoding="utf-8") == ""


def test_total_spool_limit_includes_reconnect_journal(tmp_path: Path) -> None:
    client = _FakeLiveClient()
    request = replace(_request(), max_bytes=len(b"DBN-HEADER\nDBN-HEADER\n"))

    with pytest.raises(RuntimeError):
        _capture(client, request).capture(request, tmp_path / "journal-limited")

    manifest = json.loads(
        (tmp_path / "journal-limited" / "capture.json").read_text(encoding="utf-8")
    )
    assert manifest["capture_state"] == "failed"
    assert manifest["total_spool_bytes"] <= request.max_bytes
    assert client.terminated
