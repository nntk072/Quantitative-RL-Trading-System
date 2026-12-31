"""Versioned futures event publication through the shared partition owner."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import inspect
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from features.input_view import FuturesFeatureIdentity
from market_data import dataset_sql
from market_data.event_schemas import (
    DEPTH_EVENT_SCHEMA,
    FUTURES_BAR_SCHEMA,
    FUTURES_ROLL_LEDGER_SCHEMA,
    FUTURES_TRADE_SCHEMA,
    LEGACY_FUTURES_TRADE_SCHEMA,
    validate_futures_roll_ledger,
    validate_futures_trades,
)
from market_data.futures.rollover import roll_opportunity_witness_set_sha256
from market_data.futures.specs import InstrumentMaster, InstrumentSpec
from market_data.partitioned_bars import (
    DatasetResolutionError,
    SessionCoverageReceipt,
    publish_depth_event_dataset,
    publish_derived_futures_bar_dataset,
    publish_futures_bar_dataset,
    publish_futures_roll_ledger_dataset,
    publish_futures_trade_dataset,
    resolve_dataset,
    verify_dataset,
)


@pytest.mark.parametrize(
    "unsupported_errno",
    [
        errno.EINVAL,
        errno.ENOSYS,
        getattr(errno, "EOPNOTSUPP", errno.EINVAL),
    ],
)
def test_staged_directory_publication_falls_back_atomically_when_noreplace_is_unsupported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, unsupported_errno: int
) -> None:
    import market_data.partitioned_bars as partitioned_bars

    class UnsupportedRename:
        argtypes: object = None
        restype: object = None

        def __call__(self, *_args: object) -> int:
            ctypes.set_errno(unsupported_errno)
            return -1

    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda *_args, **_kwargs: SimpleNamespace(renameat2=UnsupportedRename()),
    )
    source = tmp_path / "staged"
    destination = tmp_path / "published"
    source.mkdir()
    (source / "payload").write_text("complete", encoding="utf-8")

    partitioned_bars.publish_staged_directory_noreplace(source, destination)

    assert not source.exists()
    assert (destination / "payload").read_text(encoding="utf-8") == "complete"


def test_staged_directory_publication_fallback_preserves_existing_destination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import market_data.partitioned_bars as partitioned_bars

    class UnsupportedRename:
        argtypes: object = None
        restype: object = None

        def __call__(self, *_args: object) -> int:
            ctypes.set_errno(errno.EINVAL)
            return -1

    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda *_args, **_kwargs: SimpleNamespace(renameat2=UnsupportedRename()),
    )
    source = tmp_path / "staged"
    destination = tmp_path / "published"
    source.mkdir()
    destination.mkdir()
    (source / "payload").write_text("new", encoding="utf-8")
    (destination / "payload").write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        partitioned_bars.publish_staged_directory_noreplace(source, destination)

    assert (source / "payload").read_text(encoding="utf-8") == "new"
    assert (destination / "payload").read_text(encoding="utf-8") == "existing"


def test_staged_directory_publication_fallback_serializes_same_target_race(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import market_data.partitioned_bars as partitioned_bars

    class UnsupportedRename:
        argtypes: object = None
        restype: object = None

        def __call__(self, *_args: object) -> int:
            ctypes.set_errno(errno.EINVAL)
            return -1

    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda *_args, **_kwargs: SimpleNamespace(renameat2=UnsupportedRename()),
    )
    target = tmp_path / "published"
    sources = (tmp_path / "staged-a", tmp_path / "staged-b")
    for source, value in zip(sources, ("a", "b"), strict=True):
        source.mkdir()
        (source / "payload").write_text(value, encoding="utf-8")

    def publish(source: Path) -> str:
        try:
            partitioned_bars.publish_staged_directory_noreplace(source, target)
        except FileExistsError:
            return "exists"
        return "published"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = tuple(executor.map(publish, sources))

    assert sorted(outcomes) == ["exists", "published"]
    winner = (target / "payload").read_text(encoding="utf-8")
    assert winner in {"a", "b"}
    loser = sources[0] if winner == "b" else sources[1]
    assert (loser / "payload").is_file()


def test_staged_directory_publication_fallback_preserves_unrelated_rename_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import market_data.partitioned_bars as partitioned_bars

    class FailedRename:
        argtypes: object = None
        restype: object = None

        def __call__(self, *_args: object) -> int:
            ctypes.set_errno(errno.EPERM)
            return -1

    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda *_args, **_kwargs: SimpleNamespace(renameat2=FailedRename()),
    )
    source = tmp_path / "staged"
    destination = tmp_path / "published"
    source.mkdir()
    (source / "payload").write_text("complete", encoding="utf-8")

    with pytest.raises(OSError) as error:
        partitioned_bars.publish_staged_directory_noreplace(source, destination)

    assert error.value.errno == errno.EPERM
    assert source.is_dir()
    assert not destination.exists()


def test_staged_directory_publication_uses_windows_rename_no_replace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import market_data.partitioned_bars as partitioned_bars

    real_rename = os.rename
    rename_calls: list[tuple[Path, Path]] = []

    def windows_rename(source: Path, destination: Path) -> None:
        rename_calls.append((source, destination))
        if os.path.lexists(destination):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))
        real_rename(source, destination)

    monkeypatch.setattr(
        partitioned_bars,
        "os",
        SimpleNamespace(name="nt", path=os.path, rename=windows_rename),
    )
    source = tmp_path / "staged"
    destination = tmp_path / "published"
    source.mkdir()
    (source / "payload").write_text("complete", encoding="utf-8")

    partitioned_bars.publish_staged_directory_noreplace(source, destination)

    assert rename_calls == [(source, destination)]
    assert (destination / "payload").read_text(encoding="utf-8") == "complete"


def test_staged_directory_publication_preserves_windows_rename_race_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import market_data.partitioned_bars as partitioned_bars

    def raced_rename(source: Path, destination: Path) -> None:
        destination.mkdir()
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))

    monkeypatch.setattr(
        partitioned_bars,
        "os",
        SimpleNamespace(name="nt", path=os.path, rename=raced_rename),
    )
    source = tmp_path / "staged"
    destination = tmp_path / "published"
    source.mkdir()

    with pytest.raises(FileExistsError):
        partitioned_bars.publish_staged_directory_noreplace(source, destination)

    assert source.is_dir()
    assert destination.is_dir()


RAW_SOURCE_SHA256 = "a" * 64
REQUEST_SHA256 = "b" * 64
SOURCE_VERSION = "fixture-provider-v1"

EVENT_TIME = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
RECEIVED_AT = datetime(2026, 1, 2, 9, 30, 0, 1000, tzinfo=UTC)
AVAILABLE_AT = datetime(2026, 1, 2, 9, 30, 0, 2000, tzinfo=UTC)


def _instrument_master(*, source_ref: str = "exchange:fixture:v1") -> InstrumentMaster:
    spec = InstrumentSpec(
        instrument_id="CME.ESZ6",
        venue="CME",
        root="ES",
        contract_code="ESZ6",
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
        source_ref=source_ref,
    )
    return InstrumentMaster((spec,))


def _trade_table() -> pa.Table:
    return pa.table(
        {
            "event_time": pa.array([EVENT_TIME], type=pa.timestamp("ns", tz="UTC")),
            "received_at": pa.array([RECEIVED_AT], type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array([AVAILABLE_AT], type=pa.timestamp("ns", tz="UTC")),
            "source_sequence": pa.array([1], type=pa.int64()),
            "event_index": pa.array([0], type=pa.int64()),
            "instrument_id": ["CME.ESZ6"],
            "venue": ["CME"],
            "source_id": ["fixture"],
            "channel_id": [None],
            "schema_id": ["futures-trade-v2"],
            "price_ticks": pa.array([-1], type=pa.int64()),
            "quantity": pa.array([2], type=pa.int64()),
            "source_flags": pa.array([0], type=pa.int32()),
        },
        schema=FUTURES_TRADE_SCHEMA,
    )


def _depth_table() -> pa.Table:
    return pa.table(
        {
            "event_time": pa.array([EVENT_TIME], type=pa.timestamp("ns", tz="UTC")),
            "received_at": pa.array([RECEIVED_AT], type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array([AVAILABLE_AT], type=pa.timestamp("ns", tz="UTC")),
            "source_sequence": pa.array([2], type=pa.int64()),
            "event_index": pa.array([0], type=pa.int64()),
            "instrument_id": ["CME.ESZ6"],
            "venue": ["CME"],
            "source_id": ["fixture"],
            "channel_id": ["CME:1"],
            "schema_id": ["depth-event-v2"],
            "record_type": ["snapshot"],
            "side": ["bid"],
            "level": pa.array([0], type=pa.int32()),
            "order_id": [None],
            "action": ["snapshot"],
            "price_ticks": pa.array([-1], type=pa.int64()),
            "quantity": pa.array([2], type=pa.int64()),
            "source_flags": pa.array([0], type=pa.int32()),
        },
        schema=DEPTH_EVENT_SCHEMA,
    )


def _bar_table() -> pa.Table:
    return pa.table(
        {
            "event_time": pa.array([EVENT_TIME], type=pa.timestamp("ns", tz="UTC")),
            "received_at": pa.array([None], type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array(
                [EVENT_TIME + timedelta(minutes=1)], type=pa.timestamp("ns", tz="UTC")
            ),
            "source_sequence": pa.array([None], type=pa.int64()),
            "source_flags": pa.array([None], type=pa.int32()),
            "event_index": pa.array([0], type=pa.int64()),
            "instrument_id": ["CME.ESZ6"],
            "venue": ["CME"],
            "source_id": ["fixture"],
            "channel_id": [None],
            "schema_id": ["futures-bar-v1"],
            "open_ticks": pa.array([1], type=pa.int64()),
            "high_ticks": pa.array([2], type=pa.int64()),
            "low_ticks": pa.array([0], type=pa.int64()),
            "close_ticks": pa.array([1], type=pa.int64()),
            "volume": pa.array([2], type=pa.int64()),
        },
        schema=FUTURES_BAR_SCHEMA,
    )


def _futures_feature_identity(seed: str = "a") -> FuturesFeatureIdentity:
    digest = seed * 64
    return FuturesFeatureIdentity(
        contract_mapping_sha256=digest,
        calendar_revision_sha256="b" * 64,
        roll_rule_id="fixture-roll-v1",
        roll_rule_sha256="c" * 64,
        roll_ledger_sha256="d" * 64,
        roll_opportunity_witness_sha256=roll_opportunity_witness_set_sha256(()),
    )


def _publish_futures_bars(store: Path, identity: FuturesFeatureIdentity | None = None):
    if identity is None:
        raise ValueError("derived futures bar fixtures require an explicit identity")
    return publish_derived_futures_bar_dataset(
        _bar_table(),
        store,
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
        futures_feature_identity=identity,
        roll_opportunity_witnesses=(),
    )


def _publish_raw_futures_bars(store: Path, *, session_coverage=None):
    return publish_futures_bar_dataset(
        _bar_table(),
        store,
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
        session_coverage=session_coverage,
    )


def test_derived_futures_bars_reject_missing_bound_roll_opportunity_witness(
    tmp_path: Path,
) -> None:
    published = _publish_futures_bars(tmp_path, _futures_feature_identity())
    rewritten = _rewrite_manifest(
        published.path,
        lambda manifest: manifest.pop("roll_opportunity_witnesses"),
    )

    with pytest.raises(DatasetResolutionError, match="lacks roll-opportunity witness"):
        resolve_dataset(rewritten)


def _rewrite_manifest(dataset_path: Path, mutate) -> Path:
    manifest_path = dataset_path / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(manifest)
    raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    manifest_path.write_bytes(raw)
    new_path = dataset_path.with_name(hashlib.sha256(raw).hexdigest())
    dataset_path.rename(new_path)
    return new_path


def test_futures_trade_publisher_binds_contract_schema_and_master_hash(tmp_path: Path) -> None:
    master = _instrument_master()

    published = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=master,
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    resolved = resolve_dataset(published.path)
    manifest = json.loads((published.path / "_manifest.json").read_text(encoding="utf-8"))

    assert published.row_count == 1
    assert resolved.venue == "CME"
    assert resolved.instrument_root == "ES"
    assert resolved.contract_code == "ESZ6"
    assert resolved.instrument_master_sha256 == master.content_sha256
    assert resolved.schema_id == "futures-trade-v2"
    assert resolved.sequence_continuity is not None
    assert resolved.sequence_continuity.status == "unknown"
    assert manifest["raw_source_sha256"] == RAW_SOURCE_SHA256
    assert manifest["request_sha256"] == REQUEST_SHA256
    assert manifest["source_version"] == SOURCE_VERSION
    assert manifest["partitions"][0]["path"].startswith(
        "venue=CME/root=ES/contract=ESZ6/schema=futures-trade-v2/"
    )
    verify_dataset(resolved)


def test_synthetic_capture_identity_reaches_dataset_verifier_and_tamper_is_rejected(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from market_data.partitioned_bars import partition_content_sha256

    capture_path = tmp_path / "capture"
    capture_path.mkdir()
    raw_path = capture_path / "raw.dbn"
    journal_path = capture_path / "reconnects.jsonl"
    raw_path.write_bytes(b"synthetic-dbn-header\nsynthetic-trade\n")
    journal_path.write_bytes(b'{"event":"closed","sequence_gap_verified":false}\n')
    request_payload = json.dumps(
        {"dataset": "synthetic", "schema": "mbp-10", "symbols": ["ESH6"]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    raw_source_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    request_sha256 = hashlib.sha256(request_payload).hexdigest()

    published = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=raw_source_sha256,
        request_sha256=request_sha256,
        source_version=SOURCE_VERSION,
    )
    resolved = resolve_dataset(published.path)
    manifest = json.loads((published.path / "_manifest.json").read_text(encoding="utf-8"))

    assert manifest["raw_source_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert manifest["request_sha256"] == request_sha256
    assert manifest["sequence_continuity"]["status"] == "unknown"
    assert resolved.sequence_continuity is not None
    assert resolved.sequence_continuity.status == "unknown"
    verify_dataset(resolved)

    entry = resolved.partitions[0]
    partition_path = published.path / entry.path
    table = pq.read_table(partition_path)
    event_index = table.schema.get_field_index("event_index")
    changed = table.set_column(
        event_index,
        table.schema.field(event_index),
        pa.array([1], type=pa.int64()),
    )
    pq.write_table(changed, partition_path)
    changed_digest = partition_content_sha256(changed)
    rebound_root = _rewrite_manifest(
        published.path,
        lambda value: value["partitions"][0].update(content_sha256=changed_digest),
    )
    rebound = replace(
        resolved,
        root=rebound_root,
        identity=rebound_root.name,
        partitions=(replace(entry, content_sha256=changed_digest),),
    )

    with pytest.raises(DatasetResolutionError, match="sequence continuity digest"):
        verify_dataset(rebound)


def test_futures_publication_binds_explicit_sequence_declaration(tmp_path: Path) -> None:
    from market_data.sequence_continuity import SequenceDomainDeclaration

    published = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
        sequence_declaration=SequenceDomainDeclaration(
            "fixture",
            "synthetic-domain",
            True,
            ("epoch-1",),
            declaration_sha256="a" * 64,
            event_epoch_by_index=((0, "epoch-1"),),
            scope="source",
        ),
    )

    resolved = resolve_dataset(published.path)

    assert resolved.sequence_continuity is not None
    assert resolved.sequence_continuity.status == "unknown"
    assert resolved.sequence_continuity.reason == "authenticated_provider_contract_unavailable"


def test_futures_resolution_recomputes_sequence_result_from_partition_rows(
    tmp_path: Path,
) -> None:
    published = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    partition_path = next(published.path.rglob("*.parquet"))
    table = pq.read_table(partition_path)
    sequence_index = table.schema.get_field_index("source_sequence")
    table = table.set_column(
        sequence_index,
        table.schema.field(sequence_index),
        pa.array([999], type=pa.int64()),
    )
    pq.write_table(table, partition_path)

    with pytest.raises(DatasetResolutionError, match="sequence continuity"):
        resolve_dataset(published.path)


def test_futures_verification_recomputes_declared_sequence_digest_after_manifest_rebind(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from market_data.partitioned_bars import partition_content_sha256
    from market_data.sequence_continuity import SequenceDomainDeclaration

    published = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
        sequence_declaration=SequenceDomainDeclaration(
            "fixture",
            "synthetic-domain",
            True,
            ("epoch-1",),
            declaration_sha256="a" * 64,
            event_epoch_by_index=((0, "epoch-1"),),
            scope="source",
        ),
    )
    resolved = resolve_dataset(published.path)
    entry = resolved.partitions[0]
    partition_path = published.path / entry.path
    table = pq.read_table(partition_path)
    sequence_index = table.schema.get_field_index("event_index")
    changed = table.set_column(
        sequence_index, table.schema.field(sequence_index), pa.array([1], type=pa.int64())
    )
    pq.write_table(changed, partition_path)
    changed_digest = partition_content_sha256(changed)
    rebound_root = _rewrite_manifest(
        published.path,
        lambda manifest: manifest["partitions"][0].update(content_sha256=changed_digest),
    )
    rebound = replace(
        resolved,
        root=rebound_root,
        identity=rebound_root.name,
        partitions=(replace(entry, content_sha256=changed_digest),),
    )

    with pytest.raises(DatasetResolutionError, match="sequence continuity digest"):
        verify_dataset(rebound)


def test_futures_trade_publisher_reads_legacy_v1_layout(tmp_path: Path) -> None:
    row = _trade_table().to_pylist()[0]
    row["schema_id"] = "futures-trade-v1"
    row["channel_id"] = "legacy-channel"
    table = pa.Table.from_pylist([row], schema=LEGACY_FUTURES_TRADE_SCHEMA)
    published = publish_futures_trade_dataset(
        table,
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    verify_dataset(resolve_dataset(published.path))


def test_futures_trade_validator_rejects_empty_non_null_channel() -> None:
    row = _trade_table().to_pylist()[0]
    row["schema_id"] = "futures-trade-v2"
    row["channel_id"] = " "
    table = pa.Table.from_pylist([row], schema=FUTURES_TRADE_SCHEMA)

    assert any(
        problem.reason.startswith("channel_id") for problem in validate_futures_trades(table)
    )


def test_depth_publisher_keeps_mbp_order_id_null_and_resolves(tmp_path: Path) -> None:
    published = publish_depth_event_dataset(
        _depth_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )

    resolved = resolve_dataset(published.path)
    verify_dataset(resolved)
    path = published.path / resolved.partitions[0].path
    stored = pq.read_table(path)

    assert stored.column("order_id").to_pylist() == [None]


def test_futures_dataset_identity_includes_instrument_master_content(tmp_path: Path) -> None:
    first = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    corrected = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(source_ref="exchange:fixture:corrected"),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )

    assert first.identity != corrected.identity


def test_futures_dataset_identity_binds_raw_source_and_request(tmp_path: Path) -> None:
    first = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    changed_source = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256="c" * 64,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    changed_request = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256="d" * 64,
        source_version=SOURCE_VERSION,
    )

    assert len({first.identity, changed_source.identity, changed_request.identity}) == 3


def test_derived_futures_manifest_roundtrips_feature_identity(tmp_path: Path) -> None:
    identity = _futures_feature_identity()
    published = _publish_futures_bars(tmp_path / "store", identity)

    manifest = json.loads((published.path / "_manifest.json").read_text(encoding="utf-8"))
    resolved = resolve_dataset(published.path, expected_futures_feature_identity=identity)

    assert {key: manifest[key] for key in identity.to_metadata()} == identity.to_metadata()
    assert resolved.futures_feature_identity == identity


@pytest.mark.parametrize(
    ("mutate", "expected_message"),
    [
        (
            lambda manifest: manifest.pop("roll_ledger_sha256"),
            "futures feature identity",
        ),
        (
            lambda manifest: manifest.__setitem__("content_sha256", "e" * 64),
            "futures feature identity",
        ),
        (
            lambda manifest: manifest.__setitem__("contract_mapping_sha256", "f" * 64),
            "futures feature identity",
        ),
    ],
)
def test_derived_futures_manifest_rejects_incomplete_or_inconsistent_identity(
    tmp_path: Path, mutate, expected_message: str
) -> None:
    published = _publish_futures_bars(tmp_path / "store", _futures_feature_identity())
    modified_path = _rewrite_manifest(published.path, mutate)

    with pytest.raises(DatasetResolutionError, match=expected_message):
        resolve_dataset(modified_path)


def test_derived_futures_manifest_rejects_consumer_identity_mismatch(tmp_path: Path) -> None:
    published_identity = _futures_feature_identity()
    published = _publish_futures_bars(tmp_path / "store", published_identity)

    with pytest.raises(DatasetResolutionError, match="differs from consumer expectation"):
        resolve_dataset(
            published.path,
            expected_futures_feature_identity=_futures_feature_identity("9"),
        )


def test_raw_futures_event_manifest_identity_stays_independent_of_feature_identity(
    tmp_path: Path,
) -> None:
    raw_first = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "raw-store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    _publish_futures_bars(tmp_path / "derived-store", _futures_feature_identity())
    raw_second = publish_futures_trade_dataset(
        _trade_table(),
        tmp_path / "raw-store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )

    raw_manifest = json.loads((raw_first.path / "_manifest.json").read_text(encoding="utf-8"))
    assert raw_first.identity == raw_second.identity
    assert raw_manifest == json.loads(
        (raw_second.path / "_manifest.json").read_text(encoding="utf-8")
    )
    assert not set(_futures_feature_identity().to_metadata()).intersection(raw_manifest)


def test_raw_futures_bar_manifest_and_api_are_feature_identity_free(tmp_path: Path) -> None:
    raw_first = _publish_raw_futures_bars(tmp_path / "raw-bars")
    derived = _publish_futures_bars(tmp_path / "derived-bars", _futures_feature_identity())
    raw_second = _publish_raw_futures_bars(tmp_path / "raw-bars")

    raw_manifest = json.loads((raw_first.path / "_manifest.json").read_text(encoding="utf-8"))
    assert raw_first.identity == raw_second.identity
    assert not set(_futures_feature_identity().to_metadata()).intersection(raw_manifest)
    assert set(_futures_feature_identity().to_metadata()).issubset(
        json.loads((derived.path / "_manifest.json").read_text(encoding="utf-8"))
    )
    assert (
        "futures_feature_identity" not in inspect.signature(publish_futures_bar_dataset).parameters
    )


def test_futures_publication_collapses_exact_duplicate_event_rows(tmp_path: Path) -> None:
    table = pa.concat_tables([_trade_table(), _trade_table()])
    published = publish_futures_trade_dataset(
        table,
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )

    assert published.row_count == 1


def test_futures_publisher_rejects_conflicting_event_index(tmp_path: Path) -> None:
    table = pa.concat_tables([_trade_table(), _trade_table()])
    table = table.set_column(
        FUTURES_TRADE_SCHEMA.get_field_index("price_ticks"),
        FUTURES_TRADE_SCHEMA.field("price_ticks"),
        pa.array([4, 5], type=pa.int64()),
    )

    with pytest.raises(ValueError, match="duplicate.*event_index"):
        publish_futures_trade_dataset(
            table,
            tmp_path / "store",
            instrument_master=_instrument_master(),
            instrument_id="CME.ESZ6",
            source_id="fixture",
            raw_source_sha256=RAW_SOURCE_SHA256,
            request_sha256=REQUEST_SHA256,
            source_version=SOURCE_VERSION,
        )


def test_futures_publisher_rejects_table_venue_outside_master(tmp_path: Path) -> None:
    wrong_venue = _trade_table().set_column(
        FUTURES_TRADE_SCHEMA.get_field_index("venue"),
        FUTURES_TRADE_SCHEMA.field("venue"),
        pa.array(["NYMEX"]),
    )

    with pytest.raises(ValueError, match="venue must be 'CME'"):
        publish_futures_trade_dataset(
            wrong_venue,
            tmp_path / "store",
            instrument_master=_instrument_master(),
            instrument_id="CME.ESZ6",
            source_id="fixture",
            raw_source_sha256=RAW_SOURCE_SHA256,
            request_sha256=REQUEST_SHA256,
            source_version=SOURCE_VERSION,
        )


def test_futures_publisher_rejects_unverifiable_source_identity(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="raw_source_sha256.*SHA-256"):
        publish_futures_trade_dataset(
            _trade_table(),
            tmp_path / "store",
            instrument_master=_instrument_master(),
            instrument_id="CME.ESZ6",
            source_id="fixture",
            raw_source_sha256="not-a-hash",
            request_sha256=REQUEST_SHA256,
            source_version=SOURCE_VERSION,
        )


def test_futures_publisher_fails_closed_when_invalid_target_wins_publish_race(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import market_data.partitioned_bars as partitioned_bars

    real_publish = partitioned_bars.publish_staged_directory_noreplace

    def create_invalid_target_then_publish(source: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "_manifest.json").write_text("{}", encoding="utf-8")
        real_publish(source, destination)

    monkeypatch.setattr(
        partitioned_bars,
        "publish_staged_directory_noreplace",
        create_invalid_target_then_publish,
    )

    with pytest.raises(ValueError, match="manifest"):
        publish_futures_trade_dataset(
            _trade_table(),
            tmp_path / "store",
            instrument_master=_instrument_master(),
            instrument_id="CME.ESZ6",
            source_id="fixture",
            raw_source_sha256=RAW_SOURCE_SHA256,
            request_sha256=REQUEST_SHA256,
            source_version=SOURCE_VERSION,
        )


def test_futures_event_query_orders_by_availability_and_prunes_utc_dates(
    tmp_path: Path,
) -> None:
    table = pa.concat_tables([_trade_table(), _trade_table()])
    table = table.set_column(
        FUTURES_TRADE_SCHEMA.get_field_index("available_at"),
        FUTURES_TRADE_SCHEMA.field("available_at"),
        pa.array([AVAILABLE_AT, RECEIVED_AT], type=pa.timestamp("ns", tz="UTC")),
    )
    table = table.set_column(
        FUTURES_TRADE_SCHEMA.get_field_index("source_sequence"),
        FUTURES_TRADE_SCHEMA.field("source_sequence"),
        pa.array([1, 1], type=pa.int64()),
    )
    table = table.set_column(
        FUTURES_TRADE_SCHEMA.get_field_index("event_index"),
        FUTURES_TRADE_SCHEMA.field("event_index"),
        pa.array([1, 0], type=pa.int64()),
    )
    published = publish_futures_trade_dataset(
        table,
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
    )
    resolved = resolve_dataset(published.path)
    con = duckdb.connect()
    try:
        ordered = dataset_sql.futures_event_tape_sql(con, resolved)
        outside = dataset_sql.futures_event_tape_sql(
            con, resolved, start_date="2026-01-03", end_date="2026-01-03"
        )
    finally:
        con.close()

    assert ordered.column("event_index").to_pylist() == [0, 1]
    assert outside.num_rows == 0
    assert outside.schema.equals(FUTURES_TRADE_SCHEMA)


def test_session_coverage_receipt_roundtrips_with_unknown_provenance(tmp_path: Path) -> None:
    receipt = SessionCoverageReceipt(
        requested_start_date="2026-01-02",
        requested_end_date_exclusive="2026-01-03",
        calendar_id="CME.US_INDEX.v1",
        calendar_revision_sha256="e" * 64,
        source_scope="fixture:ES:completed-bars",
        session_status=(("2026-01-02", "observed"),),
    )
    published = _publish_raw_futures_bars(tmp_path, session_coverage=receipt)
    resolved = resolve_dataset(published.path)

    assert resolved.identity == published.identity
    assert resolved.session_coverage == receipt
    assert resolved.session_coverage.provenance == "unknown"


def test_session_coverage_receipt_rejects_gaps_and_forged_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="observed or gap"):
        SessionCoverageReceipt(
            requested_start_date="2026-01-02",
            requested_end_date_exclusive="2026-01-03",
            calendar_id="CME.US_INDEX.v1",
            calendar_revision_sha256="e" * 64,
            source_scope="fixture:ES:completed-bars",
            session_status=(("2026-01-02", "complete"),),
        )
    with pytest.raises(ValueError, match="must remain unknown"):
        SessionCoverageReceipt(
            requested_start_date="2026-01-02",
            requested_end_date_exclusive="2026-01-03",
            calendar_id="CME.US_INDEX.v1",
            calendar_revision_sha256="e" * 64,
            source_scope="fixture:ES:completed-bars",
            session_status=(("2026-01-02", "observed"),),
            provenance="verified_contiguous",
        )
    receipt = SessionCoverageReceipt(
        requested_start_date="2026-01-02",
        requested_end_date_exclusive="2026-01-03",
        calendar_id="CME.US_INDEX.v1",
        calendar_revision_sha256="e" * 64,
        source_scope="fixture:ES:completed-bars",
        session_status=(("2026-01-02", "gap"),),
    )
    published = _publish_raw_futures_bars(tmp_path, session_coverage=receipt)
    manifest_path = published.path / "_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["session_coverage"]["provenance"] = "authenticated"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")

    with pytest.raises(DatasetResolutionError, match="does not name"):
        resolve_dataset(published.path)


def test_futures_roll_ledger_publisher_binds_per_session_rows(tmp_path: Path) -> None:
    table = pa.Table.from_pylist(
        [
            {
                "event_time": EVENT_TIME,
                "available_at": AVAILABLE_AT,
                "event_index": 0,
                "instrument_id": "CME.ESZ6",
                "venue": "CME",
                "source_id": "fixture",
                "schema_id": "futures-roll-ledger-v1",
                "session_date": "2026-01-02",
                "source_scope": "fixture:ES:roll-ledger",
                "coverage_status": "observed",
                "source_record_sha256": "f" * 64,
            }
        ],
        schema=FUTURES_ROLL_LEDGER_SCHEMA,
    )
    published = publish_futures_roll_ledger_dataset(
        table,
        tmp_path / "store",
        instrument_master=_instrument_master(),
        instrument_id="CME.ESZ6",
        source_id="fixture",
        raw_source_sha256=RAW_SOURCE_SHA256,
        request_sha256=REQUEST_SHA256,
        source_version=SOURCE_VERSION,
        requested_start_date="2026-01-02",
        requested_end_date_exclusive="2026-01-03",
        calendar_id="CME.US_INDEX.v1",
        calendar_revision_sha256="e" * 64,
        expected_session_dates=("2026-01-02",),
    )
    resolved = resolve_dataset(published.path)
    verify_dataset(resolved)

    assert resolved.event_kind == "futures_roll_ledger"
    assert resolved.session_coverage is not None
    assert resolved.session_coverage.session_status == (("2026-01-02", "observed"),)
    assert resolved.session_coverage.provenance == "unknown"


def test_futures_roll_ledger_publisher_rejects_missing_session(tmp_path: Path) -> None:
    table = pa.Table.from_pylist(
        [
            {
                "event_time": EVENT_TIME,
                "available_at": AVAILABLE_AT,
                "event_index": 0,
                "instrument_id": "CME.ESZ6",
                "venue": "CME",
                "source_id": "fixture",
                "schema_id": "futures-roll-ledger-v1",
                "session_date": "2026-01-02",
                "source_scope": "fixture:ES:roll-ledger",
                "coverage_status": "observed",
                "source_record_sha256": "f" * 64,
            }
        ],
        schema=FUTURES_ROLL_LEDGER_SCHEMA,
    )
    with pytest.raises(ValueError, match="every expected session"):
        publish_futures_roll_ledger_dataset(
            table,
            tmp_path / "store",
            instrument_master=_instrument_master(),
            instrument_id="CME.ESZ6",
            source_id="fixture",
            raw_source_sha256=RAW_SOURCE_SHA256,
            request_sha256=REQUEST_SHA256,
            source_version=SOURCE_VERSION,
            requested_start_date="2026-01-02",
            requested_end_date_exclusive="2026-01-05",
            calendar_id="CME.US_INDEX.v1",
            calendar_revision_sha256="e" * 64,
            expected_session_dates=("2026-01-02", "2026-01-05"),
        )


def test_futures_roll_ledger_rejects_availability_before_event_time() -> None:
    table = pa.Table.from_pylist(
        [
            {
                "event_time": AVAILABLE_AT,
                "available_at": EVENT_TIME,
                "event_index": 0,
                "instrument_id": "CME.ESZ6",
                "venue": "CME",
                "source_id": "fixture",
                "schema_id": "futures-roll-ledger-v1",
                "session_date": "2026-01-02",
                "source_scope": "fixture:ES:roll-ledger",
                "coverage_status": "observed",
                "source_record_sha256": "f" * 64,
            }
        ],
        schema=FUTURES_ROLL_LEDGER_SCHEMA,
    )
    assert "available_at precedes event_time" in [
        problem.reason for problem in validate_futures_roll_ledger(table)
    ]
