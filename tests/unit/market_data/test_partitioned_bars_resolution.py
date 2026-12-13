"""Manifest resolution, partition verification and rebuild of published bar datasets (DATA-QUERY)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from market_data import dataset_views as dv
from market_data import partitioned_bars as pb
from market_data.arrow_schemas import BAR_SCHEMA

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data" / "examples" / "US100.cash_M1_202412300105_202501020334.csv"
INSTRUMENT = "US100.cash"
M1_NS = 60 * 1_000_000_000


def _publish(store: Path) -> pb.PublishedDataset:
    return pb.publish_bars_dataset(EXAMPLE, store, instrument_id=INSTRUMENT, timeframe="M1")


def _craft(store: Path, manifest: dict[str, Any]) -> Path:
    """Write a manifest under its own SHA-256 name, as a publisher would."""
    text = json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    identity = hashlib.sha256(text.encode("utf-8")).hexdigest()
    root = store / identity
    root.mkdir(parents=True)
    (root / pb.MANIFEST_NAME).write_text(text, encoding="utf-8")
    return root


def _base_manifest(**overrides: Any) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "layout": pb.LAYOUT_VERSION,
        "schema_version": "market-event.v1",
        "source_sha256": "0" * 64,
        "source_id": "mt5-export",
        "instrument_id": INSTRUMENT,
        "event_kind": "bar",
        "row_count": 0,
        "partitions": [],
    }
    manifest.update(overrides)
    return manifest


def _touch(root: Path, rel: str, content: bytes = b"") -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(content)


def _one_row_table(time_ns: int, close: float = 1.5) -> pa.Table:
    return pa.table(
        {
            "event_time": pa.array([time_ns], type=pa.timestamp("ns", tz="UTC")),
            "close_time": pa.array([time_ns + M1_NS], type=pa.timestamp("ns", tz="UTC")),
            "available_at": pa.array([time_ns + M1_NS], type=pa.timestamp("ns", tz="UTC")),
            "source_sequence": pa.array([0], type=pa.int64()),
            "instrument_id": pa.array([INSTRUMENT]),
            "source_id": pa.array(["mt5-export"]),
            "schema_id": pa.array(["market-event.v1"]),
            "open": pa.array([1.0], type=pa.float64()),
            "high": pa.array([2.0], type=pa.float64()),
            "low": pa.array([0.5], type=pa.float64()),
            "close": pa.array([close], type=pa.float64()),
            "volume": pa.array([10.0], type=pa.float64()),
        },
        schema=BAR_SCHEMA,
    )


def test_resolve_and_verify_accept_an_intact_dataset(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    dataset = pb.resolve_dataset(published.path)
    pb.verify_dataset(dataset)
    assert dataset.identity == published.identity
    assert dataset.row_count == published.row_count == 2880
    assert [part.date for part in dataset.partitions] == sorted(p.date for p in dataset.partitions)


def test_tampered_manifest_fails_identity_check(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    manifest = published.path / pb.MANIFEST_NAME
    manifest.write_bytes(manifest.read_bytes().replace(b'"row_count":2880', b'"row_count":2881'))
    with pytest.raises(pb.DatasetResolutionError, match="does not name"):
        pb.resolve_dataset(published.path)


def test_missing_manifest_partition_is_rejected(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    victim = sorted(published.path.rglob("*.parquet"))[0]
    victim.unlink()
    with pytest.raises(pb.DatasetResolutionError, match="missing"):
        pb.resolve_dataset(published.path)


def test_corrupted_partition_bytes_fail_verification(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    victim = sorted(published.path.rglob("*.parquet"))[0]
    victim.write_bytes(b"not a parquet file")
    dataset = pb.resolve_dataset(published.path)
    with pytest.raises(pb.DatasetResolutionError, match="unreadable"):
        pb.verify_dataset(dataset)


def test_content_change_with_same_schema_and_rows_fails_hash_check(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    victim = sorted(published.path.rglob("*.parquet"))[0]
    table = pq.read_table(victim)
    closes = table.column("close").to_pylist()
    closes[0] = closes[0] + 0.25
    columns = [
        pa.array(closes, type=pa.float64()) if name == "close" else table.column(name)
        for name in table.column_names
    ]
    altered = pa.Table.from_arrays(columns, schema=table.schema)
    pq.write_table(altered, victim)
    with pytest.raises(pb.DatasetResolutionError, match="content hash mismatch"):
        pb.verify_dataset(pb.resolve_dataset(published.path))


def test_partition_with_wrong_row_count_fails_verification(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    victim = sorted(published.path.rglob("*.parquet"))[0]
    pq.write_table(pq.read_table(victim).slice(0, 10), victim)
    with pytest.raises(pb.DatasetResolutionError, match="row count changed"):
        pb.verify_dataset(pb.resolve_dataset(published.path))


def test_partition_path_outside_manifest_layout_is_rejected(tmp_path: Path) -> None:
    root = _craft(
        tmp_path,
        _base_manifest(
            row_count=1,
            partitions=[{"path": "../escape.parquet", "row_count": 1, "content_sha256": "x"}],
        ),
    )
    with pytest.raises(pb.DatasetResolutionError, match="outside the manifest layout"):
        pb.resolve_dataset(root)


def test_unsupported_layout_or_schema_is_rejected(tmp_path: Path) -> None:
    layout_root = _craft(tmp_path / "a", _base_manifest(layout="partitioned-bars.v0"))
    with pytest.raises(pb.DatasetResolutionError, match="unsupported layout"):
        pb.resolve_dataset(layout_root)
    schema_root = _craft(tmp_path / "b", _base_manifest(schema_version="market-event.v9"))
    with pytest.raises(pb.DatasetResolutionError, match="unsupported layout"):
        pb.resolve_dataset(schema_root)


def test_listed_row_count_must_match_manifest_total(tmp_path: Path) -> None:
    rel = f"source=mt5-export/instrument={INSTRUMENT}/event_kind=bar/date=2025-01-06/part-0000.parquet"
    root = _craft(
        tmp_path,
        _base_manifest(
            row_count=5,
            partitions=[{"path": rel, "row_count": 1, "content_sha256": "x"}],
        ),
    )
    _touch(root, rel)
    with pytest.raises(pb.DatasetResolutionError, match="differ from manifest row_count"):
        pb.resolve_dataset(root)


def test_partition_date_must_match_event_time_and_hash(tmp_path: Path) -> None:
    table = _one_row_table(1_735_516_800_000_000_000)  # 2024-12-30 00:00:00 UTC
    rel = f"source=mt5-export/instrument={INSTRUMENT}/event_kind=bar/date=2024-12-31/part-0000.parquet"
    root = _craft(
        tmp_path,
        _base_manifest(
            row_count=1,
            partitions=[
                {
                    "path": rel,
                    "row_count": 1,
                    "content_sha256": pb.partition_content_sha256(table),
                }
            ],
        ),
    )
    (root / rel).parent.mkdir(parents=True)
    pq.write_table(table, root / rel)
    with pytest.raises(pb.DatasetResolutionError, match="outside partition date"):
        pb.verify_dataset(pb.resolve_dataset(root))


def test_event_kind_without_a_verifier_is_rejected(tmp_path: Path) -> None:
    rel = f"source=mt5-export/instrument={INSTRUMENT}/event_kind=trade/date=2024-12-30/part-0000.parquet"
    root = _craft(
        tmp_path,
        _base_manifest(
            event_kind="trade",
            row_count=1,
            partitions=[{"path": rel, "row_count": 1, "content_sha256": "x"}],
        ),
    )
    _touch(root, rel)
    with pytest.raises(pb.DatasetResolutionError, match="no verifier"):
        pb.verify_dataset(pb.resolve_dataset(root))


def test_rerun_refuses_a_corrupted_existing_dataset(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    victim = sorted(published.path.rglob("*.parquet"))[0]
    victim.write_bytes(b"corrupted")
    with pytest.raises(pb.DatasetResolutionError):
        _publish(tmp_path)


def test_rebuild_after_corruption_restores_identical_views(tmp_path: Path) -> None:
    published = _publish(tmp_path)
    reference = dv.coverage_by_day(pb.resolve_dataset(published.path))
    reference_gaps = dv.bar_gaps(pb.resolve_dataset(published.path), timeframe_ns=M1_NS)

    victim = sorted(published.path.rglob("*.parquet"))[0]
    victim.write_bytes(b"corrupted")
    quarantine = tmp_path / "quarantine"
    shutil.move(str(published.path), str(quarantine))
    rebuilt = _publish(tmp_path)
    assert rebuilt.identity == published.identity
    dataset = pb.resolve_dataset(rebuilt.path)
    pb.verify_dataset(dataset)
    assert dv.coverage_by_day(dataset).equals(reference)
    assert dv.bar_gaps(dataset, timeframe_ns=M1_NS).equals(reference_gaps)


def test_chunked_table_hashes_like_its_parquet_round_trip(tmp_path: Path) -> None:
    base_ns = 1_735_516_800_000_000_000
    table = pa.concat_tables([_one_row_table(base_ns + i * M1_NS) for i in range(4)])
    path = tmp_path / "multi.parquet"
    pq.write_table(table, path, row_group_size=2)
    round_trip = pq.read_table(path)
    assert round_trip.column("event_time").num_chunks > 1
    assert pb.partition_content_sha256(round_trip) == pb.partition_content_sha256(table)
