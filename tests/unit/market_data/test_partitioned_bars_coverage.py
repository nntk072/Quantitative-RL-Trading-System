"""Feature-row publish guards, publish rename failure, manifest resolution and instrument verification."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data import partitioned_bars as pb
from market_data.arrow_schemas import FEATURE_ROW_SCHEMA_ID
from market_data.event_schemas import FEATURE_ROW_SCHEMA

FEATURE_NAMES = ["f1", "f2"]
T0 = datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
T1 = datetime(2026, 1, 2, 9, 31, tzinfo=UTC)


def _feature_table() -> pa.Table:
    rows: list[dict[str, object]] = [
        {
            "event_time": event,
            "available_at": event,
            "instrument_id": "US100",
            "feature_set_id": "unit_set",
            "feature_version": "v1",
            "content_hash": f"hash-{index}",
            "schema_id": FEATURE_ROW_SCHEMA_ID,
            "session_eligible": True,
            "values": [1.0 + index, 2.0 + index],
        }
        for index, event in enumerate([T0, T1])
    ]
    return pa.Table.from_pylist(rows, schema=FEATURE_ROW_SCHEMA)


def _publish_features(store: Path) -> pb.PublishedDataset:
    return pb.publish_feature_row_dataset(
        _feature_table(),
        store,
        feature_set_id="unit_set",
        instrument_id="US100",
        feature_names=FEATURE_NAMES,
    )


def _forge_dataset(source: Path, store: Path, mutate: Callable[[dict[str, Any]], None]) -> Path:
    """Copy a published dataset under the identity of a mutated manifest."""
    manifest: dict[str, Any] = json.loads((source / pb.MANIFEST_NAME).read_bytes())
    mutate(manifest)
    raw = json.dumps(manifest, sort_keys=True).encode("utf-8")
    target = store / hashlib.sha256(raw).hexdigest()
    shutil.copytree(source, target)
    (target / pb.MANIFEST_NAME).write_bytes(raw)
    return target


def test_publish_feature_rows_refuses_a_table_that_is_not_feature_row_layout(
    tmp_path: Path,
) -> None:
    wrong = pa.table({"event_time": pa.array([1], type=pa.int64())})

    with pytest.raises(ValueError, match="must use FEATURE_ROW_SCHEMA"):
        pb.publish_feature_row_dataset(
            wrong,
            tmp_path / "store",
            feature_set_id="unit_set",
            instrument_id="US100",
            feature_names=FEATURE_NAMES,
        )


def test_failed_publish_rename_with_no_published_copy_reraises_and_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"

    def refuse_rename(src: str, dst: str) -> None:
        raise OSError("rename refused")

    monkeypatch.setattr(os, "rename", refuse_rename)

    with pytest.raises(OSError, match="rename refused"):
        _publish_features(store)

    assert list(store.iterdir()) == []


def test_published_feature_dataset_resolves_and_verifies(tmp_path: Path) -> None:
    published = _publish_features(tmp_path / "store")

    resolved = pb.resolve_dataset(published.path)

    assert resolved.identity == published.identity
    assert resolved.row_count == 2
    pb.verify_dataset(resolved)


def test_manifest_that_is_not_json_is_refused(tmp_path: Path) -> None:
    raw = b"{not json"
    root = tmp_path / hashlib.sha256(raw).hexdigest()
    root.mkdir()
    (root / pb.MANIFEST_NAME).write_bytes(raw)

    with pytest.raises(pb.DatasetResolutionError, match="manifest is not JSON"):
        pb.resolve_dataset(root)


def test_manifest_listing_the_same_partition_twice_is_refused(tmp_path: Path) -> None:
    published = _publish_features(tmp_path / "store")

    def duplicate_partitions(manifest: dict[str, Any]) -> None:
        manifest["partitions"] = manifest["partitions"] + manifest["partitions"]

    forged = _forge_dataset(published.path, tmp_path / "forged", duplicate_partitions)

    with pytest.raises(pb.DatasetResolutionError, match="duplicate partition paths"):
        pb.resolve_dataset(forged)


def test_verify_refuses_partitions_that_name_another_instrument(tmp_path: Path) -> None:
    published = _publish_features(tmp_path / "store")
    resolved = pb.resolve_dataset(published.path)
    other = dataclasses.replace(resolved, instrument_id="OTHER")

    with pytest.raises(pb.DatasetResolutionError, match="partition instrument mismatch"):
        pb.verify_dataset(other)
