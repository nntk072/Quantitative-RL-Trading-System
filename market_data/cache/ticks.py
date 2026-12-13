"""Semantic identity and storage for executable tick-book caches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from market_data.cache.identity import market_data_cache_id
from market_data.cache.storage import (
    load_parquet_cache,
    parquet_cache_is_complete,
    parquet_cache_manifest_path,
    write_parquet_cache,
)

TICK_CACHE_MANIFEST_SCHEMA_VERSION = 1
TICK_CACHE_TRANSFORM_ID = "mt5-tick-csv-to-book-v2-clock-model"


def tick_cache_manifest_path(cache_path: str | Path) -> Path:
    """Return the completion manifest path associated with a tick parquet.

    Args:
        cache_path: Path of the tick parquet file.

    Returns:
        The manifest path, ``<cache_path>.manifest.json``.
    """
    return parquet_cache_manifest_path(cache_path)


def build_tick_cache_identity(
    *,
    source_path: str | Path,
    source_sha256: str,
    timezone: str,
    source_clock_model: str | None = None,
    session_start: str | None,
    session_end: str | None,
    price_grid_identity: str,
    cache_version: str,
    start_inclusive: str | None = None,
    end_inclusive: str | None = None,
) -> dict[str, Any]:
    """Identify source bytes and every setting that changes a TickBook.

    The returned ``cache_id`` hashes all inputs, so a change to any argument yields a different
    cache identity.

    Args:
        source_path: Tick source file; stored as its resolved absolute path.
        source_sha256: Content hash of the source file.
        timezone: Timezone label used to interpret source timestamps.
        source_clock_model: Optional source-wall-clock interpretation model.
        session_start: Session start label applied when building the book, or ``None``.
        session_end: Session end label applied when building the book, or ``None``.
        price_grid_identity: Identity of the price grid applied to quotes.
        cache_version: Cache version tag.
        start_inclusive: Optional first local calendar date included in the cache.
        end_inclusive: Optional last local calendar date included in the cache.

    Returns:
        Mapping with ``schema_version``, ``transform``, ``cache_id`` and the ``inputs`` that were
        hashed into the id.
    """
    resolved_source_path = str(Path(source_path).resolve())
    inputs = {
        "source_path": resolved_source_path,
        "source_sha256": source_sha256,
        "timezone": timezone,
        "source_clock_model": source_clock_model,
        "session_start": session_start,
        "session_end": session_end,
        "price_grid_identity": price_grid_identity,
        "cache_version": cache_version,
        "start_inclusive": start_inclusive,
        "end_inclusive": end_inclusive,
    }
    return {
        "schema_version": TICK_CACHE_MANIFEST_SCHEMA_VERSION,
        "transform": TICK_CACHE_TRANSFORM_ID,
        "cache_id": market_data_cache_id(
            dataset_id=resolved_source_path,
            transform=TICK_CACHE_TRANSFORM_ID,
            config=inputs,
            schema_version=TICK_CACHE_MANIFEST_SCHEMA_VERSION,
        ),
        "inputs": inputs,
    }


def tick_cache_is_complete(cache_path: str | Path) -> bool:
    """Check that a tick parquet has its semantic completion manifest.

    Args:
        cache_path: Path of the tick parquet file.

    Returns:
        ``True`` when the parquet matches its manifest and the manifest identity carries the
        current tick-cache schema version and transform id; ``False`` otherwise.
    """
    if not parquet_cache_is_complete(cache_path):
        return False
    manifest = json.loads(tick_cache_manifest_path(cache_path).read_text(encoding="utf-8"))
    return bool(
        manifest["identity"].get("schema_version") == TICK_CACHE_MANIFEST_SCHEMA_VERSION
        and manifest["identity"].get("transform") == TICK_CACHE_TRANSFORM_ID
    )


def load_tick_cache(
    cache_path: str | Path, expected_identity: dict[str, Any]
) -> pd.DataFrame | None:
    """Load a tick cache only when its semantic identity and timestamp order match.

    Args:
        cache_path: Path of the tick parquet file.
        expected_identity: Identity mapping the stored manifest must equal exactly.

    Returns:
        The cached frame, or ``None`` when the cache is missing, incomplete, has a different
        identity, or ``ts_ns`` is not non-decreasing.
    """
    return load_parquet_cache(
        cache_path,
        expected_identity,
        ordered_column="ts_ns",
    )


def write_tick_cache(
    cache_path: str | Path,
    frame: pd.DataFrame,
    identity: dict[str, Any],
) -> Path:
    """Atomically publish tick arrays and their semantic completion manifest.

    Args:
        cache_path: Destination parquet path.
        frame: Tick frame with ``ts_ns``, ``bid`` and ``ask`` columns. The index is not stored.
        identity: Identity mapping recorded in the manifest.

    Returns:
        The parquet path that was written.

    Raises:
        ValueError: If ``frame`` lacks ``ts_ns``, ``bid`` or ``ask``, or is empty.
    """
    required_columns = {"ts_ns", "bid", "ask"}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"tick cache frame is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("cannot publish an empty tick cache")
    return write_parquet_cache(
        cache_path,
        frame,
        identity,
        index=False,
        ordered_column="ts_ns",
    )
