"""Identity and atomic storage for cleaned, session-labeled bar caches."""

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

BAR_CACHE_MANIFEST_SCHEMA_VERSION = 1
BAR_CACHE_TRANSFORM_ID = "bar-cleaning-session-labels-v2"


def bar_cache_path(cache_dir: str | Path, symbol: str, timeframe: str, cache_version: str) -> Path:
    """Build the canonical bar-cache parquet path from its semantic cache version.

    Args:
        cache_dir: Directory that holds bar-cache parquet files.
        symbol: Instrument symbol embedded in the file name.
        timeframe: Bar timeframe label embedded in the file name.
        cache_version: Cache version tag embedded in the file name.

    Returns:
        ``<cache_dir>/<symbol>_<timeframe>_<cache_version>.parquet``. No file is created or checked.
    """
    return Path(cache_dir) / f"{symbol}_{timeframe}_{cache_version}.parquet"


def bar_cache_manifest_path(cache_path: str | Path) -> Path:
    """Return the completion manifest path associated with a bar parquet.

    Args:
        cache_path: Path of the bar parquet file.

    Returns:
        The manifest path, ``<cache_path>.manifest.json``.
    """
    return parquet_cache_manifest_path(cache_path)


def bar_cache_is_complete(cache_path: str | Path) -> bool:
    """Check for a non-empty parquet and structurally valid completion manifest.

    The manifest identity must carry the current bar-cache manifest schema version and transform
    id, and the manifest must record at least one row.

    Args:
        cache_path: Path of the bar parquet file.

    Returns:
        ``True`` only when the parquet matches its manifest and the identity and row-count checks
        pass; ``False`` otherwise.
    """
    if not parquet_cache_is_complete(cache_path):
        return False
    manifest = json.loads(bar_cache_manifest_path(cache_path).read_text(encoding="utf-8"))
    return bool(
        manifest["identity"].get("schema_version") == BAR_CACHE_MANIFEST_SCHEMA_VERSION
        and manifest["identity"].get("transform") == BAR_CACHE_TRANSFORM_ID
        and manifest["row_count"] > 0
    )


def build_bar_cache_identity(
    *,
    dataset_id: str,
    symbol: str,
    timeframe: str,
    source_identity: str,
    timezone: str,
    session_timezone: str,
    source_clock_model: str,
    ny_session_end: str,
    timestamp_convention: str,
    price_grid_identity: str | None,
    start_inclusive: str | None = None,
    end_inclusive: str | None = None,
) -> dict[str, Any]:
    """Describe every source and configuration input that changes cached bars.

    The returned ``cache_id`` hashes all inputs, so a change to any argument yields a different
    cache identity.

    Args:
        dataset_id: Identifier of the source dataset.
        symbol: Instrument symbol.
        timeframe: Bar timeframe label.
        source_identity: Identity of the source bytes the bars were built from.
        timezone: Timezone label used to interpret source timestamps.
        session_timezone: IANA timezone used for session labels.
        source_clock_model: Interpretation of source timestamp wall labels.
        ny_session_end: New York session end label that fixes the session boundary.
        timestamp_convention: Convention the bar timestamps follow (for example open or close).
        price_grid_identity: Identity of the price grid applied to the bars, or ``None`` if none.
        start_inclusive: Optional first local calendar date included in the cache.
        end_inclusive: Optional last local calendar date included in the cache.

    Returns:
        Mapping with ``schema_version``, ``transform``, ``cache_id`` and the ``inputs`` that were
        hashed into the id.
    """
    transform_config = {
        "dataset_id": dataset_id,
        "symbol": symbol,
        "timeframe": timeframe,
        "source_identity": source_identity,
        "timezone": timezone,
        "session_timezone": session_timezone,
        "source_clock_model": source_clock_model,
        "ny_session_end": ny_session_end,
        "timestamp_convention": timestamp_convention,
        "price_grid_identity": price_grid_identity,
        "start_inclusive": start_inclusive,
        "end_inclusive": end_inclusive,
    }
    return {
        "schema_version": BAR_CACHE_MANIFEST_SCHEMA_VERSION,
        "transform": BAR_CACHE_TRANSFORM_ID,
        "cache_id": market_data_cache_id(
            dataset_id=f"{dataset_id}:{symbol}:{timeframe}:{source_identity}",
            transform=BAR_CACHE_TRANSFORM_ID,
            config=transform_config,
            schema_version=BAR_CACHE_MANIFEST_SCHEMA_VERSION,
        ),
        "inputs": transform_config,
    }


def load_bar_cache(
    cache_path: str | Path, expected_identity: dict[str, Any]
) -> pd.DataFrame | None:
    """Load a complete bar cache only when its semantic identity and shape match.

    Args:
        cache_path: Path of the bar parquet file.
        expected_identity: Identity mapping the stored manifest must equal exactly.

    Returns:
        The cached frame, or ``None`` when the cache is missing, incomplete, has a different
        identity, or its index is not strictly increasing and unique.
    """
    return load_parquet_cache(cache_path, expected_identity, unique_order=True)


def write_bar_cache(
    cache_path: str | Path,
    frame: pd.DataFrame,
    identity: dict[str, Any],
) -> Path:
    """Atomically publish a bar parquet cache, then its completion manifest.

    Args:
        cache_path: Destination parquet path.
        frame: Bars to write; the index is stored. A later load rejects the cache unless the index
            is unique and ascending.
        identity: Identity mapping recorded in the manifest.

    Returns:
        The parquet path that was written.

    Raises:
        ValueError: If ``frame`` is empty.
    """
    if frame.empty:
        raise ValueError("cannot publish an empty bar cache")
    return write_parquet_cache(cache_path, frame, identity)
