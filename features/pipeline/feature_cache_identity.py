"""Feature-cache identity and path construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from configuration.paths import repository_root
from features.contracts import FeatureAssetClass
from features.input_view import FuturesFeatureIdentity

# Increment when feature output or cache-key semantics change. A bump alone is insufficient:
# cache identity also includes the content hash from feature_cache_content_hash.
FEATURE_CACHE_VERSION = "v59-promoted-expression-bindings"


def feature_cache_content_hash(
    cfg: DictConfig | None,
    primary: pd.DataFrame,
    train_mask: pd.Series | None = None,
    secondary: pd.DataFrame | None = None,
    normalization_mode: str = "legacy_masked_window",
    timeframe_bars: dict[str, pd.DataFrame] | None = None,
    secondary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    futures_identity: FuturesFeatureIdentity | None = None,
    asset_class: FeatureAssetClass = "non_futures",
    timeframe_available_at: dict[str, pd.Series] | None = None,
    timeframe_source_complete: dict[str, pd.Series] | None = None,
) -> str:
    """Stable short hash for feature-cache invalidation.

    Inputs: ``FEATURE_CACHE_VERSION``, resolved ``cfg.features`` (plus tz keys
    that affect PD/session), both instruments' full indexes and OHLCV/spread
    values, and the full ``train_mask``.

    Args:
        cfg: Run configuration, or ``None``; the feature, IFVG, cost point size, timezone, and
            session
            settings are hashed, plus the session-schedule file content.
        primary: Primary-instrument bars; the index and the price, volume, spread, and activity
            columns are hashed.
        train_mask: Boolean fit mask, hashed in full, or ``None``.
        secondary: Secondary-instrument bars hashed like ``primary``, or ``None``.
        normalization_mode: Normalization fit mode. The default legacy mode adds nothing to the
            hash, which keeps legacy cache identities unchanged.
        timeframe_bars: Optional per-timeframe primary bars, hashed row by row.
        secondary_timeframe_bars: Optional per-timeframe secondary bars, hashed row by row.
        futures_identity: Optional contract mapping, calendar revision, roll rule, and ledger identity.
        asset_class: Source asset class; futures inputs require ``futures_identity``.
        timeframe_available_at: Optional per-timeframe source availability, hashed row by row.
        timeframe_source_complete: Optional per-timeframe source completeness, hashed row by row.

    Returns:
        The first 16 hex characters of a SHA-256 digest.
    """
    if asset_class not in ("non_futures", "futures"):
        raise ValueError("asset_class must be 'non_futures' or 'futures'")
    configured_asset_class = (
        str(OmegaConf.select(cfg, "data.asset_class", default="non_futures"))
        if cfg is not None
        else asset_class
    )
    if configured_asset_class not in ("non_futures", "futures"):
        raise ValueError("data.asset_class must be 'non_futures' or 'futures'")
    if configured_asset_class != asset_class:
        raise ValueError("asset_class must match data.asset_class")
    if asset_class == "futures" and futures_identity is None:
        raise ValueError("futures feature-cache identity requires futures_identity")
    if asset_class != "futures" and futures_identity is not None:
        raise ValueError("futures_identity requires asset_class='futures'")

    from features.pipeline.feature_registry import (
        code_identity,  # lazy: the registry imports feature modules
    )

    h = hashlib.sha256()
    h.update(FEATURE_CACHE_VERSION.encode())
    if asset_class == "futures":
        h.update(b"asset-class:futures")
    if futures_identity is not None:
        h.update(b"futures-feature-identity:")
        h.update(futures_identity.content_sha256.encode())
    # Declared family implementations plus every build-path module (features.source_identity):
    # a code-only change, declared or not, rebuilds the cache.
    h.update(code_identity().encode())
    # Retain legacy cache identities for existing experiments. A frozen-fold
    # fit must never consume a cache produced with legacy rolling statistics.
    if normalization_mode != "legacy_masked_window":
        h.update(f"normalization:{normalization_mode}".encode())
    if cfg is not None:
        payload: dict[str, Any] = {}
        if hasattr(cfg, "features"):
            feature_payload = OmegaConf.to_container(cfg.features, resolve=True)
            if isinstance(feature_payload, dict) and not feature_payload.get("expressions"):
                feature_payload.pop("live_source", None)
            # False is the historical behavior, so keep its existing cache
            # identity. The opt-in treatment remains part of the hash.
            if (
                isinstance(feature_payload, dict)
                and feature_payload.get("normalize_d1_technical_on_source") is False
            ):
                feature_payload.pop("normalize_d1_technical_on_source")
            payload["features"] = feature_payload
        if configured_asset_class == "futures":
            payload["data.asset_class"] = configured_asset_class
        if hasattr(cfg, "strategy") and hasattr(cfg.strategy, "ifvg"):
            ifvg_payload = OmegaConf.to_container(cfg.strategy.ifvg, resolve=True)
            if isinstance(ifvg_payload, dict):
                payload["strategy.ifvg"] = ifvg_payload
        cost_point_size = OmegaConf.select(cfg, "costs.point_size", default=None)
        if cost_point_size is not None:
            payload["costs.point_size"] = float(cost_point_size)
        for path in (
            "data.tz",
            "data.timestamp_clock",
            "data.session_schedule_file",
            "session.tz",
            "session.start",
            "session.end",
            "strategy.session.timezone",
        ):
            node: Any = cfg
            ok = True
            for part in path.split("."):
                if not hasattr(node, part):
                    ok = False
                    break
                node = getattr(node, part)
            if ok:
                payload[path] = str(node)
        h.update(json.dumps(payload, sort_keys=True, default=str).encode())
        schedule_value = OmegaConf.select(cfg, "data.session_schedule_file")
        if schedule_value:
            schedule_path = Path(str(schedule_value)).expanduser()
            if not schedule_path.is_absolute():
                schedule_path = repository_root(__file__) / schedule_path
            if schedule_path.is_file():
                h.update(hashlib.sha256(schedule_path.read_bytes()).digest())
            else:
                h.update(b"missing-session-schedule")
    h.update(str(len(primary)).encode())
    if len(primary) > 0:
        primary_index_ns = (
            pd.DatetimeIndex(primary.index).to_numpy(dtype="datetime64[ns]").view(np.int64)
        )
        h.update(np.ascontiguousarray(primary_index_ns).tobytes())
        # SMT and optional per-timeframe SMT use the secondary bars. Hash both
        # inputs so a corrected/missing/re-timestamped US500 bar invalidates cache.
    for label, frame in (("primary", primary), ("secondary", secondary)):
        if frame is None:
            h.update(f"{label}:none".encode())
            continue
        h.update(label.encode())
        h.update(str(len(frame)).encode())
        if len(frame) > 0:
            frame_index_ns = (
                pd.DatetimeIndex(frame.index).to_numpy(dtype="datetime64[ns]").view(np.int64)
            )
            h.update(np.ascontiguousarray(frame_index_ns).tobytes())
        for column in (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "tickvol",
            "spread",
            "tick_count",
            "activity",
        ):
            if column in frame:
                values = frame[column].to_numpy(dtype=np.float64, copy=False)
                h.update(column.encode())
                h.update(np.ascontiguousarray(values).tobytes())
    for label, frames in (
        ("primary_timeframe", timeframe_bars),
        ("secondary_timeframe", secondary_timeframe_bars),
    ):
        if frames is None:
            h.update(f"{label}:none".encode())
            continue
        for timeframe, frame in sorted(frames.items()):
            h.update(f"{label}:{timeframe}".encode())
            h.update(
                pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype=np.uint64).tobytes()
            )
    for label, series_by_timeframe in (
        ("timeframe_available_at", timeframe_available_at),
        ("timeframe_source_complete", timeframe_source_complete),
    ):
        if series_by_timeframe is None:
            h.update(f"{label}:none".encode())
            continue
        for timeframe, series in sorted(series_by_timeframe.items()):
            h.update(f"{label}:{timeframe}:{series.dtype}".encode())
            h.update(
                pd.util.hash_pandas_object(series, index=True).to_numpy(dtype=np.uint64).tobytes()
            )
    if train_mask is not None:
        mask_arr = np.ascontiguousarray(np.asarray(train_mask, dtype=bool))
        h.update(str(int(mask_arr.sum())).encode())
        h.update(mask_arr.tobytes())
    return h.hexdigest()[:16]


def feature_matrix_logical_hash(frame: pd.DataFrame) -> str:
    """Digest of the matrix content: index, column names and order, dtypes and values.

    This is the logical content hash. It does not depend on the storage identity (code identity,
    configuration, cache version or path), so two builds with equal content share it even when their
    storage keys differ. NaN and negative zero are canonicalized, so equal values hash equally.

    Args:
        frame: Feature matrix to digest.

    Returns:
        Hex sha256 digest.
    """
    h = hashlib.sha256()
    h.update(str(len(frame)).encode())
    if isinstance(frame.index, pd.DatetimeIndex):
        index_ns = pd.DatetimeIndex(frame.index).to_numpy(dtype="datetime64[ns]").view(np.int64)
        h.update(b"index:datetime64[ns]")
        h.update(np.ascontiguousarray(index_ns).tobytes())
    else:
        h.update(f"index:{frame.index.dtype}".encode())
        h.update(pd.util.hash_pandas_object(frame.index, index=False).to_numpy().tobytes())
    h.update("\0".join(str(column) for column in frame.columns).encode())
    for column in frame.columns:
        raw = frame[column].to_numpy(dtype=np.float64, copy=True)
        values = np.where(np.isnan(raw), np.nan, raw + 0.0)
        h.update(f"{column}:{frame[column].dtype}".encode())
        h.update(np.ascontiguousarray(values).tobytes())
    return h.hexdigest()


def table_logical_hash(frame: pd.DataFrame) -> str:
    """Digest of a row table: its length, index, column names and order, dtypes and values.

    The sweep audit sidecar is a row table with its own length and mixed column types, so it cannot be
    digested as a float matrix. Each column keeps its own dtype and its values are digested with
    ``pandas.util.hash_pandas_object``. Float values are canonicalized as in
    :func:`feature_matrix_logical_hash`, so negative zero hashes as zero.

    Args:
        frame: Row table to digest.

    Returns:
        Hex sha256 digest.
    """
    h = hashlib.sha256()
    h.update(f"rows:{len(frame)}".encode())
    h.update(f"index:{frame.index.dtype}".encode())
    h.update(pd.util.hash_pandas_object(frame.index, index=False).to_numpy().tobytes())
    h.update("\0".join(str(column) for column in frame.columns).encode())
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_float_dtype(series.dtype):
            series = series + 0.0
        h.update(f"{column}:{series.dtype}".encode())
        h.update(pd.util.hash_pandas_object(series, index=False).to_numpy().tobytes())
    return h.hexdigest()


def feature_cache_logical_path(cache_path: Path | str) -> Path:
    """Return the sidecar path that records the logical content hash of a cached matrix.

    Args:
        cache_path: Cached feature parquet path.

    Returns:
        Path of the ``.logical`` sidecar beside it.
    """
    path = Path(cache_path)
    return path.with_name(path.name + ".logical")


def feature_cache_path(
    cache_dir: Path | str,
    symbol: str,
    cfg: DictConfig | None,
    primary: pd.DataFrame,
    train_mask: pd.Series | None = None,
    secondary: pd.DataFrame | None = None,
    normalization_mode: str = "legacy_masked_window",
    timeframe_bars: dict[str, pd.DataFrame] | None = None,
    secondary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    futures_identity: FuturesFeatureIdentity | None = None,
    asset_class: FeatureAssetClass = "non_futures",
    timeframe_available_at: dict[str, pd.Series] | None = None,
    timeframe_source_complete: dict[str, pd.Series] | None = None,
) -> Path:
    """Build ``{symbol}_features_{version}_{hash}.parquet`` under ``cache_dir``.

    The path embeds both the feature version and the content hash from
    :func:`feature_cache_content_hash`, so a version bump alone is not what keeps caches distinct.

    Args:
        cache_dir: Directory that holds feature caches.
        symbol: Instrument symbol embedded in the file name.
        cfg: Run configuration, hashed as in :func:`feature_cache_content_hash`.
        primary: Primary-instrument bars, hashed.
        train_mask: Boolean fit mask, hashed, or ``None``.
        secondary: Secondary-instrument bars, hashed, or ``None``.
        normalization_mode: Normalization fit mode, hashed.
        timeframe_bars: Optional per-timeframe primary bars, hashed.
        secondary_timeframe_bars: Optional per-timeframe secondary bars, hashed.
        futures_identity: Optional contract mapping, calendar revision, roll rule, and ledger identity.
        asset_class: Source asset class; futures inputs require ``futures_identity``.
        timeframe_available_at: Optional per-timeframe source availability, hashed row by row.
        timeframe_source_complete: Optional per-timeframe source completeness, hashed row by row.

    Returns:
        The cache path. No file is created or read.
    """
    digest = feature_cache_content_hash(
        cfg,
        primary,
        train_mask=train_mask,
        secondary=secondary,
        normalization_mode=normalization_mode,
        timeframe_bars=timeframe_bars,
        secondary_timeframe_bars=secondary_timeframe_bars,
        futures_identity=futures_identity,
        asset_class=asset_class,
        timeframe_available_at=timeframe_available_at,
        timeframe_source_complete=timeframe_source_complete,
    )
    return Path(cache_dir) / f"{symbol}_features_{FEATURE_CACHE_VERSION}_{digest}.parquet"
