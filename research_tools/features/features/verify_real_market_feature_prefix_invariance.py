#!/usr/bin/env python3
"""Check real-market feature prefix invariance at frozen train/OOS cutoffs.

Rebuild the feature matrix from configured raw inputs, then rebuild prefixes
ending at selected timestamps. Native timeframe inputs can be enabled to match
the training pipeline. If future bars affect any earlier feature, the prefix
and full matrices diverge before that cutoff.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
import time
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from research_tools.features.features.build_feature_configuration_inventory import (
    load_profile_config,
)

from configuration import apply_overrides, load_config
from configuration.paths import repository_root
from features import (
    FEATURE_CACHE_VERSION,
    build_features,
    feature_cache_content_hash,
)
from market_data.loading.bars import load_bars
from market_data.loading.market_data_ingestion import run_pipeline
from market_data.splits.definitions import (
    get_split_config,
    get_train_start_config,
    make_train_mask,
)
from market_data.transforms.cleaning import clean
from market_data.transforms.price_grid import configured_price_grid_increment, quantize_bar_prices
from market_data.transforms.sessions import add_session_id, add_session_labels
from training.configuration.strategy_overlays import merge_strategy_config
from training.configuration.variant_resolution import resolve_variant

ROOT = repository_root(__file__)
DEFAULT_VARIANT_FILE = ROOT / "config" / "experiment_runs" / "variant_list.txt"
DEFAULT_CUTOFFS = (
    "2025-12-15 12:37:00",
    "2026-03-09 12:37:00",
    "2026-06-15 12:37:00",
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``.

    Args:
        path: File to hash; read in 8 MiB chunks so memory stays bounded.

    Returns:
        Lowercase SHA-256 hex digest of the file bytes.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


AUDIT_SCRIPT_SHA256 = sha256_file(Path(__file__).resolve())


def resolve_inclusive_max_timestamp(value: str, index: pd.Index, timezone: str) -> pd.Timestamp:
    """Validate and resolve an inclusive max timestamp in the source timezone.

    Args:
        value: Timezone-aware timestamp text for the inclusive upper bound.
        index: Ordered source timestamps. Naive indexes are localized to ``timezone``; aware indexes
            are converted to it.
        timezone: IANA timezone name of the source clock used to interpret the bound.

    Returns:
        The cutoff converted to ``timezone``. It lies in the half-open source range from the first
        to the last source timestamp.

    Raises:
        ValueError: If the cutoff is not timezone-aware or cannot be parsed, the source index is
            empty or not ordered, or the cutoff
            falls outside the source index.
    """
    cutoff = pd.Timestamp(value)
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("inclusive maximum timestamp must be timezone-aware")
    try:
        cutoff = cutoff.tz_convert(timezone)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid source timezone for inclusive maximum timestamp: {timezone}"
        ) from exc

    source_index = cast(pd.DatetimeIndex, index)
    if source_index.empty:
        raise ValueError("cannot resolve inclusive maximum timestamp against an empty source")
    if source_index.tz is None:
        source_index = source_index.tz_localize(
            timezone, ambiguous="infer", nonexistent="shift_forward"
        )
    else:
        source_index = source_index.tz_convert(timezone)
    if not source_index.is_monotonic_increasing:
        raise ValueError("inclusive maximum timestamp requires an ordered source index")
    if cutoff < source_index[0] or cutoff >= source_index[-1]:
        raise ValueError(
            f"inclusive maximum timestamp {cutoff.isoformat()} must be inside source data range "
            f"[{source_index[0].isoformat()}, {source_index[-1].isoformat()})"
        )
    return cutoff


def load_m1_source_index(path: Path) -> pd.DatetimeIndex:
    """Read only raw DATE/TIME fields for validating a source cutoff.

    Args:
        path: Tab-separated M1 export. Only its ``DATE`` and optional ``TIME`` columns are read.

    Returns:
        Naive ``DatetimeIndex`` of the raw source timestamps in file order. A missing ``TIME``
        column is read as midnight.

    Raises:
        ValueError: If the M1 source has no ``DATE`` column.
    """
    columns = pd.read_csv(path, sep="\t", nrows=0).columns
    normalized = {str(column).strip().strip("<>").upper(): column for column in columns}
    date_column = normalized.get("DATE")
    if date_column is None:
        raise ValueError(f"M1 source has no DATE column: {path}")
    time_column = normalized.get("TIME")
    selected = [date_column, *([time_column] if time_column is not None else [])]
    timestamps = pd.read_csv(path, sep="\t", usecols=selected, dtype=str)
    date_values = timestamps[date_column].astype(str)
    if time_column is not None:
        date_values = date_values + " " + timestamps[time_column].astype(str)
    else:
        date_values = date_values + " 00:00:00"
    return pd.DatetimeIndex(pd.to_datetime(date_values, format="%Y.%m.%d %H:%M:%S", errors="raise"))


def load_market_bars(
    cfg: Any,
    symbol: str,
    dataset_name: str = "training",
    raw_cache: dict[Path, pd.DataFrame] | None = None,
    preprocessed_cache: dict[
        tuple[Path, str, str, str, str, float | None, str | None], pd.DataFrame
    ]
    | None = None,
    cache_metrics: dict[str, float | int] | None = None,
    inclusive_max_timestamp: str | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Load one symbol's M1 bars, optionally limited to an inclusive maximum timestamp.

    Args:
        cfg: Resolved configuration providing data paths, timezone, session settings, and dataset
            windows.
        symbol: Symbol whose M1 export is loaded.
        dataset_name: Dataset split to read, such as ``training`` or ``testing``.
        raw_cache: Optional cache of raw loads keyed by source path; filled on a miss.
        preprocessed_cache: Optional cache keyed by source, timezones, session settings, price grid
            and window. A hit returns a deep copy.
        cache_metrics: Optional counters updated in place with raw loads, cache hits and timing.
        inclusive_max_timestamp: Optional timezone-aware inclusive upper bound. Rows after it are
            excluded.

    Returns:
        The bars and the path they were read from.

    Raises:
        ValueError: If the configured source window is reversed.
    """
    source = configured_m1_path(cfg, symbol, dataset_name)
    tz = str(cfg.data.tz)
    session_tz = str(OmegaConf.select(cfg, "session.tz", default=tz))
    source_clock_model = str(cfg.data.get("timestamp_clock", "native"))
    ny_end = str(cfg.session.end)
    price_grid = configured_price_grid_increment(cfg)
    dataset = OmegaConf.select(cfg, f"data.datasets.{dataset_name}")
    source_start = (
        pd.Timestamp(str(dataset.start_date)).normalize()
        if dataset is not None and dataset.get("start_date")
        else None
    )
    source_end = (
        pd.Timestamp(str(dataset.end_date)).normalize()
        if dataset is not None and dataset.get("end_date")
        else None
    )
    if source_start is not None and source_end is not None and source_start > source_end:
        raise ValueError(
            f"dataset {dataset_name!r} has start_date after end_date: "
            f"{source_start.date()} > {source_end.date()}"
        )
    source_end_exclusive = source_end + pd.DateOffset(days=1) if source_end is not None else None
    cutoff = (
        pd.Timestamp(inclusive_max_timestamp).tz_convert(tz)
        if inclusive_max_timestamp is not None
        else None
    )
    if cutoff is not None:
        cutoff_end = cutoff.tz_localize(None) + pd.Timedelta(1, unit="ns")
        source_end_exclusive = (
            cutoff_end if source_end_exclusive is None else min(source_end_exclusive, cutoff_end)
        )
    window_identity = "|".join(
        (
            source_start.isoformat() if source_start is not None else "",
            source_end_exclusive.isoformat() if source_end_exclusive is not None else "",
        )
    )
    cache_key = (source, tz, session_tz, source_clock_model, ny_end, price_grid, window_identity)
    if preprocessed_cache is not None and cache_key in preprocessed_cache:
        if cache_metrics is not None:
            cache_metrics["preprocessed_cache_hits"] = (
                int(cache_metrics.get("preprocessed_cache_hits", 0)) + 1
            )
        return preprocessed_cache[cache_key].copy(deep=True), source
    if cutoff is not None:
        load_started = time.perf_counter()
        load_bounds: dict[str, pd.Timestamp] = {}
        if source_start is not None:
            load_bounds["start_inclusive"] = source_start
        if source_end_exclusive is not None:
            load_bounds["end_exclusive"] = source_end_exclusive
        raw = load_bars(source, **load_bounds)
        if cache_metrics is not None:
            cache_metrics["raw_loads"] = int(cache_metrics.get("raw_loads", 0)) + 1
            cache_metrics["raw_load_seconds"] = (
                float(cache_metrics.get("raw_load_seconds", 0.0))
                + time.perf_counter()
                - load_started
            )
        if raw.empty:
            empty = raw.iloc[:0].copy()
            if cast(pd.DatetimeIndex, empty.index).tz is None:
                empty.index = cast(pd.DatetimeIndex, empty.index).tz_localize(
                    tz, ambiguous="infer", nonexistent="shift_forward"
                )
            if preprocessed_cache is not None:
                preprocessed_cache[cache_key] = empty
                return empty.copy(deep=True), source
            return empty, source
    elif raw_cache is not None and source in raw_cache:
        raw = raw_cache[source]
    else:
        load_started = time.perf_counter()
        raw = load_bars(source)
        if cache_metrics is not None:
            cache_metrics["raw_loads"] = int(cache_metrics.get("raw_loads", 0)) + 1
            cache_metrics["raw_load_seconds"] = (
                float(cache_metrics.get("raw_load_seconds", 0.0))
                + time.perf_counter()
                - load_started
            )
        if raw_cache is not None:
            raw_cache[source] = raw
    if source_start is not None:
        raw = raw.loc[raw.index >= source_start]
    if source_end_exclusive is not None:
        raw = raw.loc[raw.index < source_end_exclusive]
    if raw.empty:
        empty = raw.iloc[:0].copy()
        if cast(pd.DatetimeIndex, empty.index).tz is None:
            empty.index = cast(pd.DatetimeIndex, empty.index).tz_localize(
                tz, ambiguous="infer", nonexistent="shift_forward"
            )
        if preprocessed_cache is not None:
            preprocessed_cache[cache_key] = empty
            return empty.copy(deep=True), source
        return empty, source
    preprocess_started = time.perf_counter()
    raw = quantize_bar_prices(raw, price_grid)
    bars = clean(raw, tz=tz)
    bars = add_session_labels(
        bars,
        tz=session_tz,
        ny_end=ny_end,
        source_clock_model=source_clock_model,
    )
    bars = add_session_id(bars, session_tz=session_tz, source_clock_model=source_clock_model)
    if cache_metrics is not None:
        cache_metrics["preprocessed_builds"] = int(cache_metrics.get("preprocessed_builds", 0)) + 1
        cache_metrics["preprocessing_seconds"] = (
            float(cache_metrics.get("preprocessing_seconds", 0.0))
            + time.perf_counter()
            - preprocess_started
        )
    if preprocessed_cache is None:
        return bars, source
    preprocessed_cache[cache_key] = bars
    return bars.copy(deep=True), source


def load_all_market_bars(
    cfg: Any,
    symbol: str,
    raw_cache: dict[Path, pd.DataFrame] | None = None,
    preprocessed_cache: dict[
        tuple[Path, str, str, str, str, float | None, str | None], pd.DataFrame
    ]
    | None = None,
    cache_metrics: dict[str, float | int] | None = None,
    inclusive_max_timestamp: str | None = None,
    source_index_cache: dict[Path, pd.DatetimeIndex] | None = None,
) -> tuple[pd.DataFrame, list[Path], list[dict[str, Any]]]:
    """Load and join the configured training and testing M1 exports.

    Args:
        cfg: Resolved configuration providing data paths, timezone and dataset windows.
        symbol: Symbol whose training and testing M1 exports are joined.
        raw_cache: Optional cache of raw loads keyed by source path, passed to each split load.
        preprocessed_cache: Optional cache of preprocessed split bars, passed to each split load.
        cache_metrics: Optional counters updated in place with raw loads, cache hits and timing.
        inclusive_max_timestamp: Optional timezone-aware inclusive cutoff. It is resolved against
            the joined source index and must fall before the configured training end.
        source_index_cache: Optional cache of raw source timestamp indexes per path, used to resolve
            the cutoff without reloading bars.

    Returns:
        Tuple of ``(combined, paths, split_metadata)``. ``combined`` is the training and testing
        bars concatenated in time order, ``paths`` lists the source files read, and
        ``split_metadata`` holds one dict per split with its dataset name, path, row count, and
        first and last timestamps.

    Raises:
        ValueError: If the cutoff is not timezone-aware or is not before the training end, the
            export is empty, the training and
            testing indexes overlap or are unordered, or the cutoff is not enforced.
    """
    if inclusive_max_timestamp is not None:
        source_paths = [
            configured_m1_path(cfg, symbol, dataset_name)
            for dataset_name in ("training", "testing")
        ]
        indexes = source_index_cache if source_index_cache is not None else {}
        for source in source_paths:
            if source not in indexes:
                load_started = time.perf_counter()
                indexes[source] = load_m1_source_index(source)
                if cache_metrics is not None:
                    cache_metrics["raw_loads"] = int(cache_metrics.get("raw_loads", 0)) + 1
                    cache_metrics["raw_load_seconds"] = (
                        float(cache_metrics.get("raw_load_seconds", 0.0))
                        + time.perf_counter()
                        - load_started
                    )
        full_source_index = (
            indexes[source_paths[0]]
            .append([indexes[path] for path in source_paths[1:]])
            .sort_values()
        )
        cutoff = resolve_inclusive_max_timestamp(
            inclusive_max_timestamp, full_source_index, str(cfg.data.tz)
        )
        train_end, _ = get_split_config(cfg)
        train_end_exclusive = pd.Timestamp(train_end).tz_localize(str(cfg.data.tz)) + pd.DateOffset(
            days=1
        )
        if cutoff >= train_end_exclusive:
            raise ValueError(
                "inclusive maximum timestamp must not exceed the configured training end "
                f"({train_end} in {cfg.data.tz})"
            )
        inclusive_max_timestamp = cutoff.isoformat()

    split_bars: list[pd.DataFrame] = []
    paths: list[Path] = []
    split_metadata: list[dict[str, Any]] = []
    for dataset_name in ("training", "testing"):
        bars, source = load_market_bars(
            cfg,
            symbol,
            dataset_name,
            raw_cache,
            preprocessed_cache,
            cache_metrics,
            inclusive_max_timestamp,
        )
        if bars.empty and inclusive_max_timestamp is None:
            raise ValueError(f"{dataset_name} M1 export is empty for {symbol}")
        split_bars.append(bars)
        paths.append(source)
        split_metadata.append(
            {
                "dataset": dataset_name,
                "path": str(source.relative_to(ROOT)),
                "rows": len(bars),
                "start": bars.index[0].isoformat() if len(bars) else None,
                "end": bars.index[-1].isoformat() if len(bars) else None,
            }
        )

    combined = pd.concat(split_bars).sort_index()
    if not combined.index.is_unique or not combined.index.is_monotonic_increasing:
        raise ValueError(f"training/testing M1 indexes overlap or are unordered for {symbol}")
    if inclusive_max_timestamp is not None:
        cutoff = pd.Timestamp(inclusive_max_timestamp)
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("inclusive maximum timestamp must be timezone-aware")
        if combined.empty or combined.index.max() > cutoff:
            raise ValueError(f"inclusive maximum timestamp was not enforced for {symbol}: {cutoff}")
        for metadata, split in zip(split_metadata, split_bars, strict=True):
            metadata.update(
                {
                    "rows": len(split),
                    "start": split.index[0].isoformat() if len(split) else None,
                    "end": split.index[-1].isoformat() if len(split) else None,
                }
            )
    return combined, paths, split_metadata


def configured_m1_path(cfg: Any, symbol: str, dataset_name: str = "training") -> Path:
    """Return the configured M1 path without resolving its read-only input alias.

    Keeping the logical path preserves repository-relative provenance when a
    clean worktree exposes immutable scratch data through symlinks.

    Args:
        cfg: Resolved configuration with the ``data`` dataset or M1 file mapping.
        symbol: Symbol whose M1 file name is looked up.
        dataset_name: Split name, ``training`` by default. Other splits need a configured dataset.

    Returns:
        Logical path ``ROOT / raw_dir / filename`` of the symbol's M1 export. The path is not
        symlink-resolved.

    Raises:
        ValueError: If the configuration has no dataset for the requested split, or the legacy
            single-dataset layout is used for a split other than ``training``.
        KeyError: If no M1 file is configured for ``symbol`` in the selected split.
    """
    datasets = cfg.data.get("datasets")
    if datasets:
        dataset = datasets.get(dataset_name)
        if dataset is None:
            raise ValueError(f"feature-prefix audit requires a configured {dataset_name} dataset")
        raw_dir = Path(str(dataset.raw_dir))
        m1_files = dataset.get("m1_files", {})
    else:
        if dataset_name != "training":
            raise ValueError(f"feature-prefix audit requires a configured {dataset_name} dataset")
        raw_dir = Path(str(cfg.data.raw_dir))
        m1_files = cfg.data.get("m1_files", {})
    filename = m1_files.get(symbol)
    if not filename:
        raise KeyError(f"no configured training M1 file for {symbol}")
    return ROOT / raw_dir / str(filename)


def configured_market_input_paths(cfg: Any) -> set[Path]:
    """Return every configured M1 and native-timeframe source used by a profile.

    Args:
        cfg: Resolved configuration whose ``data.datasets`` entries list M1 and timeframe files.

    Returns:
        Set of existing file paths under each dataset's ``raw_dir`` for the M1 and native-timeframe
        inputs. Missing files are omitted.
    """
    paths: set[Path] = set()
    datasets = cfg.data.get("datasets")
    if not datasets:
        return paths
    for _dataset_name, dataset in datasets.items():
        raw_dir = ROOT / str(dataset.raw_dir)
        for _symbol, filename in dataset.get("m1_files", {}).items():
            paths.add(raw_dir / str(filename))
        for timeframe_files in dataset.get("timeframe_files", {}).values():
            for filename in timeframe_files.values():
                paths.add(raw_dir / str(filename))
    return {path for path in paths if path.is_file()}


def configured_native_input_paths(cfg: Any) -> set[Path]:
    """Return configured native timeframe inputs, excluding M1 sources.

    Args:
        cfg: Resolved configuration with primary and secondary data symbols.

    Returns:
        Set of existing native-timeframe input paths, excluding the primary and secondary M1 export
        paths.
    """
    symbols = {
        str(value)
        for value in (
            OmegaConf.select(cfg, "data.primary"),
            OmegaConf.select(cfg, "data.secondary"),
        )
        if value
    }
    m1_paths = {
        configured_m1_path(cfg, symbol, dataset_name)
        for symbol in symbols
        for dataset_name in ("training", "testing")
    }
    return configured_market_input_paths(cfg) - m1_paths


def configured_dataset_windows(cfg: Any, bars: pd.DataFrame) -> list[dict[str, Any]]:
    """Record actual rows retained from each configured source interval.

    Args:
        cfg: Resolved configuration whose ``data.datasets`` entries define the configured start and
            end dates.
        bars: Bars with a ``DatetimeIndex`` whose retained rows are counted.

    Returns:
        One record per configured dataset with its name, configured start and end, retained row
        count, and first and last retained timestamps as ISO strings or None when no row is
        retained.

    Raises:
        TypeError: If the bars do not have a ``DatetimeIndex``.
    """
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise TypeError("configured data-window audit requires a DatetimeIndex")
    index = bars.index
    windows: list[dict[str, Any]] = []
    datasets = cfg.data.get("datasets", {})
    for name, dataset in datasets.items():
        start = pd.Timestamp(str(dataset.start_date)) if dataset.get("start_date") else None
        end = pd.Timestamp(str(dataset.end_date)) if dataset.get("end_date") else None
        mask = pd.Series(True, index=index)
        if start is not None:
            if index.tz is not None:
                start = (
                    start.tz_localize(index.tz)
                    if start.tzinfo is None
                    else start.tz_convert(index.tz)
                )
            mask &= index >= start
        if end is not None:
            if index.tz is not None:
                end = end.tz_localize(index.tz) if end.tzinfo is None else end.tz_convert(index.tz)
            end_exclusive = end.normalize() + pd.DateOffset(days=1)
            mask &= index < end_exclusive
        subset = bars.loc[mask]
        windows.append(
            {
                "dataset": str(name),
                "configured_start": str(dataset.get("start_date"))
                if dataset.get("start_date")
                else None,
                "configured_end": str(dataset.get("end_date")) if dataset.get("end_date") else None,
                "rows": len(subset),
                "actual_start": subset.index[0].isoformat() if len(subset) else None,
                "actual_end": subset.index[-1].isoformat() if len(subset) else None,
            }
        )
    return windows


def compare_prefix(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> dict[str, Any]:
    """Compare the reference and candidate frames on the rows at or before ``cutoff``.

    Args:
        reference: Full-run feature frame indexed by timestamp.
        candidate: Prefix-run feature frame compared with the reference rows.
        cutoff: Timestamp; reference rows at or before it are compared.

    Returns:
        The comparison summary, including the number of compared rows and any mismatched columns.
    """
    expected = reference.loc[:cutoff]
    if not expected.index.equals(candidate.index):
        return {
            "cutoff": cutoff.isoformat(),
            "passed": False,
            "reason": "prefix indexes differ",
            "reference_rows": len(expected),
            "prefix_rows": len(candidate),
        }
    if list(expected.columns) != list(candidate.columns):
        return {
            "cutoff": cutoff.isoformat(),
            "passed": False,
            "reason": "feature columns differ",
            "reference_columns": len(expected.columns),
            "prefix_columns": len(candidate.columns),
        }

    changed_features: list[dict[str, Any]] = []
    max_abs_delta = 0.0
    compared_values = 0
    for column in expected.columns:
        left = pd.to_numeric(expected[column], errors="coerce").to_numpy(dtype=np.float64)
        right = pd.to_numeric(candidate[column], errors="coerce").to_numpy(dtype=np.float64)
        left_nan = np.isnan(left)
        right_nan = np.isnan(right)
        nan_mismatch = left_nan != right_nan
        finite = np.isfinite(left) & np.isfinite(right)
        close = np.ones(len(left), dtype=bool)
        close[finite] = np.isclose(left[finite], right[finite], rtol=1e-10, atol=1e-12)
        nonfinite = ~finite
        close[nonfinite] = left[nonfinite] == right[nonfinite]
        close[left_nan & right_nan] = True
        compared_values += int(len(left))
        if finite.any():
            delta = np.abs(left[finite] - right[finite])
            column_max = float(delta.max(initial=0.0))
            max_abs_delta = max(max_abs_delta, column_max)
        else:
            column_max = 0.0
        mismatch = np.flatnonzero(~close)
        if len(mismatch):
            first = int(mismatch[0])
            changed_features.append(
                {
                    "feature": str(column),
                    "mismatch_rows": int(len(mismatch)),
                    "first_timestamp": expected.index[first].isoformat(),
                    "max_abs_delta": column_max,
                    "nan_mask_mismatches": int(nan_mismatch.sum()),
                }
            )
    return {
        "cutoff": cutoff.isoformat(),
        "passed": not changed_features,
        "rows": len(expected),
        "features": len(expected.columns),
        "compared_values": compared_values,
        "max_abs_delta": max_abs_delta,
        "changed_feature_count": len(changed_features),
        "changed_features": changed_features[:100],
    }


def resolve_cutoffs(cutoff_texts: list[str], index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Resolve cutoffs to the source timezone and require later rows to compare.

    Args:
        cutoff_texts: Cutoff strings parsed by ``pandas.Timestamp``. Naive values are localized to
            the index timezone.
        index: Ordered source timestamps of the loaded data.

    Returns:
        Cutoffs converted to the index timezone, in input order.

    Raises:
        ValueError: If the source index is empty, or a cutoff falls outside it.
    """
    if index.empty:
        raise ValueError("feature-prefix audit source index is empty")
    cutoffs: list[pd.Timestamp] = []
    for cutoff_text in cutoff_texts:
        cutoff = pd.Timestamp(cutoff_text)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize(index.tz)
        else:
            cutoff = cutoff.tz_convert(index.tz)
        if cutoff <= index[0] or cutoff >= index[-1]:
            raise ValueError(
                f"cutoff {cutoff.isoformat()} must be inside loaded data range "
                f"({index[0].isoformat()}, {index[-1].isoformat()}) "
                "with later rows available for comparison"
            )
        cutoffs.append(cutoff)
    return cutoffs


def config_for_variant(name: str) -> tuple[Any, dict[str, Any]]:
    """Load the configuration for one named variant and return it with its resolved overrides.

    Args:
        name: Name of a registered feature-prefix variant.

    Returns:
        Tuple of the loaded configuration, with the variant's strategy and overrides applied, and
        the resolved variant record.
    """
    resolved = resolve_variant(name)
    cfg: DictConfig = load_config(config_path=ROOT / str(resolved["base_config"]))
    cfg = merge_strategy_config(cfg, str(resolved["strategy"]))
    cfg = apply_overrides(cfg, list(resolved["overrides"]))
    return cfg, resolved


def load_native_timeframes(
    cfg: Any,
    load_end: str,
    *,
    max_timestamp: str | None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Load training-native bars through the content-identified cache path.

    Args:
        cfg: Resolved configuration for the training pipeline.
        load_end: Inclusive end timestamp text, used only when ``max_timestamp`` is set.
        max_timestamp: Upper-bound marker. When not None the pipeline is run with
            ``end_inclusive=load_end``; when None no end bound is applied.

    Returns:
        Pipeline output keyed by symbol and then timeframe name, each value a ``DataFrame`` of bars.
    """
    return run_pipeline(
        cfg,
        end_inclusive=load_end if max_timestamp is not None else None,
    )


@cache
def _cached_input_sha256(path: str, _size: int, _mtime_ns: int) -> str:
    """Hash one configured input version once while profiles are grouped."""
    return sha256_file(Path(path))


def configured_m1_input_hashes(cfg: Any) -> dict[str, str]:
    """Return content identities for the M1 inputs used by full/prefix builds.

    Args:
        cfg: Resolved configuration with primary and secondary data symbols.

    Returns:
        Mapping from ``'<dataset>/<symbol>'`` to the SHA-256 of each configured primary and
        secondary M1 file for the training and testing splits.
    """
    symbols = [
        str(value)
        for value in (
            OmegaConf.select(cfg, "data.primary"),
            OmegaConf.select(cfg, "data.secondary"),
        )
        if value
    ]
    identities: dict[str, str] = {}
    for dataset_name in ("training", "testing"):
        for symbol in symbols:
            path = configured_m1_path(cfg, symbol, dataset_name)
            stat = path.stat()
            identities[f"{dataset_name}/{symbol}"] = _cached_input_sha256(
                str(path), stat.st_size, stat.st_mtime_ns
            )
    return identities


def configured_training_mask(index: pd.DatetimeIndex, cfg: Any) -> pd.Series:
    """Build the same configured fit interval used by the training pipeline.

    Args:
        index: Timestamps of the bars to mask.
        cfg: Resolved configuration providing the training split start and end.

    Returns:
        Boolean ``pd.Series`` aligned to ``index``, True for rows inside the configured fit
        interval.
    """
    train_end, _ = get_split_config(cfg)
    return make_train_mask(index, train_end, get_train_start_config(cfg))


def feature_config_key(cfg: Any, *, include_native_timeframes: bool = False) -> str:
    """Return the feature-settings key of a configuration, optionally with native timeframes.

    Args:
        cfg: Resolved configuration whose feature settings and inputs form the key.
        include_native_timeframes: When True, add SHA-256 identities of the native-timeframe input
            files.

    Returns:
        SHA-256 hex digest of the canonical JSON payload covering the feature tree, fit interval, M1
        input hashes, optional native input hashes, data, cost and session settings.
    """

    def selected_value(path: str) -> Any:
        """Return the configured value at a dotted ``path``.

        Args:
            path: Dotted OmegaConf path such as ``data.price_discretization``.

        Returns:
            The configured value at ``path``, converted to a plain container when it is a config
            node.
        """
        value = OmegaConf.select(cfg, path)
        return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value

    payload = {
        "features": OmegaConf.to_container(cfg.features, resolve=True),
        "fit_interval": {
            "train_start": get_train_start_config(cfg),
            "train_end": get_split_config(cfg)[0],
        },
        "m1_input_sha256": configured_m1_input_hashes(cfg),
        "native_input_sha256": (
            {
                str(path.relative_to(ROOT)): _cached_input_sha256(
                    str(path), path.stat().st_size, path.stat().st_mtime_ns
                )
                for path in sorted(configured_native_input_paths(cfg))
            }
            if include_native_timeframes
            else {}
        ),
        "strategy.ifvg": selected_value("strategy.ifvg"),
        "data": {
            "tz": str(OmegaConf.select(cfg, "data.tz")),
            "timestamp_clock": str(OmegaConf.select(cfg, "data.timestamp_clock")),
            "session_schedule_file": str(OmegaConf.select(cfg, "data.session_schedule_file")),
            "price_discretization": selected_value("data.price_discretization"),
        },
        "costs.point_size": str(OmegaConf.select(cfg, "costs.point_size")),
        "session": {
            "tz": str(OmegaConf.select(cfg, "session.tz")),
            "start": str(OmegaConf.select(cfg, "session.start")),
            "end": str(OmegaConf.select(cfg, "session.end")),
        },
        "strategy.session.timezone": str(OmegaConf.select(cfg, "strategy.session.timezone")),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def load_inventory_profiles(path: Path) -> tuple[list[tuple[str, Any, dict[str, Any]]], str]:
    """Resolve every inventoried feature profile and verify its tree identity.

    Args:
        path: Feature configuration inventory JSON file with version
            ``feature-configuration-inventory-v1``.

    Returns:
        Tuple of ``(profiles, inventory_sha256)``. Each profile is ``(profile_id, cfg, source)``,
        where ``source`` records the profile kind, feature hash, source hash and source paths.
        ``inventory_sha256`` hashes the raw inventory bytes.

    Raises:
        ValueError: If the inventory version is unsupported.
        ValueError: If a profile's resolved feature-tree hash differs from its recorded hash.
        ValueError: If the inventory has no profiles.
    """
    payload = path.read_bytes()
    inventory = json.loads(payload)
    if inventory.get("inventory_version") != "feature-configuration-inventory-v1":
        raise ValueError("unsupported feature configuration inventory version")
    profiles: list[tuple[str, Any, dict[str, Any]]] = []
    for item in inventory.get("profiles", []):
        profile_id = str(item["profile_id"])
        cfg = load_profile_config(profile_id)
        feature_tree = OmegaConf.to_container(cfg.features, resolve=True)
        encoded = json.dumps(feature_tree, sort_keys=True, separators=(",", ":")).encode()
        feature_hash = hashlib.sha256(encoded).hexdigest()
        if feature_hash != str(item["feature_config_sha256"]):
            raise ValueError(
                f"resolved feature tree differs from inventory for {profile_id}: "
                f"{feature_hash} != {item['feature_config_sha256']}"
            )
        profiles.append(
            (
                profile_id,
                cfg,
                {
                    "profile_kind": str(item["profile_kind"]),
                    "feature_config_sha256": feature_hash,
                    "source_sha256": str(item["source_sha256"]),
                    "source_paths": item["source_paths"],
                },
            )
        )
    if not profiles:
        raise ValueError("feature configuration inventory has no profiles")
    return profiles, hashlib.sha256(payload).hexdigest()


def apply_profile_config_overrides(
    profiles: list[tuple[str, Any, dict[str, Any]]], overrides: list[str]
) -> list[tuple[str, Any, dict[str, Any]]]:
    """Apply the same validated overrides to each selected audit profile.

    Args:
        profiles: Profile tuples as returned by ``load_inventory_profiles``.
        overrides: OmegaConf dotlist override strings applied to every profile. An empty list
            returns ``profiles`` unchanged.

    Returns:
        New list of profile tuples with the overridden configurations. Each profile's source record
        is carried over unchanged.
    """
    if not overrides:
        return profiles
    return [(name, apply_overrides(cfg, overrides), source) for name, cfg, source in profiles]


def main() -> int:
    """Run the real-market feature prefix-invariance audit from the command line.

    Returns:
        The process exit status.

    Raises:
        ValueError: If the variant list is empty, the profile-group shard is malformed, no profile
            profile is selected, or a profile uses
            different configured symbols.
        RuntimeError: If the full feature reference is misaligned, or no feature configuration group
            group is evaluated.
        ValueError: If a cutoff precedes the source data.
    """
    run_started_at = datetime.now(UTC)
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-file", type=Path, default=DEFAULT_VARIANT_FILE)
    parser.add_argument(
        "--profile-inventory",
        type=Path,
        help="resolve every profile in a generated feature configuration inventory",
    )
    parser.add_argument("--cutoffs", nargs="+", default=list(DEFAULT_CUTOFFS))
    parser.add_argument(
        "--config-override",
        action="append",
        default=[],
        help="apply a validated configuration override to every selected feature profile",
    )
    parser.add_argument(
        "--max-timestamp",
        help="optional inclusive, timezone-aware source-data cutoff applied before feature builds",
    )
    parser.add_argument(
        "--native-timeframes",
        action="store_true",
        help="build from the configured native timeframe inputs used by training",
    )
    parser.add_argument(
        "--profile-group-shard",
        help="process one stable shard of effective feature-builder groups as INDEX/COUNT",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="JSON report path, relative to the repository when not absolute",
    )
    args = parser.parse_args()

    inventory_path: Path | None = None
    inventory_hash: str | None = None
    if args.profile_inventory:
        inventory_path = args.profile_inventory
        if not inventory_path.is_absolute():
            inventory_path = ROOT / inventory_path
        variant_configs, inventory_hash = load_inventory_profiles(inventory_path)
    else:
        variant_names = [
            line.strip()
            for line in args.variant_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not variant_names:
            raise ValueError("variant list is empty")
        variant_configs = [(name, *config_for_variant(name)) for name in variant_names]
    variant_configs = apply_profile_config_overrides(variant_configs, args.config_override)
    feature_groups: dict[str, list[tuple[str, Any, dict[str, Any]]]] = {}
    for name, variant_cfg, resolved in variant_configs:
        feature_groups.setdefault(
            feature_config_key(variant_cfg, include_native_timeframes=args.native_timeframes), []
        ).append((name, variant_cfg, resolved))
    shard_index: int | None = None
    shard_count: int | None = None
    if args.profile_group_shard is not None:
        try:
            raw_index, raw_count = args.profile_group_shard.split("/", maxsplit=1)
            shard_index, shard_count = int(raw_index), int(raw_count)
        except (ValueError, TypeError) as exc:
            raise ValueError("--profile-group-shard must be INDEX/COUNT") from exc
        if shard_count <= 0 or shard_index < 0 or shard_index >= shard_count:
            raise ValueError("profile group shard index must be in [0, COUNT)")
        ordered_keys = sorted(feature_groups)
        selected_keys = [
            key for index, key in enumerate(ordered_keys) if index % shard_count == shard_index
        ]
        if not selected_keys:
            raise ValueError(
                f"shard {shard_index}/{shard_count} has no feature-builder groups "
                f"(available={len(ordered_keys)})"
            )
        feature_groups = {key: feature_groups[key] for key in selected_keys}
    cfg = load_config() if inventory_path is not None else variant_configs[0][1]
    primary_symbol = str(cfg.data.primary)
    secondary_symbol = str(cfg.data.secondary)
    raw_cache: dict[Path, pd.DataFrame] = {}
    preprocessed_cache: dict[
        tuple[Path, str, str, str, str, float | None, str | None], pd.DataFrame
    ] = {}
    source_index_cache: dict[Path, pd.DatetimeIndex] = {}
    cache_metrics: dict[str, float | int] = {
        "raw_loads": 0,
        "raw_load_seconds": 0.0,
        "preprocessed_builds": 0,
        "preprocessed_cache_hits": 0,
        "preprocessing_seconds": 0.0,
        "native_pipeline_profiles": 0,
        "native_pipeline_seconds": 0.0,
    }
    input_paths: set[Path] = set()
    native_market_data_cache: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    group_results: list[dict[str, Any]] = []
    first_profile_data: dict[str, Any] | None = None
    for group_key, group in feature_groups.items():
        group_started = time.perf_counter()
        input_load_started = time.perf_counter()
        representative, group_cfg, resolved = group[0]
        if (
            str(group_cfg.data.primary) != primary_symbol
            or str(group_cfg.data.secondary) != secondary_symbol
        ):
            raise ValueError(f"profile {representative} uses different configured symbols")
        if args.native_timeframes:
            testing_end = str(group_cfg.data.datasets.testing.end_date)
            load_end = (
                pd.Timestamp(args.max_timestamp)
                .tz_convert(str(group_cfg.data.tz))
                .date()
                .isoformat()
                if args.max_timestamp is not None
                else testing_end
            )
            native_load_started = time.perf_counter()
            native_cache_key = hashlib.sha256(
                json.dumps(
                    {
                        "datasets": OmegaConf.to_container(group_cfg.data.datasets, resolve=True),
                        "symbols": [primary_symbol, secondary_symbol],
                        "timeframes": [str(value) for value in group_cfg.data.timeframes],
                        "data_tz": str(group_cfg.data.tz),
                        "session_tz": str(group_cfg.session.tz),
                        "timestamp_clock": str(group_cfg.data.timestamp_clock),
                        "end_inclusive": load_end,
                        "price_discretization": OmegaConf.to_container(
                            group_cfg.data.price_discretization, resolve=True
                        ),
                    },
                    sort_keys=True,
                    default=str,
                ).encode()
            ).hexdigest()
            if native_cache_key not in native_market_data_cache:
                market_data = load_native_timeframes(
                    group_cfg,
                    load_end,
                    max_timestamp=args.max_timestamp,
                )
                native_market_data_cache[native_cache_key] = market_data
                cache_metrics["native_pipeline_profiles"] += 1
                cache_metrics["native_pipeline_seconds"] = (
                    float(cache_metrics["native_pipeline_seconds"])
                    + time.perf_counter()
                    - native_load_started
                )
            market_data = native_market_data_cache[native_cache_key]
            primary_timeframes = {
                timeframe: bars.copy(deep=True)
                for timeframe, bars in market_data[primary_symbol].items()
            }
            secondary_timeframes = {
                timeframe: bars.copy(deep=True)
                for timeframe, bars in market_data.get(secondary_symbol, {}).items()
            }
            primary = primary_timeframes["M1"]
            secondary = secondary_timeframes.get("M1", pd.DataFrame(index=primary.index))
            if args.max_timestamp is not None:
                cutoff = pd.Timestamp(args.max_timestamp).tz_convert(str(group_cfg.data.tz))
                primary_timeframes = {
                    timeframe: bars.loc[bars.index <= cutoff]
                    for timeframe, bars in primary_timeframes.items()
                }
                secondary_timeframes = {
                    timeframe: bars.loc[bars.index <= cutoff]
                    for timeframe, bars in secondary_timeframes.items()
                }
                primary = primary_timeframes["M1"]
                secondary = secondary_timeframes.get("M1", pd.DataFrame(index=primary.index))
            primary_paths = configured_market_input_paths(group_cfg)
            secondary_paths: set[Path] = set()
            primary_splits = configured_dataset_windows(group_cfg, primary)
            secondary_splits = configured_dataset_windows(group_cfg, secondary)
        else:
            primary, loaded_primary_paths, primary_splits = load_all_market_bars(
                group_cfg,
                primary_symbol,
                raw_cache,
                preprocessed_cache,
                cache_metrics,
                args.max_timestamp,
                source_index_cache,
            )
            secondary, loaded_secondary_paths, secondary_splits = load_all_market_bars(
                group_cfg,
                secondary_symbol,
                raw_cache,
                preprocessed_cache,
                cache_metrics,
                args.max_timestamp,
                source_index_cache,
            )
            primary_paths = set(loaded_primary_paths)
            secondary_paths = set(loaded_secondary_paths)
            primary_timeframes = {"M1": primary}
            secondary_timeframes = {"M1": secondary}
        input_load_seconds = time.perf_counter() - input_load_started
        input_paths.update(primary_paths)
        input_paths.update(secondary_paths)
        train_end, test_start = get_split_config(group_cfg)
        train_start = get_train_start_config(group_cfg)
        primary_index = cast(pd.DatetimeIndex, primary.index)
        max_timestamp_cutoff = (
            pd.Timestamp(args.max_timestamp).tz_convert(str(group_cfg.data.tz)).isoformat()
            if args.max_timestamp is not None
            else None
        )
        cutoff_timestamps = resolve_cutoffs(args.cutoffs, primary_index)
        train_mask = configured_training_mask(primary_index, group_cfg)
        if first_profile_data is None:
            first_profile_data = {
                "rows": len(primary),
                "start": primary.index[0].isoformat(),
                "end": primary.index[-1].isoformat(),
                "train_end": train_end,
                "train_start": train_start,
                "test_start": test_start,
                "max_timestamp_cutoff": (
                    {
                        "value": max_timestamp_cutoff,
                        "inclusive": True,
                        "timezone": str(group_cfg.data.tz),
                    }
                    if max_timestamp_cutoff is not None
                    else None
                ),
                "retained_input_bounds": {
                    primary_symbol: {
                        "rows": len(primary),
                        "start": primary.index[0].isoformat(),
                        "end": primary.index[-1].isoformat(),
                    },
                    secondary_symbol: {
                        "rows": len(secondary),
                        "start": secondary.index[0].isoformat(),
                        "end": secondary.index[-1].isoformat(),
                    },
                },
            }
        feature_hash = feature_cache_content_hash(
            group_cfg,
            primary,
            train_mask=train_mask,
            secondary=secondary,
            timeframe_bars=primary_timeframes,
            secondary_timeframe_bars=secondary_timeframes,
        )
        grid_increment = configured_price_grid_increment(group_cfg)
        schedule_value = OmegaConf.select(group_cfg, "data.session_schedule_file")
        schedule_path = Path(str(schedule_value)).expanduser() if schedule_value else None
        if schedule_path is not None and not schedule_path.is_absolute():
            schedule_path = ROOT / schedule_path
        schedule_hash = (
            sha256_file(schedule_path)
            if schedule_path is not None and schedule_path.is_file()
            else None
        )
        print(
            f"building profile={representative} variants={[item[0] for item in group]} "
            f"rows={len(primary)} price_grid={grid_increment} "
            f"features={FEATURE_CACHE_VERSION} hash={feature_hash}",
            flush=True,
        )
        full_build_started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="qrl-feature-prefix-fit-") as temporary_dir:
            fit_state_path = Path(temporary_dir) / "normalization.json"
            reference = build_features(
                primary,
                secondary=secondary,
                cfg=group_cfg,
                train_mask=train_mask,
                force=True,
                fit_state_path=fit_state_path,
                timeframe_bars=primary_timeframes,
                secondary_timeframe_bars=secondary_timeframes,
            )
            fit_state = json.loads(fit_state_path.read_text(encoding="utf-8"))
        normalization_as_of = {
            name: state.get("as_of")
            for name, state in fit_state.get("stages", {}).items()
            if isinstance(state, dict)
        }
        last_train_timestamp = primary_index[train_mask.to_numpy()][-1].isoformat()
        normalization_stages = fit_state.get("stages", {})
        required_normalization_stages = {"matrix"}
        if bool(
            OmegaConf.select(group_cfg, "features.normalize_d1_technical_on_source", default=False)
        ):
            required_normalization_stages.add("source:D1")
        normalization_fit_within_training = (
            isinstance(normalization_stages, dict)
            and required_normalization_stages.issubset(normalization_stages)
            and bool(normalization_as_of)
            and all(
                isinstance(value, str) and pd.Timestamp(value) <= pd.Timestamp(last_train_timestamp)
                for value in normalization_as_of.values()
            )
        )
        full_build_seconds = time.perf_counter() - full_build_started
        if not reference.index.equals(primary.index):
            raise RuntimeError(f"full feature reference for {representative} is misaligned")

        cutoff_results: list[dict[str, Any]] = []
        prefix_build_seconds = 0.0
        prefix_compare_seconds = 0.0
        for cutoff in cutoff_timestamps:
            prefix_primary = primary.loc[:cutoff]
            prefix_secondary = secondary.loc[:cutoff]
            prefix_primary_timeframes = {
                timeframe: bars.loc[bars.index <= cutoff]
                for timeframe, bars in primary_timeframes.items()
            }
            prefix_secondary_timeframes = {
                timeframe: bars.loc[bars.index <= cutoff]
                for timeframe, bars in secondary_timeframes.items()
            }
            if prefix_primary.empty:
                raise ValueError(f"cutoff precedes source data: {cutoff}")
            prefix_index = cast(pd.DatetimeIndex, prefix_primary.index)
            prefix_mask = configured_training_mask(prefix_index, group_cfg)
            print(
                f"rebuilding profile={representative} prefix cutoff={cutoff.isoformat()} "
                f"rows={len(prefix_primary)}",
                flush=True,
            )
            prefix_build_started = time.perf_counter()
            prefix = build_features(
                prefix_primary,
                secondary=prefix_secondary,
                cfg=group_cfg,
                train_mask=prefix_mask,
                force=True,
                timeframe_bars=prefix_primary_timeframes,
                secondary_timeframe_bars=prefix_secondary_timeframes,
            )
            prefix_build_seconds += time.perf_counter() - prefix_build_started
            compare_started = time.perf_counter()
            cutoff_results.append(compare_prefix(reference, prefix, cutoff))
            prefix_compare_seconds += time.perf_counter() - compare_started
            del prefix, prefix_primary, prefix_secondary, prefix_mask
            gc.collect()
        group_elapsed_seconds = time.perf_counter() - group_started
        group_results.append(
            {
                "profile_id": group_key,
                "representative_variant": representative,
                "profile_ids": [item[0] for item in group],
                "base_config": resolved.get("base_config"),
                "feature_profile": resolved.get("feature_profile"),
                "price_grid_increment": grid_increment,
                "fit_interval": {"train_start": train_start, "train_end": train_end},
                "normalization_state_as_of": normalization_as_of,
                "last_training_timestamp": last_train_timestamp,
                "normalization_fit_within_training": normalization_fit_within_training,
                "max_timestamp_cutoff": (
                    {
                        "value": max_timestamp_cutoff,
                        "inclusive": True,
                        "timezone": str(group_cfg.data.tz),
                    }
                    if max_timestamp_cutoff is not None
                    else None
                ),
                "retained_input_bounds": {
                    primary_symbol: {
                        "rows": len(primary),
                        "start": primary.index[0].isoformat(),
                        "end": primary.index[-1].isoformat(),
                    },
                    secondary_symbol: {
                        "rows": len(secondary),
                        "start": secondary.index[0].isoformat(),
                        "end": secondary.index[-1].isoformat(),
                    },
                },
                "m1_input_sha256": configured_m1_input_hashes(group_cfg),
                "session_schedule_file": str(schedule_value) if schedule_value else None,
                "session_schedule_sha256": schedule_hash,
                "input_splits": {
                    primary_symbol: primary_splits,
                    secondary_symbol: secondary_splits,
                },
                "profile_sources": {
                    source["path"]: source["sha256"]
                    for item in group
                    for source in item[2].get("source_paths", [])
                },
                "profile_kinds": sorted(
                    {str(item[2].get("profile_kind", "legacy_variant")) for item in group}
                ),
                "timing_seconds": {
                    "input_load_and_prepare": input_load_seconds,
                    "full_feature_build": full_build_seconds,
                    "prefix_feature_builds": prefix_build_seconds,
                    "prefix_comparisons": prefix_compare_seconds,
                    "group_total": group_elapsed_seconds,
                },
                "inventory_feature_config_hashes": sorted(
                    {
                        str(item[2]["feature_config_sha256"])
                        for item in group
                        if item[2].get("feature_config_sha256")
                    }
                ),
                "feature_content_hash": feature_hash,
                "feature_columns": [str(column) for column in reference.columns],
                "cutoffs": cutoff_results,
                "summary": {
                    "passed": sum(bool(item["passed"]) for item in cutoff_results),
                    "failed": sum(not bool(item["passed"]) for item in cutoff_results),
                    "cutoffs": len(cutoff_results),
                },
            }
        )
        print(
            f"completed profile={representative} elapsed_s={group_elapsed_seconds:.1f} "
            f"full_build_s={full_build_seconds:.1f} "
            f"prefix_build_s={prefix_build_seconds:.1f}",
            flush=True,
        )
        del reference
        del primary, secondary, train_mask
        gc.collect()

    if first_profile_data is None:
        raise RuntimeError("no feature configuration groups were evaluated")

    feature_sources = sorted(
        path
        for group in (ROOT / "features", ROOT / "market_data")
        for path in group.rglob("*.py")
        if path.is_file()
    )
    feature_sources.extend(
        path
        for path in (
            ROOT / "config" / "base" / "default.yaml",
            ROOT / "configuration" / "configuration_loader.py",
            ROOT / "configuration" / "schema.py",
            ROOT / "configuration" / "loader.py",
            ROOT / "training" / "configuration" / "strategy_overlays.py",
            ROOT / "training" / "configuration" / "variant_resolution.py",
            ROOT / "config" / "experiments.yaml",
            ROOT / "config" / "strategies" / "po3_ifvg.yaml",
            ROOT / "config" / "strategies" / "distribution.yaml",
            ROOT / "config" / "features" / "full_po3_mtf.yaml",
            args.variant_file.resolve() if inventory_path is None else inventory_path,
        )
        if path.is_file()
    )
    feature_sources = sorted(set(feature_sources))
    all_cutoffs = [item for group in group_results for item in group["cutoffs"]]
    config_paths = sorted(
        {
            str((ROOT / str(item[2]["base_config"])).relative_to(ROOT))
            for item in variant_configs
            if item[2].get("base_config")
        }
    )
    report = {
        "audit": "real_market_feature_prefix_invariance",
        "base_configs": config_paths,
        "resolved_variants": (
            [] if inventory_path is not None else [name for name, _, _ in variant_configs]
        ),
        "resolved_profiles": (
            [name for name, _, _ in variant_configs] if inventory_path is not None else []
        ),
        "profile_inventory_sha256": inventory_hash,
        "config_overrides": list(args.config_override),
        "profile_inventory_mode": inventory_path is not None,
        "profile_group_shard": (
            None
            if shard_index is None or shard_count is None
            else {
                "index": shard_index,
                "count": shard_count,
                "selected_groups": len(group_results),
            }
        ),
        "feature_version": FEATURE_CACHE_VERSION,
        "native_timeframes": args.native_timeframes,
        "runtime": {
            "started_at_utc": run_started_at.isoformat(),
            "finished_at_utc": datetime.now(UTC).isoformat(),
            "elapsed_seconds": time.perf_counter() - run_started,
            "input_cache_metrics": cache_metrics,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                package: importlib.metadata.version(package)
                for package in ("numpy", "pandas", "omegaconf")
            },
            "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        },
        "profile_groups": group_results,
        **first_profile_data,
        "input_files": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in sorted(input_paths)
        },
        "source_hashes": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in feature_sources
        },
        "audit_script_sha256": AUDIT_SCRIPT_SHA256,
        "cutoffs": all_cutoffs,
        "summary": {
            "passed": sum(bool(item["passed"]) for item in all_cutoffs),
            "failed": sum(not bool(item["passed"]) for item in all_cutoffs),
            "cutoffs": len(all_cutoffs),
            "feature_profiles": len(group_results),
        },
        "scope_note": (
            "Prefix invariance at the listed real-market cutoffs; it tests whether later bars alter "
            "feature values up to each cutoff. It does not by itself prove every execution, label, "
            "or model-selection path is leakage-free."
        ),
    }
    output = args.out if args.out.is_absolute() else ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report={output} summary={report['summary']}", flush=True)
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
