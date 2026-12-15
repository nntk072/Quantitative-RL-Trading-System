"""Resolve source bars and configuration inputs for feature assembly."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

from market_data.transforms.align import timeframe_close_times
from market_data.transforms.resample import TF, resample

DEFAULT_MTF_CONTEXT_TIMEFRAMES = ("M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
# fvg_*_dist are bounded ATR-unit distances, already scale-free. Z-scoring them against a
# near-constant train window inflates |z|, so they stay raw.
RAW_FVG_FEATURE_SUFFIXES = (
    "fvg_retest_bull",
    "fvg_retest_bear",
    "fvg_bull_active",
    "fvg_bear_active",
    "fvg_bull_dist",
    "fvg_bear_dist",
    "fvg_bull_low",
    "fvg_bull_high",
    "fvg_bear_low",
    "fvg_bear_high",
    "fvg_bull_origin",
    "fvg_bear_origin",
    "fvg_bull_retest_origin_time_ns",
    "fvg_bear_retest_origin_time_ns",
)
RAW_PRICE_LEVEL_COLUMNS = ("ema_9", "ema_21", "ema_50", "ema_200")


def split_raw_price_levels(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate raw EMA price levels from the normalized feature matrix.

    Only exact column names match; slope and distance columns stay in the
    model features.

    Args:
        features: Feature matrix; it is not modified.

    Returns:
        ``(features without the raw levels, copy of the raw level columns)``. The second frame is
        empty when no raw level column is present.
    """
    columns = [column for column in features.columns if str(column) in RAW_PRICE_LEVEL_COLUMNS]
    if not columns:
        return features, pd.DataFrame(index=features.index)
    return features.drop(columns=columns), features.loc[:, columns].copy()


def split_raw_fvg_features(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate raw FVG prices and active/retest flags from normalized features.

    Columns match a suffix in ``RAW_FVG_FEATURE_SUFFIXES``, bare or after a timeframe prefix.

    Args:
        features: Feature matrix; it is not modified.

    Returns:
        ``(features without the raw FVG columns, copy of the raw FVG columns)``. The second frame is
        empty when no column matches.
    """
    columns = [
        column
        for column in features.columns
        if any(
            str(column) == suffix or str(column).endswith("_" + suffix)
            for suffix in RAW_FVG_FEATURE_SUFFIXES
        )
    ]
    if not columns:
        return features, pd.DataFrame(index=features.index)
    return features.drop(columns=columns), features.loc[:, columns].copy()


def configured_feature_timeframes(
    feature_config: object, block_name: str, default: tuple[str, ...]
) -> list[str]:
    """Read timeframe configuration from a nested feature block or flat key.

    Args:
        feature_config: Feature configuration object, or ``None``. The nested
            ``<block_name>.timeframes``
            value wins over the flat ``<block_name>_timeframes`` key.
        block_name: Name of the feature block.
        default: Timeframes used when nothing is configured or the configured list is empty.

    Returns:
        Timeframe labels as strings.
    """
    raw: object = None
    if feature_config is not None:
        block = getattr(feature_config, block_name, None)
        if block is not None and hasattr(block, "timeframes"):
            raw = block.timeframes
        else:
            raw = getattr(feature_config, f"{block_name}_timeframes", None)
    if raw is None:
        return list(default)
    timeframes = [str(value) for value in list(cast(Any, raw))]
    return timeframes or list(default)


def resample_market_pair(
    primary_m1: pd.DataFrame,
    secondary_m1: pd.DataFrame | None,
    timeframe: str,
    primary_timeframes: dict[str, pd.DataFrame] | None = None,
    secondary_timeframes: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Select native source bars or resample each instrument's own M1 bars.

    Each instrument is resampled from its own M1 bars, so the two sides compare like-for-like bars.

    Args:
        primary_m1: Primary-instrument M1 bars.
        secondary_m1: Secondary-instrument M1 bars, or ``None`` when there is no secondary
            instrument.
        timeframe: Target timeframe label; ``"M1"`` returns the M1 frames unchanged.
        primary_timeframes: Optional native primary bars by timeframe, used instead of resampling.
        secondary_timeframes: Optional native secondary bars by timeframe, used instead of
            resampling.

    Returns:
        ``(primary bars, secondary bars or None)`` at ``timeframe``.
    """
    primary = (primary_timeframes or {}).get(timeframe)
    if primary is None:
        primary = primary_m1 if timeframe == "M1" else resample(primary_m1, cast(TF, timeframe))
    secondary: pd.DataFrame | None = None
    if secondary_m1 is not None:
        secondary = (secondary_timeframes or {}).get(timeframe)
        if secondary is None:
            secondary = (
                secondary_m1 if timeframe == "M1" else resample(secondary_m1, cast(TF, timeframe))
            )
    return primary, secondary


def feature_block_enabled(feature_config: object, block_name: str, default: bool) -> bool:
    """Read the enabled flag from a nested feature block or its flat config key.

    Args:
        feature_config: Feature configuration object, or ``None``. The nested
            ``<block_name>.enabled``
            value wins over the flat ``<block_name>_enabled`` key.
        block_name: Name of the feature block.
        default: Value returned when ``feature_config`` is ``None`` or neither key is set.

    Returns:
        Whether the block is enabled.
    """
    if feature_config is None:
        return default
    block = getattr(feature_config, block_name, None)
    if block is not None and hasattr(block, "enabled"):
        return bool(block.enabled)
    flat = getattr(feature_config, f"{block_name}_enabled", None)
    return default if flat is None else bool(flat)


def source_timeframe_training_mask(
    source_bars: pd.DataFrame,
    primary_m1: pd.DataFrame,
    train_mask: pd.Series | None,
    timeframe: str,
    scheduled_closes: dict[str, str],
    session_start: str,
) -> pd.Series | None:
    """Map the M1 training cutoff only to completed source-timeframe candles.

    A source candle is a training row only when its close time is at or before the last M1 training
    row, so a candle that is still forming at the cutoff never enters the fit.

    Args:
        source_bars: Open-stamped bars of the source timeframe.
        primary_m1: Primary M1 bars whose index the training mask is aligned to.
        train_mask: Boolean mask of the M1 rows available for fitting, or ``None``.
        timeframe: Source timeframe label.
        scheduled_closes: Mapping of local date to scheduled NY close time, used to clip close
            times.
        session_start: ``HH:MM`` session start passed to the close-time calculation.

    Returns:
        Boolean series indexed like ``source_bars``, or ``None`` when ``train_mask`` is ``None``.
        All ``False`` when the mask selects no M1 row.
    """
    if train_mask is None:
        return None
    aligned_mask = train_mask.reindex(primary_m1.index).fillna(False).astype(bool)
    train_rows = primary_m1.index[aligned_mask.to_numpy()]
    if len(train_rows) == 0:
        return pd.Series(False, index=source_bars.index, dtype=bool)
    training_end = train_rows.max()
    available_at = timeframe_close_times(source_bars, timeframe, scheduled_closes, session_start)
    available = pd.DatetimeIndex(available_at)
    if training_end.tz is not None:
        available = available.tz_convert(training_end.tz)
    return pd.Series(available <= training_end, index=source_bars.index, dtype=bool)
