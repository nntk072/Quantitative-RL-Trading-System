"""Swing, structure, and higher-timeframe BOS feature assembly.

The M1 structure block and each higher-timeframe structure block are pure functions of their bars and
an explicit parameter mapping (``m1_structure_params``, ``htf_structure_params``). The builder runs
them as content-addressed block nodes; ``append_structure_features`` either takes those precomputed
frames or computes them inline with the same functions, so both paths produce the same columns.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from features.context.liquidity import detect_bos
from features.pipeline.schema import UNSWEPT_SWING_SLOTS
from features.technical.streaming_structure import (
    classify_structure_streaming,
    detect_bos_streaming,
    recent_unswept_swing_candidates_streaming,
    swing_features_streaming,
    swing_history_streaming,
)
from features.technical.streaming_swings import swing_frame
from features.technical.structure import (
    TIMEFRAME_CONFIG,
    classify_structure,
    detect_pivots,
    structure_levels,
    swing_features,
)
from features.technical.swings import recent_unswept_swing_candidates, swing_history

ResamplePair = Callable[[str], tuple[pd.DataFrame, pd.DataFrame | None]]
AlignBlocks = Callable[[pd.DataFrame, dict[str, pd.DataFrame]], pd.DataFrame]
TimeframeList = Callable[[object, str, tuple[str, ...]], list[str]]
FeatureEnabled = Callable[[object, str, bool], bool]

# Columns the higher-timeframe block carries as its BOS flags; every other column is a level.
BOS_COLUMNS: tuple[str, ...] = ("bos_up", "bos_down")
LEVEL_COLUMNS: tuple[str, ...] = ("last_swing_high", "last_swing_low")
DEFAULT_OBS_WINDOW = 60
_TIMEFRAME_DURATION = {
    "M1": "1min",
    "M3": "3min",
    "M5": "5min",
    "M10": "10min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1d",
}


def observation_window(cfg: DictConfig | None) -> int:
    """Return the structure observation window from ``env.obs_window``, or the default.

    Args:
        cfg: Run configuration, or None.

    Returns:
        Bars in the observation window.
    """
    window = DEFAULT_OBS_WINDOW
    if cfg is not None:
        selected = OmegaConf.select(cfg, "env.obs_window")
        if selected is not None:
            window = int(selected)
    return window


def candidate_count(cfg: DictConfig | None) -> int:
    """Return the configured swing candidate count, refusing values outside 1 to 3.

    Args:
        cfg: Run configuration, or None.

    Returns:
        ``features.structure.swing_candidate_count``, defaulting to 1.

    Raises:
        ValueError: If the count is outside 1 to 3.
    """
    count = int(
        OmegaConf.select(cfg, "features.structure.swing_candidate_count", default=1)
        if cfg is not None
        else 1
    )
    if not 1 <= count <= 3:
        raise ValueError("features.structure.swing_candidate_count must be between 1 and 3")
    return count


def m1_structure_params(cfg: DictConfig | None) -> dict[str, Any]:
    """Return the parameters of the M1 structure block.

    Args:
        cfg: Run configuration, or None.

    Returns:
        JSON-serializable parameters: swing period, ATR multiplier, right confirmation and the
        observation window.
    """
    m1 = TIMEFRAME_CONFIG["M1"]
    return {
        "swing_period": int(m1["left"]),
        "atr_mult": float(m1["atr_mult"]),
        "right": int(m1["right"]),
        "obs_window": observation_window(cfg),
    }


def _unswept_levels(pivots: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Return the M1 pivots no candle has closed through, newest first.

    A stop uses the nearest one beyond a setup's zone. Plain pivots are used, not
    the ATR-filtered swings, so that no swing visible on a chart is skipped.

    Args:
        pivots: Confirmed M1 pivot events from ``detect_pivots``.
        bars: M1 bars; a close beyond a pivot removes it.

    Returns:
        Price columns ``swing_{high,low}_unswept_{slot}``, slot 1 newest.
    """
    events = pivots.rename(columns=lambda column: column.replace("pivot_", "swing_"))
    found = recent_unswept_swing_candidates(events, bars, count=UNSWEPT_SWING_SLOTS)
    return pd.DataFrame(
        {
            f"swing_{side}_unswept_{slot}": found[f"swing_{side}_candidate_{slot}"]
            for side in ("high", "low")
            for slot in range(1, UNSWEPT_SWING_SLOTS + 1)
        },
        index=bars.index,
    )


def _level_frame(swings: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Return the two legacy levels: the last accepted high and low extreme, as ``structure_levels``.

    Args:
        swings: Swing frame of either engine.
        index: Index of the bars the swing frame was computed on.

    Returns:
        ``last_swing_high`` and ``last_swing_low`` on ``index``.
    """
    return pd.DataFrame(
        {
            "last_swing_high": swings["swing_high_extreme"].to_numpy(dtype=float),
            "last_swing_low": swings["swing_low_extreme"].to_numpy(dtype=float),
        },
        index=index,
    )


def _m1_block_streaming(
    primary: pd.DataFrame, swings: pd.DataFrame, obs_window: int
) -> pd.DataFrame:
    """Compute the M1 block from the streaming structure kernels, equal to the batch block.

    Args:
        primary: Primary M1 bars.
        swings: Swing frame from the streaming engine.
        obs_window: Observation window of the swing features.

    Returns:
        The same columns as the batch block, in the same order.
    """
    structure_class = classify_structure_streaming(swings)
    return pd.concat(
        [
            _level_frame(swings, primary.index),
            swing_features_streaming(primary, swings, structure_class, obs_window=obs_window),
            swing_history_streaming(swings, n=3),
        ],
        axis=1,
    )


def m1_structure_block(primary: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
    """Compute the M1 structure block: levels, swing features and swing history.

    The swing frame comes from the engine named by ``params["swing_engine"]`` (batch when absent).
    The ``"streaming"`` engine also runs the structure kernels row by row on that frame. Both engines
    give the same block, so the block does not depend on the choice.

    Args:
        primary: Primary M1 bars with OHLC and a datetime index.
        params: Output of :func:`m1_structure_params`, optionally with ``swing_engine``.

    Returns:
        Columns in the order the builder appends them: the two legacy levels, the swing features,
        then the swing history.

    Raises:
        ValueError: If ``right`` differs from ``swing_period``; the legacy levels and the swing
            features share one swing sequence, as the configured M1 settings do.
    """
    left = int(params["swing_period"])
    right = int(params["right"])
    if right != left:
        raise ValueError("the M1 structure block needs right equal to swing_period")
    atr_mult = float(params["atr_mult"])
    engine = str(params.get("swing_engine", "batch"))
    swings = swing_frame(
        primary,
        left=left,
        right=right,
        atr_mult=atr_mult,
        engine=engine,
    )
    pivots = detect_pivots(primary, left=left, right=right)
    unswept = _unswept_levels(pivots, primary)
    if engine == "streaming":
        return pd.concat(
            [_m1_block_streaming(primary, swings, int(params["obs_window"])), unswept], axis=1
        )
    structure = structure_levels(primary, swing_period=left, atr_mult=atr_mult, swings=swings)
    structure = structure[list(LEVEL_COLUMNS)]
    structure_class = classify_structure(swings)
    return pd.concat(
        [
            structure,
            swing_features(primary, swings, structure_class, obs_window=int(params["obs_window"])),
            swing_history(swings, n=3),
            unswept,
        ],
        axis=1,
    )


def htf_structure_params(timeframe: str, cfg: DictConfig | None) -> dict[str, Any]:
    """Return the parameters of one higher-timeframe structure block.

    Args:
        timeframe: Uppercase timeframe label, not M1.
        cfg: Run configuration, or None.

    Returns:
        JSON-serializable parameters for :func:`htf_structure_block`.

    Raises:
        ValueError: If the candidate count is outside 1 to 3.
    """
    timeframe_config = TIMEFRAME_CONFIG.get(timeframe, TIMEFRAME_CONFIG["M1"])
    price_increment = (
        OmegaConf.select(cfg, "features.structure.candidate_price_increment", default=None)
        if cfg is not None
        else None
    )
    if price_increment is None and cfg is not None:
        price_increment = OmegaConf.select(cfg, "costs.point_size", default=None)
    return {
        "timeframe": timeframe,
        "swing_period": int(timeframe_config["left"]),
        "atr_mult": float(timeframe_config["atr_mult"]),
        "swing_candidate_count": candidate_count(cfg),
        "price_increment": None if price_increment is None else float(price_increment),
        "confirmation_delay_ms": int(
            pd.Timedelta(_TIMEFRAME_DURATION[timeframe]).total_seconds() * 1000
        ),
    }


def htf_structure_block(timeframe_bars: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
    """Compute one higher-timeframe block: levels, candidate levels and BOS flags on its own bars.

    Args:
        timeframe_bars: Bars of one higher timeframe with a datetime index.
        params: Output of :func:`htf_structure_params`.

    Returns:
        The level columns followed by ``bos_up`` and ``bos_down``, on the timeframe's own index.
        The zigzag and, with ``"streaming"``, the candidate levels and BOS flags come from the
        streaming kernels named by ``params["swing_engine"]`` (batch when absent); the output is the
        same for both engines.
    """
    count = int(params["swing_candidate_count"])
    period = int(params["swing_period"])
    engine = str(params.get("swing_engine", "batch"))
    swings = swing_frame(
        timeframe_bars,
        left=period,
        right=period,
        atr_mult=float(params["atr_mult"]),
        engine=engine,
    )
    keep_columns = list(LEVEL_COLUMNS)
    if count > 1:
        keep_columns.extend(
            f"swing_{side}_candidate_{slot}{suffix}"
            for side in ("high", "low")
            for slot in range(1, count + 1)
            for suffix in ("", "_pivot_time_ms", "_confirmed_at_ms", "_age_bars")
        )
    if engine == "streaming":
        streamed_levels = _level_frame(swings, timeframe_bars.index)
        if count > 1:
            candidates = recent_unswept_swing_candidates_streaming(
                swings,
                timeframe_bars,
                count=count,
                price_increment=params["price_increment"],
                confirmation_delay_ms=int(params["confirmation_delay_ms"]),
            )
            streamed_levels = pd.concat([streamed_levels, candidates], axis=1)
        streamed_levels = streamed_levels[keep_columns]
        streamed_bos = detect_bos_streaming(timeframe_bars, streamed_levels)[list(BOS_COLUMNS)]
        return pd.concat([streamed_levels, streamed_bos], axis=1)
    levels = structure_levels(
        timeframe_bars,
        swing_period=period,
        atr_mult=float(params["atr_mult"]),
        swing_candidate_count=count,
        price_increment=params["price_increment"],
        confirmation_delay_ms=int(params["confirmation_delay_ms"]),
        swings=swings,
    )
    levels = levels[keep_columns]
    bos = detect_bos(timeframe_bars, levels)[list(BOS_COLUMNS)]
    return pd.concat([levels, bos], axis=1)


def append_structure_features(
    primary: pd.DataFrame,
    features: pd.DataFrame,
    *,
    feature_config: Any,
    cfg: DictConfig | None,
    resample_pair: ResamplePair,
    align_blocks: AlignBlocks,
    timeframe_list: TimeframeList,
    enabled: FeatureEnabled,
    default_timeframes: tuple[str, ...],
    blocks: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, pd.DataFrame]]:
    """Append M1 and optional MTF structure features in causal source order.

    Args:
        primary: Primary M1 bars with OHLC and a datetime index.
        features: Feature frame the structure columns are appended to.
        feature_config: The ``features`` configuration node, or None (no structure is added).
        cfg: Run configuration, used for the observation window and candidate settings.
        resample_pair: Returns the primary bars of a timeframe; used only without ``blocks``.
        align_blocks: Causally aligns higher-timeframe blocks onto ``features``.
        timeframe_list: Configured structure timeframes.
        enabled: Feature-block switch.
        default_timeframes: Timeframes used when the configuration names none.
        blocks: Precomputed block frames keyed by ``"M1"`` and by each higher timeframe. When None,
            each block is computed inline with the same functions.

    Returns:
        The feature frame, the two-column M1 level frame (None without a feature config), and the
        per-timeframe level frames used by the PO3 and distance stages.
    """
    if feature_config is None:
        return features, None, {}

    m1_block = (
        blocks["M1"]
        if blocks is not None and "M1" in blocks
        else m1_structure_block(primary, m1_structure_params(cfg))
    )
    structure = m1_block[list(LEVEL_COLUMNS)]
    features = pd.concat([features, m1_block], axis=1)

    mtf_levels: dict[str, pd.DataFrame] = {}
    if not enabled(feature_config, "structure", False):
        return features, structure, mtf_levels

    structure_blocks: dict[str, pd.DataFrame] = {}
    # Validate the candidate settings before any block is built, as the stage always has.
    candidate_count(cfg)
    for timeframe in timeframe_list(feature_config, "structure", default_timeframes):
        tf = str(timeframe)
        if tf == "M1":
            continue
        if blocks is not None:
            if tf not in blocks:
                continue
            block = blocks[tf]
        else:
            timeframe_bars, _ = resample_pair(tf)
            if timeframe_bars.empty:
                continue
            block = htf_structure_block(timeframe_bars, htf_structure_params(tf, cfg))
        mtf_levels[tf] = block.drop(columns=list(BOS_COLUMNS))
        structure_blocks[tf] = block

    if structure_blocks:
        features = align_blocks(features, structure_blocks)
    return features, structure, mtf_levels


def htf_swing_distances(
    features: pd.DataFrame, close: pd.Series, timeframes: Sequence[str]
) -> pd.DataFrame:
    """Return the ATR-scaled distance from the M1 close to each higher-timeframe swing level.

    The M1 ATR(5) denominator is null where it is not positive, so the distance is null there.

    Args:
        features: Feature frame holding ``atr_5`` and each ``{TF}_last_swing_high/low`` column.
        close: M1 close prices aligned to ``features``.
        timeframes: Higher timeframes, in the order their columns are appended.

    Returns:
        Two columns per timeframe, high distance then low distance, in ``timeframes`` order.
    """
    atr5 = features["atr_5"].where(features["atr_5"] > 0)
    columns: dict[str, pd.Series] = {}
    for timeframe in timeframes:
        high = features[f"{timeframe}_last_swing_high"]
        low = features[f"{timeframe}_last_swing_low"]
        columns[f"{timeframe}_dist_to_swing_high_atr"] = (high - close) / atr5
        columns[f"{timeframe}_dist_to_swing_low_atr"] = (close - low) / atr5
    return pd.DataFrame(columns, index=features.index)


__all__ = [
    "append_structure_features",
    "candidate_count",
    "htf_structure_block",
    "htf_structure_params",
    "htf_swing_distances",
    "m1_structure_block",
    "m1_structure_params",
    "observation_window",
]
