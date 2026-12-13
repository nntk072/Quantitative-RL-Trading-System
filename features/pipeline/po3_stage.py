"""PO3 and IFVG state feature assembly after market context is available."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from features.context.liquidity import detect_bos, detect_liquidity_sweeps
from features.po3.ifvg_detection import IFVGConfig
from features.po3.ifvg_state import build_po3_ifvg_state
from features.po3.po3_phase_state import (
    align_ifvg_zone_timeframes,
    build_distribution_after_ifvg,
    build_ifvg_zone_features,
    build_po3_state,
)
from features.technical.htf_sweeps import detect_confirmed_htf_sweeps
from features.technical.structure import detect_session_levels, structure_levels
from market_data.transforms.align import timeframe_close_times
from market_data.transforms.resample import resample

_MTF_STATE_TFS = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")

AlignBlocks = Callable[[pd.DataFrame, dict[str, pd.DataFrame]], pd.DataFrame]


def _build_po3_timeframe_state(
    bars: pd.DataFrame,
    sweeps: pd.DataFrame,
    levels: pd.DataFrame,
    ifvg_zones: pd.DataFrame,
    *,
    phase_mode: str,
    max_ifvg_age_bars: int,
) -> pd.DataFrame:
    """Build one source-timeframe PO3 state with its IFVG-qualified flag.

    Args:
        bars: OHLC bars for one source timeframe.
        sweeps: Confirmed liquidity-sweep events aligned to the bars.
        levels: Structural price levels for standard PO3 phase detection.
        ifvg_zones: IFVG zone state used to qualify distribution.
        phase_mode: PO3 lifecycle variant to construct.
        max_ifvg_age_bars: Maximum age of an IFVG zone eligible for qualification.

    Returns:
        PO3 state frame with IFVG-qualified distribution fields.
    """
    if phase_mode == "reclaim_then_ifvg":
        return build_po3_ifvg_state(
            bars,
            sweeps,
            ifvg_zones,
            max_ifvg_age_bars=max_ifvg_age_bars,
        )

    state = build_po3_state(bars, sweeps, levels)
    state["po3_distribution_after_ifvg"] = build_distribution_after_ifvg(
        state["po3_distribution_direction"].to_numpy(dtype=float),
        state["po3_manipulation_active"].to_numpy(dtype=float),
        state["po3_manipulation_direction"].to_numpy(dtype=float),
        ifvg_zones["ifvg_bull_confirmed"].to_numpy(dtype=float),
        ifvg_zones["ifvg_bear_confirmed"].to_numpy(dtype=float),
    )
    return state


def append_po3_state_features(
    primary: pd.DataFrame,
    features: pd.DataFrame,
    *,
    feature_config: Any,
    cfg: DictConfig | None,
    primary_timeframes: dict[str, pd.DataFrame],
    scheduled_closes: dict[str, str],
    session_start: str,
    levels: pd.DataFrame,
    structure: pd.DataFrame | None,
    mtf_sweep_levels: dict[str, pd.DataFrame],
    align_blocks: AlignBlocks,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append configured PO3/IFVG state and return its optional sweep audit.

    Does nothing unless ``include_strategy_state`` is set. Higher-timeframe IFVG zones become
    available only at their source bar's close time, using forward alignment and no backward fill.
    Resampled primary bars are cached in ``primary_timeframes``, which is updated in place.

    Args:
        primary: Primary-instrument M1 bars.
        features: Feature matrix built so far; it is not modified.
        feature_config: Feature configuration; ``include_strategy_state``, ``po3_reference_mode``,
            ``po3_phase_mode`` and the MTF blocks are read. ``None`` skips the stage.
        cfg: Run configuration for IFVG thresholds and ``strategy.ifvg.max_age_bars``, or ``None``.
        primary_timeframes: Cache of primary bars by timeframe; filled in place on demand.
        scheduled_closes: Mapping of local date to scheduled NY close time, used for bar close
            times.
        session_start: ``HH:MM`` session start used for bar close times.
        levels: Session-level frame used for standard PO3 phase detection.
        structure: M1 swing-level frame, or ``None`` to recompute it.
        mtf_sweep_levels: Cached per-timeframe session levels; used only when the row count matches.
        align_blocks: Aligns per-timeframe blocks onto the primary index.

    Returns:
        ``(features with the sweep, BOS, PO3 and IFVG columns appended, sweep audit frame)``. The
        audit
        frame is empty unless the reference mode is ``htf_confirmed``.

    Raises:
        ValueError: If ``features.po3_reference_mode`` is not ``m1_legacy`` or ``htf_confirmed``, or
            ``features.po3_phase_mode`` is not ``legacy`` or ``reclaim_then_ifvg``.
    """
    sweep_audit = pd.DataFrame()
    if feature_config is None or not bool(getattr(feature_config, "include_strategy_state", False)):
        return features, sweep_audit

    def primary_tf_bars(timeframe: str) -> pd.DataFrame:
        """Return cached primary bars or derive them for the requested timeframe.

        Args:
            timeframe: Market timeframe label used by the feature configuration.

        Returns:
            Primary-symbol bars at that timeframe.
        """
        key = str(timeframe).upper()
        frame = primary_timeframes.get(key)
        if frame is None:
            frame = primary if key == "M1" else resample(primary, key)  # type: ignore[arg-type]
            primary_timeframes[key] = frame
        return frame

    def htf_list(key: str, default: tuple[str, ...]) -> list[str]:
        """Resolve configured higher-timeframe names with a fallback list.

        Args:
            key: Feature configuration block or legacy timeframe key.
            default: Timeframes used when the configured list is absent or empty.

        Returns:
            Configured timeframe labels in their declared order.
        """
        block = getattr(feature_config, key, None)
        configured = (
            block.timeframes
            if block is not None and hasattr(block, "timeframes")
            else getattr(feature_config, f"{key}_timeframes", None)
        )
        if configured is None:
            return list(default)
        timeframes = [str(value) for value in list(configured)]
        return timeframes or list(default)

    def enabled(key: str, default: bool) -> bool:
        """Resolve a feature block's enabled flag and its legacy fallback.

        Args:
            key: Feature configuration block name.
            default: Value used when no enabled flag is declared.

        Returns:
            Whether the configured feature block is enabled.
        """
        block = getattr(feature_config, key, None)
        if block is not None and hasattr(block, "enabled"):
            return bool(block.enabled)
        value = getattr(feature_config, f"{key}_enabled", None)
        return bool(value) if value is not None else default

    def resample_pair(timeframe: str) -> pd.DataFrame:
        """Return cached primary bars or resample them for one timeframe.

        Args:
            timeframe: Target market timeframe label.

        Returns:
            Resampled primary-symbol OHLC bars.
        """
        key = str(timeframe).upper()
        frame = primary_timeframes.get(key)
        if frame is None:
            frame = resample(primary, key)  # type: ignore[arg-type]
            primary_timeframes[key] = frame
        return frame

    swings = int(getattr(feature_config, "smt_swing_period", 5))
    reference_mode = str(getattr(feature_config, "po3_reference_mode", "m1_legacy"))
    if reference_mode == "htf_confirmed":
        reference_timeframes = tuple(htf_list("po3_reference", ("M5", "M15", "H1")))
        sweeps, sweep_audit = detect_confirmed_htf_sweeps(
            primary,
            timeframes=reference_timeframes,
            return_audit=True,
        )
    elif reference_mode == "m1_legacy":
        sweeps = detect_liquidity_sweeps(primary, swing_period=swings)
    else:
        raise ValueError(
            "features.po3_reference_mode must be 'm1_legacy' or 'htf_confirmed', "
            f"got {reference_mode!r}"
        )

    bos = (
        detect_bos(primary, structure)
        if structure is not None
        else detect_bos(
            primary,
            structure_levels(primary, swing_period=swings)[["last_swing_high", "last_swing_low"]],
        )
    )
    phase_mode = str(getattr(feature_config, "po3_phase_mode", "legacy"))
    if phase_mode not in {"legacy", "reclaim_then_ifvg"}:
        raise ValueError(
            f"features.po3_phase_mode must be 'legacy' or 'reclaim_then_ifvg', got {phase_mode!r}"
        )
    close_threshold = (
        OmegaConf.select(cfg, "strategy.ifvg.close_through_threshold") if cfg else None
    )
    gap_reaction_buffer = (
        OmegaConf.select(cfg, "features.gap_reaction_buffer_fraction") if cfg else None
    )
    configured_buffer_enabled = (
        OmegaConf.select(cfg, "features.gap_reaction_buffer_enabled") if cfg else None
    )
    gap_reaction_buffer_enabled = (
        True if configured_buffer_enabled is None else bool(configured_buffer_enabled)
    )
    inverse_opposing = bool(
        (OmegaConf.select(cfg, "strategy.ifvg.require_opposing_fvg") if cfg else False) or False
    )
    ifvg_config = IFVGConfig(
        close_through_threshold=(
            float(gap_reaction_buffer)
            if gap_reaction_buffer is not None
            else float(close_threshold)
            if close_threshold is not None
            else 0.1
        ),
        inverse_opposing_fvg=inverse_opposing,
        close_through_buffer_enabled=gap_reaction_buffer_enabled,
    )
    ifvg_zones = build_ifvg_zone_features(primary, ifvg_config=ifvg_config)
    state_ifvg_zones = ifvg_zones.copy()
    state_ifvg_zones["_ifvg_bull_confirmation_tf_code"] = np.where(
        state_ifvg_zones["ifvg_bull_confirmed"] > 0.0, 1.0, 0.0
    )
    state_ifvg_zones["_ifvg_bear_confirmation_tf_code"] = np.where(
        state_ifvg_zones["ifvg_bear_confirmed"] > 0.0, 1.0, 0.0
    )
    higher_ifvg: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    ifvg_mtf_blocks = pd.DataFrame(index=primary.index)
    if enabled("ifvg_mtf", False):
        for timeframe in htf_list("ifvg_mtf", _MTF_STATE_TFS):
            if timeframe == "M1":
                continue
            timeframe_bars = resample_pair(timeframe)
            if timeframe_bars.empty:
                continue
            higher_ifvg[timeframe] = (
                timeframe_bars,
                build_ifvg_zone_features(timeframe_bars, ifvg_config=ifvg_config),
            )
        state_ifvg_zones, ifvg_mtf_blocks = align_ifvg_zone_timeframes(
            primary,
            ifvg_zones,
            higher_ifvg,
            availability_times={
                timeframe: timeframe_close_times(
                    timeframe_bars, timeframe, scheduled_closes, session_start
                )
                for timeframe, (timeframe_bars, _) in higher_ifvg.items()
            },
        )

    if phase_mode == "reclaim_then_ifvg":
        po3_state = build_po3_ifvg_state(
            primary,
            sweeps,
            state_ifvg_zones,
            max_ifvg_age_bars=int(
                (OmegaConf.select(cfg, "strategy.ifvg.max_age_bars") if cfg else None) or 50
            ),
        )
    else:
        po3_state = build_po3_state(primary, sweeps, levels)

    bull_confirmation = state_ifvg_zones["ifvg_bull_confirmed"].to_numpy(dtype=float)
    bear_confirmation = state_ifvg_zones["ifvg_bear_confirmed"].to_numpy(dtype=float)
    zone_columns = [
        column for column in ifvg_zones.columns if not str(column).endswith("_confirmed")
    ]
    features = pd.concat([features, sweeps, bos, po3_state, ifvg_zones[zone_columns]], axis=1)
    features["ifvg_bull_confirmed"] = bull_confirmation
    features["ifvg_bear_confirmed"] = bear_confirmation
    features["ifvg_bull_confirmation_tf_code"] = state_ifvg_zones[
        "_ifvg_bull_confirmation_tf_code"
    ].to_numpy(dtype=float)
    features["ifvg_bear_confirmation_tf_code"] = state_ifvg_zones[
        "_ifvg_bear_confirmation_tf_code"
    ].to_numpy(dtype=float)
    if not ifvg_mtf_blocks.empty:
        features = pd.concat([features, ifvg_mtf_blocks], axis=1)

    atr5 = features["atr_5"].where(features["atr_5"] > 0)
    features["asian_range"] = features["asian_high"] - features["asian_low"]
    features["price_to_asian_high_atr"] = (features["asian_high"] - primary["close"]) / atr5
    features["price_to_asian_low_atr"] = (primary["close"] - features["asian_low"]) / atr5
    features["manipulation_low_distance_atr"] = (
        primary["close"] - features["po3_manipulation_low"]
    ) / atr5
    features["manipulation_high_distance_atr"] = (
        features["po3_manipulation_high"] - primary["close"]
    ) / atr5

    if enabled("po3_state_mtf", False):
        po3_mtf_blocks: dict[str, pd.DataFrame] = {}
        max_ifvg_age_bars = int(
            (OmegaConf.select(cfg, "strategy.ifvg.max_age_bars") if cfg else None) or 50
        )
        for timeframe in htf_list("po3_state_mtf", _MTF_STATE_TFS):
            if timeframe == "M1":
                continue
            timeframe_bars = resample_pair(timeframe)
            if timeframe_bars.empty:
                continue
            timeframe_sweeps = detect_liquidity_sweeps(timeframe_bars, swing_period=swings)
            cached_levels = mtf_sweep_levels.get(timeframe)
            po3_levels = (
                cached_levels
                if cached_levels is not None and len(cached_levels) == len(timeframe_bars)
                else detect_session_levels(timeframe_bars)
            )
            timeframe_ifvg_zones = (
                higher_ifvg[timeframe][1]
                if timeframe in higher_ifvg
                else build_ifvg_zone_features(timeframe_bars, ifvg_config=ifvg_config)
            )
            po3_mtf_blocks[timeframe] = _build_po3_timeframe_state(
                timeframe_bars,
                timeframe_sweeps,
                po3_levels,
                timeframe_ifvg_zones,
                phase_mode=phase_mode,
                max_ifvg_age_bars=max_ifvg_age_bars,
            )
        if po3_mtf_blocks:
            features = align_blocks(features, po3_mtf_blocks)

    if phase_mode == "legacy":
        features["po3_distribution_after_ifvg"] = build_distribution_after_ifvg(
            po3_state["po3_distribution_direction"].to_numpy(dtype=float),
            po3_state["po3_manipulation_active"].to_numpy(dtype=float),
            po3_state["po3_manipulation_direction"].to_numpy(dtype=float),
            bull_confirmation,
            bear_confirmation,
        )
    return features, sweep_audit


__all__ = ["append_po3_state_features"]
