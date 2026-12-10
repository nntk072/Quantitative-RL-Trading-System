"""Stage nodes of the PO3, IFVG and PO3-tag stages of ``build_features``.

CAUSAL-FEATURE-GRAPH items 3 and 11. The PO3 phase tag, the full HTF FVG to LTF IFVG entry triggers,
the IFVG zone stage with its higher-timeframe alignment, the PO3 state of each higher timeframe and the
asian-range distances are computed through ``StageRunner.run``, so each is keyed by its sources and
parameters. The computations are the batch functions of ``features.po3`` and the PO3 stage helpers,
unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from features.context.liquidity import detect_liquidity_sweeps
from features.pipeline.stage_nodes import StageRunner, new_columns
from features.po3.entries import build_po3_phase_features
from features.po3.ifvg_detection import IFVGConfig
from features.po3.ifvg_state import build_po3_ifvg_state
from features.po3.po3_phase_state import (
    align_ifvg_zone_timeframes,
    build_distribution_after_ifvg,
    build_ifvg_zone_features,
    build_po3_state,
)
from features.po3.trigger_rules import detect_po3_entries
from features.technical.htf_sweeps import detect_confirmed_htf_sweeps
from market_data.transforms.align import timeframe_close_times

PO3_TRIGGER_CODE: Mapping[str, int] = {"": 0, "retest": 1, "close_through": 2, "ltf_fvg": 3}


def po3_tag_columns(
    primary_index: pd.Index, *, session_start: str, session_end: str, stages: StageRunner
) -> pd.DataFrame:
    """Return the PO3 time-of-day phase tag on the primary index.

    Args:
        primary_index: Primary M1 index.
        session_start: Session start text the phase is measured from.
        session_end: Session end text.
        stages: Stage runner.

    Returns:
        The ``po3_phase`` and ``session_progress`` columns.
    """
    index = pd.DatetimeIndex(primary_index)
    return stages.run(
        "M1.po3_tag",
        index=index,
        sources={"index": pd.DataFrame(index=index)},
        params={"session_start": session_start, "session_end": session_end},
        compute=lambda: build_po3_phase_features(
            index, session_start=session_start, session_end=session_end
        ),
    )


def po3_full_columns(
    primary: pd.DataFrame,
    *,
    htf: str,
    ltf: str,
    htf_bars: pd.DataFrame,
    ltf_bars: pd.DataFrame,
    scheduled_closes: dict[str, str],
    session_start: str,
    stages: StageRunner,
) -> pd.DataFrame:
    """Return the full HTF FVG to LTF IFVG entry triggers, with the trigger type encoded as a code.

    Args:
        primary: Primary M1 bars.
        htf: Higher timeframe label of the FVG.
        ltf: Lower timeframe label of the IFVG confirmation.
        htf_bars: Bars of ``htf``.
        ltf_bars: Bars of ``ltf``.
        scheduled_closes: Scheduled session close map of the data configuration.
        session_start: Session start text used for the close-time availability.
        stages: Stage runner.

    Returns:
        ``entry_long``, ``entry_short`` and the numeric ``entry_trigger_type``.
    """

    def compute() -> pd.DataFrame:
        """Detect the entries from the three frames and encode the trigger type.

        Returns:
            The three entry columns on the primary index.
        """
        signals = detect_po3_entries(
            primary,
            htf=htf,
            primary_tf=ltf,
            timeframe_bars={htf: htf_bars, ltf: ltf_bars},
            availability_times={
                htf: timeframe_close_times(htf_bars, htf, scheduled_closes, session_start),
                ltf: timeframe_close_times(ltf_bars, ltf, scheduled_closes, session_start),
            },
        )
        entries = signals[["entry_long", "entry_short", "entry_trigger_type"]].copy()
        entries["entry_trigger_type"] = (
            entries["entry_trigger_type"].map(PO3_TRIGGER_CODE).fillna(0.0).astype("float64")
        )
        return entries

    return stages.run(
        "M1.po3_full",
        index=primary.index,
        sources={"primary": primary, "htf": htf_bars, "ltf": ltf_bars},
        params={
            "htf": htf,
            "ltf": ltf,
            "scheduled_closes": dict(scheduled_closes),
            "session_start": session_start,
        },
        compute=compute,
    )


def build_po3_timeframe_state(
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


def build_ifvg_config(cfg: DictConfig | None, feature_config: Any) -> IFVGConfig:
    """Return the IFVG configuration of the PO3 state stage.

    Args:
        cfg: Run configuration, or None.
        feature_config: The ``features`` configuration node.

    Returns:
        The IFVG configuration the zones and the lifecycle use.
    """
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
    return IFVGConfig(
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


def ifvg_params(ifvg_config: IFVGConfig) -> dict[str, Any]:
    """Return the IFVG configuration as the parameters of a node key.

    Args:
        ifvg_config: The IFVG configuration.

    Returns:
        JSON-serializable parameters of the configuration.
    """
    return {
        "close_through_threshold": float(ifvg_config.close_through_threshold),
        "inverse_opposing_fvg": bool(ifvg_config.inverse_opposing_fvg),
        "close_through_buffer_enabled": bool(ifvg_config.close_through_buffer_enabled),
    }


def ifvg_stage(
    primary: pd.DataFrame,
    ifvg_config: IFVGConfig,
    tf_bars: dict[str, pd.DataFrame],
    *,
    scheduled_closes: dict[str, str],
    session_start: str,
    aligned: bool,
) -> pd.DataFrame:
    """Compute the M1 IFVG zones, their confirmations and the aligned higher-timeframe zones.

    Args:
        primary: Primary M1 bars.
        ifvg_config: IFVG configuration.
        tf_bars: Higher-timeframe bars of the IFVG MTF block, by timeframe; empty when it is off.
        scheduled_closes: Scheduled session close map.
        session_start: Session start text for the close-time availability.
        aligned: Whether the IFVG MTF block is enabled.

    Returns:
        One frame with the M1 zone columns under ``zone|``, the state (zones with confirmations and
        confirmation codes, aligned when the MTF block is on) under ``state|``, and the aligned MTF
        zone columns under ``mtf|``.
    """
    ifvg_zones = build_ifvg_zone_features(primary, ifvg_config=ifvg_config)
    state_ifvg_zones = ifvg_zones.copy()
    state_ifvg_zones["_ifvg_bull_confirmation_tf_code"] = np.where(
        state_ifvg_zones["ifvg_bull_confirmed"] > 0.0, 1.0, 0.0
    )
    state_ifvg_zones["_ifvg_bear_confirmation_tf_code"] = np.where(
        state_ifvg_zones["ifvg_bear_confirmed"] > 0.0, 1.0, 0.0
    )
    ifvg_mtf_blocks = pd.DataFrame(index=primary.index)
    if aligned:
        higher_ifvg: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        for timeframe, timeframe_bars in tf_bars.items():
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
    parts = [
        ifvg_zones.add_prefix("zone|"),
        state_ifvg_zones.add_prefix("state|"),
        ifvg_mtf_blocks.add_prefix("mtf|"),
    ]
    return pd.concat(parts, axis=1)


def mtf_state_block(
    runner: StageRunner,
    timeframe: str,
    timeframe_bars: pd.DataFrame,
    po3_levels: pd.DataFrame,
    ifvg_config: IFVGConfig,
    *,
    swing_period: int,
    phase_mode: str,
    max_ifvg_age_bars: int,
) -> pd.DataFrame:
    """Run the PO3 state of one higher timeframe as a node.

    Args:
        runner: Stage runner.
        timeframe: Uppercase timeframe label.
        timeframe_bars: Bars of the timeframe.
        po3_levels: Session levels of the timeframe.
        ifvg_config: IFVG configuration of the zones the state qualifies distribution with.
        swing_period: Swing period of the sweep detector.
        phase_mode: PO3 lifecycle variant.
        max_ifvg_age_bars: Maximum age of an IFVG zone eligible for qualification.

    Returns:
        The PO3 state of the timeframe on its own bars.
    """

    def compute() -> pd.DataFrame:
        """Compute the PO3 state of the timeframe from its bars.

        Returns:
            The PO3 state frame.
        """
        return build_po3_timeframe_state(
            timeframe_bars,
            detect_liquidity_sweeps(timeframe_bars, swing_period=swing_period),
            po3_levels,
            build_ifvg_zone_features(timeframe_bars, ifvg_config=ifvg_config),
            phase_mode=phase_mode,
            max_ifvg_age_bars=max_ifvg_age_bars,
        )

    return runner.run(
        f"{timeframe}.po3_mtf",
        index=timeframe_bars.index,
        sources={"bars": timeframe_bars, "levels": po3_levels},
        params={
            "swing_period": int(swing_period),
            "phase_mode": phase_mode,
            "max_ifvg_age_bars": int(max_ifvg_age_bars),
            "ifvg": ifvg_params(ifvg_config),
        },
        compute=compute,
    )


def asian_range_columns(primary: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    """Return the asian range and the ATR distances of the PO3 manipulation extremes.

    Args:
        primary: Primary M1 bars; the close is read from them.
        levels: Asian session levels, ATR(5) and the PO3 manipulation extremes.

    Returns:
        The five columns the stage adds, in order.
    """
    work = levels.copy()
    atr5 = work["atr_5"].where(work["atr_5"] > 0)
    work["asian_range"] = work["asian_high"] - work["asian_low"]
    work["price_to_asian_high_atr"] = (work["asian_high"] - primary["close"]) / atr5
    work["price_to_asian_low_atr"] = (primary["close"] - work["asian_low"]) / atr5
    work["manipulation_low_distance_atr"] = (primary["close"] - work["po3_manipulation_low"]) / atr5
    work["manipulation_high_distance_atr"] = (
        work["po3_manipulation_high"] - primary["close"]
    ) / atr5
    return new_columns(work, levels)


def htf_sweep_nodes(
    primary: pd.DataFrame, timeframes: Sequence[str], *, stages: StageRunner
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the ``htf_confirmed`` M1 sweep features and their audit, each a node of its own.

    The detector (``detect_confirmed_htf_sweeps``) makes one pass that yields both outputs. The sweep
    features are aligned to the bar index and are the node ``M1.strategy_sweeps``. The audit lists every
    crossed reference, so its length is the number of crossings and it cannot sit on the bar index; it
    is the sidecar node ``M1.strategy_htf_sweep_audit`` with its own key, length and dtypes. The
    detector runs at most once per call, and only when either node is missing from the store.

    Args:
        primary: Primary M1 bars the detector reads.
        timeframes: Configured higher timeframes whose confirmed pivots are swept.
        stages: Stage runner; the direct batch computation when it has no store.

    Returns:
        The sweep feature frame on ``primary.index`` and the audit row table.
    """
    detected: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def detect() -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run the detector once per call and return its features and audit.

        Returns:
            The aligned sweep features and the crossed-reference audit.
        """
        if not detected:
            detected["out"] = detect_confirmed_htf_sweeps(
                primary, timeframes=tuple(timeframes), return_audit=True
            )
        return detected["out"]

    params = {"reference_mode": "htf_confirmed", "timeframes": [str(tf) for tf in timeframes]}
    sweeps = stages.run(
        "M1.strategy_sweeps",
        index=primary.index,
        sources={"bars": primary},
        params=params,
        compute=lambda: detect()[0],
    )
    audit = stages.run_sidecar(
        "M1.strategy_htf_sweep_audit",
        sources={"bars": primary},
        params=params,
        compute=lambda: detect()[1],
    )
    return sweeps, audit


__all__ = [
    "PO3_TRIGGER_CODE",
    "asian_range_columns",
    "build_ifvg_config",
    "build_po3_timeframe_state",
    "htf_sweep_nodes",
    "ifvg_params",
    "ifvg_stage",
    "mtf_state_block",
    "po3_full_columns",
    "po3_tag_columns",
]
