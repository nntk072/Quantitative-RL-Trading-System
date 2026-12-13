"""Block jobs for the per-timeframe feature blocks that ``build_features`` computes from bars alone.

Each factory returns a :class:`BlockJob` whose compute function is the same call the sequential
builder made inline before this change, with its arguments captured per job. Every value the call
reads is also recorded in ``params``, so the storage key covers it. The sweep and PD blocks differ
from the rest only in their sources: the PD distance also reads the M1 ATR(5).
"""

from __future__ import annotations

import pandas as pd
from omegaconf import DictConfig

from features.context.liquidity import detect_liquidity_sweeps
from features.context.order_blocks import build_order_block_features
from features.context.premium_discount import build_htf_pd_distance_features
from features.context.smt import smt_divergence
from features.context.swing_retracement import build_swing_retracement_features
from features.pipeline.block_node_store import BlockJob
from features.pipeline.structure_stage import (
    htf_structure_block,
    htf_structure_params,
    m1_structure_block,
    m1_structure_params,
)
from features.po3.fvg import build_fvg_zone_features
from features.po3.fvg_detection import FVGConfig
from features.technical.streaming_swings import checked_swing_engine, swing_frame
from features.technical.structure import (
    TIMEFRAME_CONFIG,
    detect_session_levels,
)


def fvg_job(
    tf: str,
    bars: pd.DataFrame,
    *,
    reaction_buffer_fraction: float,
    reaction_buffer_enabled: bool,
) -> BlockJob:
    """Declare the FVG/IFVG zone block of one timeframe.

    Args:
        tf: Uppercase timeframe label.
        bars: Bars of the timeframe.
        reaction_buffer_fraction: Reaction buffer as a fraction of the zone.
        reaction_buffer_enabled: Whether the reaction buffer is applied.

    Returns:
        The block job, named ``{tf}.fvg``.
    """
    params = {
        "reaction_buffer_fraction": float(reaction_buffer_fraction),
        "reaction_buffer_enabled": bool(reaction_buffer_enabled),
    }
    config = FVGConfig(
        reaction_buffer_fraction=reaction_buffer_fraction,
        reaction_buffer_enabled=reaction_buffer_enabled,
    )
    return BlockJob(
        name=f"{tf}.fvg",
        sources={"bars": bars},
        params=params,
        index=bars.index,
        compute=lambda: build_fvg_zone_features(bars, fvg_config=config),
    )


def order_block_job(
    tf: str,
    bars: pd.DataFrame,
    *,
    swing_period: int,
    impulse_atr: float,
    search_bars: int,
    max_age_bars: int,
) -> BlockJob:
    """Declare the order-block block of one timeframe.

    Args:
        tf: Uppercase timeframe label.
        bars: Bars of the timeframe.
        swing_period: Swing period of the order-block search.
        impulse_atr: Impulse size in ATR units.
        search_bars: Bars searched backward for the block.
        max_age_bars: Maximum age of an active block in bars.

    Returns:
        The block job, named ``{tf}.order_blocks``.
    """
    params = {
        "swing_period": int(swing_period),
        "impulse_atr": float(impulse_atr),
        "search_bars": int(search_bars),
        "max_age_bars": int(max_age_bars),
    }
    return BlockJob(
        name=f"{tf}.order_blocks",
        sources={"bars": bars},
        params=params,
        index=bars.index,
        compute=lambda: build_order_block_features(
            bars,
            swing_period=swing_period,
            impulse_atr=impulse_atr,
            search_bars=search_bars,
            max_age_bars=max_age_bars,
        ),
    )


def _tf_structure_config(tf: str) -> dict[str, float | int]:
    """Return the swing configuration of a timeframe, M1 when it has none.

    Args:
        tf: Timeframe label.

    Returns:
        The ``TIMEFRAME_CONFIG`` entry, falling back to M1 as the builder does.
    """
    return TIMEFRAME_CONFIG.get(str(tf), TIMEFRAME_CONFIG["M1"])


def liquidity_jobs(
    tf: str,
    bars: pd.DataFrame,
    *,
    swing_period: int,
    swing_engine: str = "batch",
) -> tuple[BlockJob, BlockJob]:
    """Declare the liquidity sweep block and the session levels of one timeframe.

    The sweep block is the sweeps followed by the swing event flags, both on the timeframe's own bars.
    The session levels are the ones the PO3 state stage reads for that timeframe.

    Args:
        tf: Uppercase timeframe label, not M1 (the caller skips M1).
        bars: Bars of the timeframe.
        swing_period: Swing period of the sweep detector.
        swing_engine: Engine of the swing events, ``"batch"`` (reference) or ``"streaming"``.

    Returns:
        The sweep job, named ``{tf}.liquidity_sweeps``, and the session-levels job, named
        ``{tf}.liquidity_session_levels``.
    """
    tf_config = _tf_structure_config(tf)
    left, right, atr_mult = (
        int(tf_config["left"]),
        int(tf_config["right"]),
        float(tf_config["atr_mult"]),
    )
    engine = checked_swing_engine(swing_engine)

    def sweep_block() -> pd.DataFrame:
        """Compute the sweeps and swing events of this timeframe.

        Returns:
            Sweep columns followed by the swing high and low event flags as floats.
        """
        sweeps = detect_liquidity_sweeps(bars, swing_period=swing_period)
        swings = swing_frame(bars, left=left, right=right, atr_mult=atr_mult, engine=engine)
        events = swings[["swing_high_event", "swing_low_event"]].astype(float)
        return pd.concat([sweeps, events], axis=1)

    sweep_params = {
        "swing_period": int(swing_period),
        "left": left,
        "right": right,
        "atr_mult": atr_mult,
        "swing_engine": engine,
    }
    sweep = BlockJob(
        name=f"{tf}.liquidity_sweeps",
        sources={"bars": bars},
        params=sweep_params,
        index=bars.index,
        compute=sweep_block,
    )
    levels = BlockJob(
        name=f"{tf}.liquidity_session_levels",
        sources={"bars": bars},
        params={},
        index=bars.index,
        compute=lambda: detect_session_levels(bars),
    )
    return sweep, levels


def entry_idea_job(
    tf: str,
    bars: pd.DataFrame,
    *,
    retracement_low: float,
    retracement_high: float,
    level_values: tuple[float, ...],
) -> BlockJob:
    """Declare the swing-retracement entry-idea block of one timeframe.

    Args:
        tf: Uppercase timeframe label.
        bars: Bars of the timeframe.
        retracement_low: Lower retracement bound.
        retracement_high: Upper retracement bound.
        level_values: Retracement levels, in column order.

    Returns:
        The block job, named ``{tf}.entry_ideas``.
    """
    tf_config = _tf_structure_config(tf)
    swing_period, atr_mult = int(tf_config["left"]), float(tf_config["atr_mult"])
    params = {
        "swing_period": swing_period,
        "atr_mult": atr_mult,
        "retracement_low": float(retracement_low),
        "retracement_high": float(retracement_high),
        "level_values": [float(value) for value in level_values],
    }
    return BlockJob(
        name=f"{tf}.entry_ideas",
        sources={"bars": bars},
        params=params,
        index=bars.index,
        compute=lambda: build_swing_retracement_features(
            bars,
            swing_period=swing_period,
            atr_mult=atr_mult,
            retracement_low=retracement_low,
            retracement_high=retracement_high,
            level_values=level_values,
        ),
    )


def smt_job(
    tf: str,
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    *,
    swing_period: int,
    corr_window: int,
) -> BlockJob:
    """Declare the SMT divergence block of one timeframe, from the primary and secondary bars.

    Args:
        tf: Uppercase timeframe label; ``M1`` names the unprefixed primary block.
        primary: Primary bars of the timeframe.
        secondary: Secondary (correlated) bars of the same timeframe.
        swing_period: SMT swing period.
        corr_window: Rolling correlation window.

    Returns:
        The block job, named ``{tf}.smt``, aligned to the primary bars.
    """
    params = {"swing_period": int(swing_period), "corr_window": int(corr_window)}
    return BlockJob(
        name=f"{tf}.smt",
        sources={"primary": primary, "secondary": secondary},
        params=params,
        index=primary.index,
        compute=lambda: smt_divergence(
            primary, secondary, swing_period=swing_period, corr_window=corr_window
        ),
    )


def htf_pd_distance_job(
    tf: str,
    bars: pd.DataFrame,
    atr_m1: pd.Series,
    *,
    swing_period: int,
    atr_mult: float,
) -> BlockJob:
    """Declare the premium/discount distance block of one higher timeframe.

    Args:
        tf: Uppercase timeframe label.
        bars: Bars of the timeframe.
        atr_m1: The M1 ATR(5) series the distances are scaled by.
        swing_period: Swing period of the range detector.
        atr_mult: ATR multiplier of the range detector.

    Returns:
        The block job, named ``{tf}.pd_distance``.
    """
    params = {"swing_period": int(swing_period), "atr_mult": float(atr_mult)}
    return BlockJob(
        name=f"{tf}.pd_distance",
        sources={"bars": bars, "atr_5": atr_m1.rename("atr_5").to_frame()},
        params=params,
        index=bars.index,
        compute=lambda: build_htf_pd_distance_features(
            bars, atr_m1, swing_period=swing_period, atr_mult=atr_mult
        ),
    )


def m1_structure_job(
    primary: pd.DataFrame, cfg: DictConfig | None, *, swing_engine: str = "batch"
) -> BlockJob:
    """Declare the M1 structure block: levels, swing features and swing history.

    Args:
        primary: Primary M1 bars.
        cfg: Run configuration, for the observation window.
        swing_engine: Engine of the swing frame, ``"batch"`` (reference) or ``"streaming"``.

    Returns:
        The block job, named ``M1.structure``.
    """
    params = {**m1_structure_params(cfg), "swing_engine": checked_swing_engine(swing_engine)}
    return BlockJob(
        name="M1.structure",
        sources={"primary": primary},
        params=params,
        index=primary.index,
        compute=lambda: m1_structure_block(primary, params),
    )


def htf_structure_job(
    tf: str, bars: pd.DataFrame, cfg: DictConfig | None, *, swing_engine: str = "batch"
) -> BlockJob:
    """Declare the structure block of one higher timeframe: retained levels and BOS flags.

    Args:
        tf: Uppercase timeframe label, not M1.
        bars: Bars of the timeframe.
        cfg: Run configuration, for the candidate settings.
        swing_engine: Engine of the zigzag, ``"batch"`` (reference) or ``"streaming"``.

    Returns:
        The block job, named ``{tf}.htf_structure``.
    """
    params = {**htf_structure_params(tf, cfg), "swing_engine": checked_swing_engine(swing_engine)}
    return BlockJob(
        name=f"{tf}.htf_structure",
        sources={"bars": bars},
        params=params,
        index=bars.index,
        compute=lambda: htf_structure_block(bars, params),
    )


__all__ = [
    "entry_idea_job",
    "fvg_job",
    "htf_pd_distance_job",
    "htf_structure_job",
    "liquidity_jobs",
    "m1_structure_job",
    "order_block_job",
    "smt_job",
]
