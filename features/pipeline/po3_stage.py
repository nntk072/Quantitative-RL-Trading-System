"""PO3 and IFVG state feature assembly after market context is available."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from features.context.liquidity import detect_bos, detect_liquidity_sweeps
from features.pipeline.po3_stage_nodes import (
    asian_range_columns,
    build_ifvg_config,
    htf_sweep_nodes,
    ifvg_params,
    ifvg_stage,
    mtf_state_block,
)
from features.pipeline.stage_nodes import StageRunner, select_columns, unprefix
from features.po3.ifvg_state import build_po3_ifvg_state
from features.po3.po3_phase_state import (
    build_distribution_after_ifvg,
    build_po3_state,
)
from features.technical.structure import detect_session_levels, structure_levels
from market_data.transforms.resample import resample

_MTF_STATE_TFS = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")

AlignBlocks = Callable[[pd.DataFrame, dict[str, pd.DataFrame]], pd.DataFrame]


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
    stages: StageRunner | None = None,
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
        stages: Stage runner; the direct computation when omitted.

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
    runner = StageRunner() if stages is None else stages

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
        sweeps, sweep_audit = htf_sweep_nodes(primary, reference_timeframes, stages=runner)
    elif reference_mode == "m1_legacy":
        sweeps = runner.run(
            "M1.strategy_sweeps",
            index=primary.index,
            sources={"bars": primary},
            params={"swing_period": swings, "reference_mode": "m1_legacy"},
            compute=lambda: detect_liquidity_sweeps(primary, swing_period=swings),
        )
    else:
        raise ValueError(
            "features.po3_reference_mode must be 'm1_legacy' or 'htf_confirmed', "
            f"got {reference_mode!r}"
        )

    if structure is not None:
        bos_levels = structure
    else:
        bos_levels = structure_levels(primary, swing_period=swings)[
            ["last_swing_high", "last_swing_low"]
        ]
    bos = runner.run(
        "M1.strategy_bos",
        index=primary.index,
        sources={"bars": primary, "levels": bos_levels},
        params={},
        compute=lambda: detect_bos(primary, bos_levels),
    )
    phase_mode = str(getattr(feature_config, "po3_phase_mode", "legacy"))
    if phase_mode not in {"legacy", "reclaim_then_ifvg"}:
        raise ValueError(
            f"features.po3_phase_mode must be 'legacy' or 'reclaim_then_ifvg', got {phase_mode!r}"
        )
    ifvg_config = build_ifvg_config(cfg, feature_config)
    ifvg_mtf_on = enabled("ifvg_mtf", False)
    ifvg_tf_bars: dict[str, pd.DataFrame] = {}
    if ifvg_mtf_on:
        for timeframe in htf_list("ifvg_mtf", _MTF_STATE_TFS):
            if timeframe == "M1":
                continue
            ifvg_tf_bars[timeframe] = resample_pair(timeframe)
    ifvg_block = runner.run(
        "M1.strategy_ifvg",
        index=primary.index,
        sources={"bars": primary, **{f"bars:{tf}": frame for tf, frame in ifvg_tf_bars.items()}},
        params={
            "ifvg": ifvg_params(ifvg_config),
            "aligned": ifvg_mtf_on,
            "timeframes": list(ifvg_tf_bars),
            "scheduled_closes": dict(scheduled_closes),
            "session_start": session_start,
        },
        compute=lambda: ifvg_stage(
            primary,
            ifvg_config,
            ifvg_tf_bars,
            scheduled_closes=scheduled_closes,
            session_start=session_start,
            aligned=ifvg_mtf_on,
        ),
    )
    zones = unprefix(ifvg_block, "zone|")
    state_ifvg_zones = unprefix(ifvg_block, "state|")
    ifvg_mtf_blocks = unprefix(ifvg_block, "mtf|")

    max_ifvg_age_bars = int(
        (OmegaConf.select(cfg, "strategy.ifvg.max_age_bars") if cfg else None) or 50
    )
    if phase_mode == "reclaim_then_ifvg":
        po3_state = runner.run(
            "M1.strategy_po3",
            index=primary.index,
            sources={"bars": primary, "sweeps": sweeps, "ifvg": state_ifvg_zones},
            params={"phase_mode": phase_mode, "max_ifvg_age_bars": max_ifvg_age_bars},
            compute=lambda: build_po3_ifvg_state(
                primary, sweeps, state_ifvg_zones, max_ifvg_age_bars=max_ifvg_age_bars
            ),
        )
    else:
        po3_state = runner.run(
            "M1.strategy_po3",
            index=primary.index,
            sources={"bars": primary, "sweeps": sweeps, "levels": levels},
            params={"phase_mode": phase_mode, "max_ifvg_age_bars": max_ifvg_age_bars},
            compute=lambda: build_po3_state(primary, sweeps, levels),
        )

    bull_confirmation = state_ifvg_zones["ifvg_bull_confirmed"].to_numpy(dtype=float)
    bear_confirmation = state_ifvg_zones["ifvg_bear_confirmed"].to_numpy(dtype=float)
    zone_columns = [column for column in zones.columns if not str(column).endswith("_confirmed")]
    features = pd.concat([features, sweeps, bos, po3_state, zones[zone_columns]], axis=1)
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

    asian_inputs = select_columns(
        features,
        (
            "asian_high",
            "asian_low",
            "atr_5",
            "po3_manipulation_low",
            "po3_manipulation_high",
        ),
    )
    asian_block = runner.run(
        "M1.strategy_levels",
        index=primary.index,
        sources={"levels": asian_inputs, "close": primary["close"].to_frame("close")},
        params={},
        compute=lambda: asian_range_columns(primary, asian_inputs),
    )
    features = pd.concat([features, asian_block], axis=1)

    if enabled("po3_state_mtf", False):
        po3_mtf_blocks: dict[str, pd.DataFrame] = {}
        for timeframe in htf_list("po3_state_mtf", _MTF_STATE_TFS):
            if timeframe == "M1":
                continue
            timeframe_bars = resample_pair(timeframe)
            if timeframe_bars.empty:
                continue
            cached_levels = mtf_sweep_levels.get(timeframe)
            po3_levels = (
                cached_levels
                if cached_levels is not None and len(cached_levels) == len(timeframe_bars)
                else detect_session_levels(timeframe_bars)
            )
            po3_mtf_blocks[timeframe] = mtf_state_block(
                runner,
                timeframe,
                timeframe_bars,
                po3_levels,
                ifvg_config,
                swing_period=swings,
                phase_mode=phase_mode,
                max_ifvg_age_bars=max_ifvg_age_bars,
            )
        if po3_mtf_blocks:
            features = align_blocks(features, po3_mtf_blocks)

    if phase_mode == "legacy":
        distribution = runner.run(
            "M1.strategy_po3_after_ifvg",
            index=primary.index,
            sources={
                "po3": po3_state[
                    [
                        "po3_distribution_direction",
                        "po3_manipulation_active",
                        "po3_manipulation_direction",
                    ]
                ],
                "ifvg": state_ifvg_zones[["ifvg_bull_confirmed", "ifvg_bear_confirmed"]],
            },
            params={},
            compute=lambda: pd.DataFrame(
                {
                    "po3_distribution_after_ifvg": build_distribution_after_ifvg(
                        po3_state["po3_distribution_direction"].to_numpy(dtype=float),
                        po3_state["po3_manipulation_active"].to_numpy(dtype=float),
                        po3_state["po3_manipulation_direction"].to_numpy(dtype=float),
                        bull_confirmation,
                        bear_confirmation,
                    )
                },
                index=primary.index,
            ),
        )
        features = pd.concat([features, distribution], axis=1)
    return features, sweep_audit


__all__ = ["append_po3_state_features"]
