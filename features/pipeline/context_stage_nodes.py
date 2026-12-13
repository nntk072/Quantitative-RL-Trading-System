"""Stage nodes for the builder stages that compute from bars or from a few named feature columns.

CAUSAL-FEATURE-GRAPH items 3 and 11. Each function runs one inline stage of ``build_features`` through
``StageRunner.run``. The sources are exactly the frames the stage function reads, and the parameters
are the other values it reads, so the node key covers every input. The compute is the same call the
inline stage made. Each function returns only the columns the stage adds, in the order it adds them,
so the builder concatenates them where it previously appended them.

Declared node ids are the ``registry_nodes`` ids the stage fills: for example ``M1.pd_context`` fills
the three declared PD nodes. ``STAGE_DECLARED_NODES`` records that mapping.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from features.context.entry_ideas import ENTRY_IDEA_NAMES, build_entry_idea_features
from features.context.liquidity import detect_bos, detect_mss
from features.context.premium_discount import (
    build_pd_context_features,
    build_trader_context_features,
)
from features.pipeline.session_context_features import ensure_london_atr_distances
from features.pipeline.stage_nodes import StageRunner, new_columns, select_columns
from features.pipeline.structure_stage import htf_swing_distances

# Numeric encoding of detect_po3_entries' entry_trigger_type string column so the feature matrix
# stays homogeneous float (TradingEnv casts to float32).
# Columns the trader context reads; every other column it touches is derived from them.
TRADER_INPUTS: tuple[str, ...] = (
    "htf_day_bias",
    "ctx_in_discount",
    "ctx_in_premium",
    "po3_manipulation_active",
    "po3_manipulation_direction",
    "po3_distribution",
    "po3_distribution_direction",
    "po3_manipulation_end",
)
LONDON_INPUTS: tuple[str, ...] = ("london_high", "london_low", "atr_5")
LONDON_PD_PAIR: tuple[str, str] = ("ctx_london_high_dist_atr", "ctx_london_low_dist_atr")
# Columns the LTF BOS/MSS stack reads or may add; presence of the added ones is a parameter.
LTF_INPUTS: tuple[str, ...] = (
    "atr_5",
    "bos_up",
    "bos_down",
    "bos_up_level",
    "bos_down_level",
    "bos_up_dist_atr",
    "bos_down_dist_atr",
    "mss_up",
    "mss_down",
    "mss_up_level",
    "mss_down_level",
    "mss_up_dist_atr",
    "mss_down_dist_atr",
)
# Name fragments of every column the entry-idea flags read (their suffix and PO3/IFVG patterns).
ENTRY_IDEA_INPUT_FRAGMENTS: tuple[str, ...] = (
    "po3",
    "ifvg",
    "ob_",
    "fvg_retest",
    "standard_deviation_entry",
)
STAGE_DECLARED_NODES: Mapping[str, tuple[str, ...]] = {
    "M1.po3_tag": ("M1.po3_tag",),
    "M1.po3_full": ("M1.po3_full",),
    "M1.pd_context": ("M1.pd_context", "M1.pd_previous_day", "M1.pd_previous_week"),
    "M1.london_distance": ("M1.london_distance",),
    "M1.decision_close": ("M1.decision_close",),
    "M1.trader_context": ("M1.trader_context",),
    "M1.ltf_structure": ("M1.ltf_bos", "M1.ltf_bos_distance", "M1.ltf_mss", "M1.ltf_mss_distance"),
    "M1.entry_idea_flags": ("M1.entry_ideas",),
    "M1.session": ("M1.session_windows", "M1.session_prior_day", "M1.session_prior_other"),
}


def pd_context_columns(
    primary: pd.DataFrame,
    atr_5: pd.Series,
    *,
    tz: str,
    ny_end: str,
    source_clock_model: str,
    stages: StageRunner,
) -> pd.DataFrame:
    """Return the M1 premium/discount context: session, previous-day and previous-week columns.

    Args:
        primary: Primary M1 bars.
        atr_5: The M1 ATR(5) series.
        tz: Session timezone.
        ny_end: New York session end text.
        source_clock_model: Source timestamp clock model.
        stages: Stage runner.

    Returns:
        The PD context columns on the primary index.
    """
    return stages.run(
        "M1.pd_context",
        index=primary.index,
        sources={"bars": primary, "atr": atr_5.to_frame()},
        params={"tz": tz, "ny_end": ny_end, "source_clock_model": source_clock_model},
        compute=lambda: build_pd_context_features(
            primary,
            atr_5,
            tz=tz,
            ny_end=ny_end,
            source_clock_model=source_clock_model,
        ),
    )


def _htf_distance_compute(
    swings: pd.DataFrame, close: pd.Series, timeframe: str
) -> Callable[[], pd.DataFrame]:
    """Return the zero-argument computation of one higher-timeframe distance node.

    Args:
        swings: Working frame holding ``atr_5`` and the timeframe's swing levels.
        close: M1 close prices.
        timeframe: Higher timeframe label.

    Returns:
        A function computing the two distance columns of the timeframe.
    """

    def compute() -> pd.DataFrame:
        """Compute the distance of the M1 close to the timeframe's swing levels.

        Returns:
            Two columns on the working frame index.
        """
        return htf_swing_distances(swings, close, [timeframe])

    return compute


def htf_distance_columns(
    feat: pd.DataFrame, close: pd.Series, timeframes: Sequence[str], stages: StageRunner
) -> list[pd.DataFrame]:
    """Return the ATR-scaled distance of the M1 close to each higher-timeframe swing, one node per TF.

    Args:
        feat: Feature frame holding ``atr_5`` and each ``{TF}_last_swing_high/low`` column.
        close: M1 close prices on the feature index.
        timeframes: Higher timeframes, in column order.
        stages: Stage runner.

    Returns:
        One frame per timeframe, in ``timeframes`` order.
    """
    parts: list[pd.DataFrame] = []
    close_frame = close.to_frame("close")
    for timeframe in timeframes:
        names = ["atr_5", f"{timeframe}_last_swing_high", f"{timeframe}_last_swing_low"]
        swings = select_columns(feat, names)
        parts.append(
            stages.run(
                f"{timeframe}.htf_structure_distance",
                index=feat.index,
                sources={"swings": swings, "close": close_frame},
                params={"timeframe": timeframe},
                compute=_htf_distance_compute(swings, close_frame["close"], timeframe),
            )
        )
    return parts


def london_distance_columns(
    feat: pd.DataFrame, close: pd.Series, stages: StageRunner
) -> pd.DataFrame:
    """Return the London ATR distances, or nothing when the PD-context pair is present or inputs absent.

    Args:
        feat: Feature frame at the point the builder adds the distances.
        close: Primary close prices.
        stages: Stage runner.

    Returns:
        The two London distance columns, or an empty frame on the feature index.
    """
    if all(column in feat.columns for column in LONDON_PD_PAIR) or any(
        column not in feat.columns for column in LONDON_INPUTS
    ):
        return pd.DataFrame(index=feat.index)
    levels = select_columns(feat, LONDON_INPUTS)
    return stages.run(
        "M1.london_distance",
        index=feat.index,
        sources={"levels": levels, "close": close.to_frame("close")},
        params={},
        compute=lambda: new_columns(ensure_london_atr_distances(levels, close), levels),
    )


def decision_close_column(close: pd.Series, index: pd.Index, stages: StageRunner) -> pd.DataFrame:
    """Return the decision close, the M1 close on the feature index.

    Args:
        close: Primary close prices.
        index: Feature index.
        stages: Stage runner.

    Returns:
        The ``decision_close`` column.
    """
    return stages.run(
        "M1.decision_close",
        index=index,
        sources={"close": close.to_frame("close")},
        params={},
        compute=lambda: pd.DataFrame({"decision_close": close.reindex(index)}, index=index),
    )


def trader_context_columns(feat: pd.DataFrame, stages: StageRunner) -> pd.DataFrame:
    """Return the trader-context columns computed from the PD bias and the PO3 state.

    Args:
        feat: Feature frame at the point the trader context is built.
        stages: Stage runner.

    Returns:
        The trader-context columns, which the builder writes over any existing ones.
    """
    inputs = select_columns(feat, TRADER_INPUTS)
    return stages.run(
        "M1.trader_context",
        index=feat.index,
        sources={"context": inputs},
        params={},
        compute=lambda: build_trader_context_features(inputs),
    )


def _ltf_structure(
    primary: pd.DataFrame,
    work: pd.DataFrame,
    structure: pd.DataFrame,
    present: Mapping[str, bool],
) -> pd.DataFrame:
    """Add the BOS and MSS columns and their ATR distances, as the builder did inline.

    Args:
        primary: Primary M1 bars.
        work: Copy of the working columns the stack reads.
        structure: Two-column M1 swing levels.
        present: Whether each added column already exists in the full feature frame.

    Returns:
        The working frame with the added columns, in the order they were added.
    """
    atr5_ltf = work["atr_5"].where(work["atr_5"] > 0)
    if not present["bos_up"]:
        work = pd.concat([work, detect_bos(primary, structure)], axis=1)
    if not present["bos_up_dist_atr"]:
        work["bos_up_dist_atr"] = (work["bos_up_level"] - primary["close"]) / atr5_ltf
        work["bos_down_dist_atr"] = (primary["close"] - work["bos_down_level"]) / atr5_ltf
    if not present["mss_up"]:
        bos_for_mss = work[["bos_up", "bos_down", "bos_up_level", "bos_down_level"]]
        work = pd.concat([work, detect_mss(primary, structure, bos_for_mss)], axis=1)
    if not present["mss_up_dist_atr"]:
        work["mss_up_dist_atr"] = (work["mss_up_level"] - primary["close"]) / atr5_ltf
        work["mss_down_dist_atr"] = (primary["close"] - work["mss_down_level"]) / atr5_ltf
    return work


def ltf_structure_columns(
    primary: pd.DataFrame, feat: pd.DataFrame, structure: pd.DataFrame, stages: StageRunner
) -> pd.DataFrame:
    """Return the M1 BOS and MSS stack that the builder adds for PD context or strategy state.

    Args:
        primary: Primary M1 bars.
        feat: Feature frame at the point the stack is added.
        structure: Two-column M1 swing levels.
        stages: Stage runner.

    Returns:
        The columns the stack adds, in the order the builder appended them.
    """
    present = {
        name: name in feat.columns
        for name in ("bos_up", "bos_up_dist_atr", "mss_up", "mss_up_dist_atr")
    }
    inputs = select_columns(feat, LTF_INPUTS)
    return stages.run(
        "M1.ltf_structure",
        index=feat.index,
        sources={"bars": primary, "structure": structure, "features": inputs},
        params={"present": present},
        compute=lambda: new_columns(
            _ltf_structure(primary, inputs.copy(), structure, present), inputs
        ),
    )


def entry_idea_flag_columns(feat: pd.DataFrame, stages: StageRunner) -> pd.DataFrame:
    """Return the multi-hot entry-idea flags and counts computed from the PO3, IFVG and zone columns.

    Args:
        feat: Feature frame at the point the flags are added.
        stages: Stage runner.

    Returns:
        The entry-idea columns of ``build_entry_idea_features``.
    """
    names = [
        column
        for column in feat.columns
        if any(fragment in str(column) for fragment in ENTRY_IDEA_INPUT_FRAGMENTS)
    ]
    inputs = feat[names].copy()
    return stages.run(
        "M1.entry_idea_flags",
        index=feat.index,
        sources={"features": inputs},
        params={"ideas": list(ENTRY_IDEA_NAMES)},
        compute=lambda: build_entry_idea_features(inputs),
    )


__all__ = [
    "STAGE_DECLARED_NODES",
    "decision_close_column",
    "entry_idea_flag_columns",
    "htf_distance_columns",
    "london_distance_columns",
    "ltf_structure_columns",
    "pd_context_columns",
    "trader_context_columns",
]
