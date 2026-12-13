"""Observation feature schema and raw-metadata exclusion rules."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

# Raw price-level suffixes the environment must exclude from the model
# sequence: the M1 convention is ``strategy.raw_columns``
# (exact names, e.g. ``last_swing_high``). MTF blocks reuse the same stems
# with a ``{TF}_`` prefix (``M5_last_swing_high``), so the env matches
# ``{TF}_{stem}`` for every stem below. ATR-normalised distances
# (``*_dist_to_swing_*_atr``, ``*_distance_atr``) and binary flags stay in.
UNSWEPT_SWING_SLOTS = 24

MTF_RAW_SUFFIXES = (
    "last_swing_high",
    "last_swing_low",
    *(
        f"swing_{side}_candidate_{slot}{suffix}"
        for side in ("high", "low")
        for slot in range(1, 4)
        for suffix in ("", "_pivot_time_ms", "_confirmed_at_ms", "_age_bars")
    ),
    *(
        f"swing_{side}_unswept_{slot}"
        for side in ("high", "low")
        for slot in range(1, UNSWEPT_SWING_SLOTS + 1)
    ),
    "sweep_high_level",
    "sweep_low_level",
    "sweep_high_wick",
    "sweep_low_wick",
    "sweep_high_pivot_time_ns",
    "sweep_low_pivot_time_ns",
    "sweep_high_confirmed_at_ns",
    "sweep_low_confirmed_at_ns",
    "bos_up_level",
    "bos_down_level",
    "mss_up_level",
    "mss_down_level",
    "po3_manipulation_high",
    "po3_manipulation_low",
    "po3_setup_id",
    "po3_sweep_reference",
    "po3_sweep_pivot_time_ns",
    "po3_sweep_confirmed_at_ns",
    "po3_sweep_time_ns",
    "po3_reclaim_time_ns",
    "po3_ifvg_time_ns",
    "po3_ifvg_fvg_origin_bar",
    "po3_ifvg_fvg_origin_time_ns",
    "po3_ifvg_low",
    "po3_ifvg_high",
    "po3_ifvg_through_zone_extreme",
    "ifvg_bull_low",
    "ifvg_bull_high",
    "ifvg_bear_low",
    "ifvg_bear_high",
    "ifvg_bull_origin",
    "ifvg_bear_origin",
    "ifvg_bull_fvg_origin_bar",
    "ifvg_bear_fvg_origin_bar",
    "fvg_bull_low",
    "fvg_bull_high",
    "fvg_bear_low",
    "fvg_bear_high",
    "fvg_bull_origin",
    "fvg_bear_origin",
    "ob_bull_low",
    "ob_bull_high",
    "ob_bull_mid",
    "ob_bear_low",
    "ob_bear_high",
    "ob_bear_mid",
    "standard_deviation_band_low",
    "standard_deviation_band_high",
    "standard_deviation_level_1_price",
    "standard_deviation_level_0_786_price",
    "standard_deviation_level_0_707_price",
    "standard_deviation_level_0_5_price",
    "standard_deviation_level_0_price",
    "standard_deviation_level_neg_0_5_price",
    "standard_deviation_level_neg_1_price",
    "standard_deviation_level_neg_1_5_price",
    "standard_deviation_level_neg_2_price",
    "standard_deviation_level_neg_2_25_price",
    "standard_deviation_level_neg_2_5_price",
    "standard_deviation_level_neg_3_price",
    "standard_deviation_level_neg_4_price",
    "standard_deviation_level_neg_6_price",
    "standard_deviation_level_neg_8_price",
    "asian_high",
    "asian_low",
    "london_high",
    "london_low",
    "prev_day_high",
    "prev_day_low",
    "prev_day_close",
    "ctx_asia_high",
    "ctx_asia_low",
    "ctx_london_high",
    "ctx_london_low",
    "ctx_prev_day_high",
    "ctx_prev_day_low",
    "ctx_prev_week_high",
    "ctx_prev_week_low",
    "previous_session_high",
    "previous_session_low",
    "previous_session_midpoint",
    "previous_session_completed_at_ns",
    "decision_close",
    "atr_points",
)

# Absolute timestamps and row/setup identifiers are retained in the feature
# frame for causal audits and strategy state, but are not model features. In
# particular, Unix nanoseconds become ~1e18 float32 inputs and leak calendar
# position into the policy without expressing a useful duration. Relative age
# and elapsed-bar features remain eligible for the model.
OBSERVATION_METADATA_SUFFIXES = (
    "_time_ns",
    "_at_ns",
    "_time_ms",
    "_at_ms",
    "_origin_bar",
    "_setup_id",
)

# Unprefixed raw price stems always dropped from model ``seq`` (baseline included).
OBS_RAW_PRICE_COLUMNS = MTF_RAW_SUFFIXES


# Absolute price levels that are not normalized, or whose z-score drifts with the price
# level. They stay in the feature frame because stops, entries and exits read them, but
# are not model
# inputs: the observation keeps the scale-free ``*_dist``, ATR-distance and
# ratio columns. Matched with an optional timeframe prefix (``H1_ema_50``).
# ``select_legacy_obs_columns`` does not use this, so old checkpoints replay.
OBSERVATION_PRICE_LEVEL_PATTERN = re.compile(
    r"^(?:[A-Z]+\d+_)?(?:"
    r"swing_(?:high|low)_[123]"
    r"|(?:asian|london|ny)_ct_(?:open|high|low|close)"
    r"|(?:yesterday|lastweek|prev_ny)_(?:high|low)"
    r"|(?:yesterday|lastweek)_q_(?:upper|lower)_(?:inner|outer)"
    r"|ema_\d+"
    r"|bb_mid"
    r")$"
)

# Unbounded magnitudes: ATR-unit price distances, ``atr_5`` itself, sweep
# velocities, the Asian session range in points, timeframe codes, retracement
# fractions, bar ages and the volume spike ratio. ``reachable_r`` is compressed in
# ``features.context.reachability.attach_reachable_r``. The observation
# takes ``sign(x) * log1p(|x|)``; the feature frame keeps the raw value.
OBSERVATION_HEAVY_TAIL_PATTERN = re.compile(
    r"^(?:[A-Z]+\d+_)?(?:\w+_atr|atr_5|sweep_velocity_\w+|asian_range"
    r"|\w+_tf_code|\w*retracement_fraction|\w+_age|volume_spike)$"
)


def _compress_heavy_tails(observation: pd.DataFrame) -> pd.DataFrame:
    """Apply the signed log to the heavy-tailed columns of an observation.

    Args:
        observation: Selected model columns.

    Returns:
        The columns with heavy-tailed ones compressed; the input is not changed.
    """
    columns = [
        column
        for column in observation.columns
        if OBSERVATION_HEAVY_TAIL_PATTERN.match(str(column))
    ]
    if not columns:
        return observation
    values = observation[columns].astype(float)
    compressed = np.sign(values) * np.log1p(values.abs())
    return observation.assign(**{str(column): compressed[column] for column in columns})


def select_legacy_obs_columns(
    features: pd.DataFrame,
    raw_columns: tuple[str, ...] | list[str] = (),
) -> pd.DataFrame:
    """Reproduce the pre-sequence-schema observation filter for explicit legacy replay.

    Args:
        features: Feature matrix; it is not modified.
        raw_columns: Exact raw column names to drop; columns that match a raw multi-timeframe stem
            are dropped as well.

    Returns:
        Numeric columns that remain after the drops.
    """
    drop_cols = [c for c in raw_columns if c in features.columns]
    mtf_raw = {
        c
        for c in features.columns
        if (
            (str(c) in MTF_RAW_SUFFIXES and not str(c).endswith(OBSERVATION_METADATA_SUFFIXES))
            or any(str(c).endswith(f"_{stem}") for stem in MTF_RAW_SUFFIXES)
        )
        and str(c) not in raw_columns
    }
    kept = features.drop(columns=drop_cols + sorted(mtf_raw))
    return kept.select_dtypes(include="number")


def select_obs_columns(
    features: pd.DataFrame,
    raw_columns: tuple[str, ...] | list[str] = (),
    observation_feature_allowlist: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Select model columns, excluding raw prices, price levels and absolute metadata.

    Drops raw columns, absolute-time and identifier columns, price-level columns, and unprefixed
    aliases of ``M1_`` columns, then applies the signed log to heavy-tailed columns.

    Args:
        features: Feature matrix; it is not modified.
        raw_columns: Exact raw column names to drop.
        observation_feature_allowlist: Optional exact ordered subset of sequence feature columns.

    Returns:
        The selected numeric columns, or exactly the allowlisted columns in the allowlist order.

    Raises:
        ValueError: If the allowlist is empty, has duplicates, or names a column that is not an
            observation column.
    """
    legacy = select_legacy_obs_columns(features, raw_columns)
    metadata_cols = [
        str(column)
        for column in legacy.columns
        if str(column).endswith(OBSERVATION_METADATA_SUFFIXES)
    ]
    price_level_cols = [
        str(column)
        for column in legacy.columns
        if OBSERVATION_PRICE_LEVEL_PATTERN.match(str(column))
    ]
    # Unprefixed copies of ``M1_`` columns exist for setup readers, not for the model.
    alias_cols = [str(column) for column in legacy.columns if f"M1_{column}" in features.columns]
    selected = _compress_heavy_tails(
        legacy.drop(columns=sorted({*metadata_cols, *price_level_cols, *alias_cols}))
    )
    if observation_feature_allowlist is None:
        return selected
    requested = tuple(str(name) for name in observation_feature_allowlist)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("observation_feature_allowlist must be non-empty and unique")
    missing = set(requested) - set(selected.columns)
    if missing:
        raise ValueError(
            "observation feature allowlist contains missing or non-observation columns: "
            f"{sorted(missing)[:10]}"
        )
    return selected.loc[:, list(requested)]
