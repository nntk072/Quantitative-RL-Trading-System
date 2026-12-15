"""Opt-in feature blocks declared as causal feature nodes (CAUSAL-FEATURE-GRAPH item 9).

Each opt-in block that ``build_features`` appends is declared here with its output names, units,
dtype and validity policy. A block is split into one node per timeframe, mirroring the technical
nodes. ``registry_nodes`` calls these builders in the order in which the builder appends the
columns, so ``assert_output_layout`` can check every declared layout against the built matrix.

Units name the quantity the block computes, before the train-only rolling z-score. Several opt-in
columns are normalized with the rest of the matrix (for example the FVG distances, the smt columns
and the PO3 phase tag); their declared units keep the quantity they measure.

Validity policy per node:

- ``finite_after_warmup`` when every output is finite from its first bar, or the leading run is a
  constant number of primary bars (``warmup_bars``);
- ``finite_after_first_confirmation`` when the leading run ends at the first event of the block
  (a completed session, the first swing or the first zone) and every later value is finite;
- ``finite_after_prior_day`` when the leading run covers only the first day with no prior day;
- ``null_when_inactive`` when a value is null whenever its event or level is absent, such as a
  zone, sweep, order block or swing candidate that is not active on that bar.

The leading-run classification uses the measured fixture (``data/examples``) and the block's
construction. Timeframes whose run is not observable in that short fixture are classified by the
same block construction as the observed timeframes of that block.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from omegaconf import DictConfig, OmegaConf

from features.context.entry_ideas import build_entry_idea_features
from features.context.liquidity import detect_bos, detect_liquidity_sweeps, detect_mss
from features.context.order_blocks import build_order_block_features
from features.context.premium_discount import (
    build_htf_pd_distance_features,
    build_pd_context_features,
    build_trader_context_features,
)
from features.context.session_levels import (
    prev_ny_high_low,
    previous_labeled_session_ohlc,
    prior_period_high_low,
    range_quadrants,
    session_ohlc,
)
from features.context.smt import smt_divergence
from features.context.swing_retracement import (
    SWING_LEVELS,
    build_swing_retracement_features,
    level_token,
)
from features.pipeline.feature_build_inputs import (
    DEFAULT_MTF_CONTEXT_TIMEFRAMES,
    configured_feature_timeframes,
    feature_block_enabled,
    split_raw_fvg_features,
)
from features.pipeline.feature_graph import FeatureNode, OutputColumn
from features.pipeline.po3_stage import append_po3_state_features
from features.po3.entries import build_po3_phase_features
from features.po3.fvg import build_fvg_zone_features
from features.po3.ifvg_state import build_po3_ifvg_state
from features.po3.po3_phase_state import (
    align_ifvg_zone_timeframes,
    build_distribution_after_ifvg,
    build_ifvg_zone_features,
    build_po3_state,
)
from features.po3.trigger_rules import detect_po3_entries
from features.technical.indicators import vwap_level
from features.technical.structure import detect_pivots, detect_swings

PRIMARY = "M1"
BAR_COLUMNS = ("open", "high", "low", "close", "volume")
# Mirrors the timeframes that ``features.context.entry_ideas`` writes per idea (its _TIMEFRAMES).
ENTRY_IDEA_TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
ENTRY_IDEA_NAMES = (
    "po3",
    "order_block",
    "standard_deviation",
    "fvg_retest",
    "ifvg_retest",
    "ifvg_unretested",
)
_MTF_STATE_TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
_ORDER_BLOCK_DEFAULT = ("M1", *DEFAULT_MTF_CONTEXT_TIMEFRAMES)
_SWEEP_WICK_NAMES = ("sweep_high_wick", "sweep_low_wick")


@dataclass(frozen=True)
class Family:
    """One output name without its timeframe prefix, with its units, dtype and leading-run class.

    ``lead`` is one of ``none`` (never null), ``const:<n>`` (leading run of n primary bars, constant),
    ``data`` (leading run ends at the first event), ``prior`` (leading run is the first day),
    or ``sparse`` (nulls whenever the event or level is absent).
    """

    name: str
    units: str
    lead: str = "none"
    dtype: str = "float64"


def _f(name: str, units: str, lead: str = "none", dtype: str = "float64") -> Family:
    """Build one output family; a short constructor for the declaration tables.

    Args:
        name: Output name without its timeframe prefix.
        units: Units from the closed vocabulary.
        lead: Leading-run class (``none``, ``const:<n>``, ``data``, ``prior`` or ``sparse``).
        dtype: Storage dtype of the built column.

    Returns:
        The output family.
    """
    return Family(name, units, lead, dtype)


# ---- block families -------------------------------------------------------------------------

PO3_TAG = (
    _f("po3_phase", "category_code", "const:1"),
    _f("session_progress", "unit_interval", "const:1"),
)
# Normalized FVG columns (z-scored with the matrix) and raw FVG columns (appended after it).
FVG_ZONE = (
    _f("fvg_in_bull", "flag", "data"),
    _f("fvg_in_bear", "flag", "data"),
    _f("fvg_bull_retest_confirmed_at_time_ns", "epoch_ns", "sparse"),
    _f("fvg_bear_retest_confirmed_at_time_ns", "epoch_ns", "sparse"),
)
FVG_RAW = (
    _f("fvg_bull_dist", "atr_multiple", "data"),
    _f("fvg_bear_dist", "atr_multiple", "data"),
    _f("fvg_retest_bull", "flag", "data"),
    _f("fvg_retest_bear", "flag", "data"),
    _f("fvg_bull_active", "flag", "data"),
    _f("fvg_bear_active", "flag", "data"),
    _f("fvg_bull_low", "price", "sparse"),
    _f("fvg_bull_high", "price", "sparse"),
    _f("fvg_bear_low", "price", "sparse"),
    _f("fvg_bear_high", "price", "sparse"),
    _f("fvg_bull_origin", "price", "sparse"),
    _f("fvg_bear_origin", "price", "sparse"),
    _f("fvg_bull_retest_origin_time_ns", "epoch_ns", "sparse"),
    _f("fvg_bear_retest_origin_time_ns", "epoch_ns", "sparse"),
)
SMT = (
    _f("smt_bearish", "flag", "const:1"),
    _f("smt_bullish", "flag", "const:1"),
    _f("smt_corr", "correlation", "const:20"),
    _f("smt_spread", "ratio", "const:1"),
)
ORDER_BLOCK = (
    _f("ob_bull_active", "flag", "data"),
    _f("ob_bull_retest", "flag", "data"),
    _f("ob_bull_low", "price", "sparse"),
    _f("ob_bull_high", "price", "sparse"),
    _f("ob_bull_mid", "price", "sparse"),
    _f("ob_bull_origin_time_ms", "epoch_ms", "sparse"),
    _f("ob_bull_retest_confirmed_at_time_ns", "epoch_ns", "sparse"),
    _f("ob_bull_age", "bars", "sparse"),
    _f("ob_bull_distance_atr", "atr_multiple", "sparse"),
    _f("ob_bull_new", "flag", "data"),
    _f("ob_bear_active", "flag", "data"),
    _f("ob_bear_retest", "flag", "data"),
    _f("ob_bear_low", "price", "sparse"),
    _f("ob_bear_high", "price", "sparse"),
    _f("ob_bear_mid", "price", "sparse"),
    _f("ob_bear_origin_time_ms", "epoch_ms", "sparse"),
    _f("ob_bear_retest_confirmed_at_time_ns", "epoch_ns", "sparse"),
    _f("ob_bear_age", "bars", "sparse"),
    _f("ob_bear_distance_atr", "atr_multiple", "sparse"),
    _f("ob_bear_new", "flag", "data"),
)
SWEEP = (
    _f("sweep_high", "flag", "data"),
    _f("sweep_low", "flag", "data"),
    _f("sweep_high_level", "price", "sparse"),
    _f("sweep_low_level", "price", "sparse"),
    _f("sweep_high_wick", "price", "sparse"),
    _f("sweep_low_wick", "price", "sparse"),
    _f("sweep_high_reclaimed", "flag", "data"),
    _f("sweep_low_reclaimed", "flag", "data"),
    _f("sweep_high_age", "bars", "sparse"),
    _f("sweep_low_age", "bars", "sparse"),
)
# Columns the htf_confirmed reference mode adds to the M1 sweeps (detect_confirmed_htf_sweeps), in
# the order the builder keeps them. They are present whatever the PO3 phase mode.
SWEEP_HTF_CONFIRMED_EXTRA = (
    _f("sweep_high_ref_tf_code", "category_code"),
    _f("sweep_low_ref_tf_code", "category_code"),
    _f("sweep_high_pivot_time_ns", "epoch_ns", "sparse"),
    _f("sweep_low_pivot_time_ns", "epoch_ns", "sparse"),
    _f("sweep_high_confirmed_at_ns", "epoch_ns", "sparse"),
    _f("sweep_low_confirmed_at_ns", "epoch_ns", "sparse"),
    _f("sweep_high_candidate_count", "count"),
    _f("sweep_low_candidate_count", "count"),
)
LIQUIDITY_EVENTS = (
    _f("swing_high_event", "flag", "data"),
    _f("swing_low_event", "flag", "data"),
)
PD_HTF = (
    _f("pd_swing_high_dist_atr", "atr_multiple", "data"),
    _f("pd_swing_low_dist_atr", "atr_multiple", "data"),
    _f("pd_asia_mid_dist_atr", "atr_multiple", "data"),
    _f("pd_london_mid_dist_atr", "atr_multiple", "data"),
    _f("pd_asia_in_premium", "flag", "data"),
    _f("pd_asia_in_discount", "flag", "data"),
    _f("pd_london_in_premium", "flag", "data"),
    _f("pd_london_in_discount", "flag", "data"),
)
PD_CONTEXT = (
    _f("active_session_asia", "flag"),
    _f("active_session_london", "flag"),
    _f("active_session_ny", "flag"),
    _f("ctx_asia_active", "flag"),
    _f("ctx_asia_high", "price"),
    _f("ctx_asia_low", "price"),
    _f("ctx_asia_high_dist_atr", "atr_multiple"),
    _f("ctx_asia_low_dist_atr", "atr_multiple"),
    _f("ctx_london_active", "flag"),
    _f("ctx_london_high", "price"),
    _f("ctx_london_low", "price"),
    _f("ctx_london_high_dist_atr", "atr_multiple"),
    _f("ctx_london_low_dist_atr", "atr_multiple"),
    _f("ctx_pd_mid_dist_atr", "atr_multiple", "sparse"),
    _f("ctx_in_premium", "flag"),
    _f("ctx_in_discount", "flag"),
    _f("htf_day_bias", "direction"),
    _f("htf_day_bias_available", "flag"),
    _f("manip_reverses_htf", "flag"),
    _f("context_trade_direction", "direction"),
)
PD_PREVIOUS_DAY = (
    _f("ctx_prev_day_high", "price", "prior"),
    _f("ctx_prev_day_low", "price", "prior"),
    _f("ctx_prev_day_high_dist_atr", "atr_multiple", "prior"),
    _f("ctx_prev_day_low_dist_atr", "atr_multiple", "prior"),
    _f("ctx_prev_day_in_premium", "flag"),
    _f("ctx_prev_day_in_discount", "flag"),
)
PD_PREVIOUS_WEEK = (
    _f("ctx_prev_week_high", "price", "data"),
    _f("ctx_prev_week_low", "price", "data"),
    _f("ctx_prev_week_high_dist_atr", "atr_multiple", "data"),
    _f("ctx_prev_week_low_dist_atr", "atr_multiple", "data"),
    _f("ctx_prev_week_in_premium", "flag"),
    _f("ctx_prev_week_in_discount", "flag"),
)
TRADER_CONTEXT = (
    _f("htf_day_bias", "direction"),
    _f("manip_reverses_htf", "flag"),
    _f("context_trade_direction", "direction"),
)
PO3_STATE = (
    _f("po3_manipulation_active", "flag", "data"),
    _f("po3_manipulation_high", "price", "data"),
    _f("po3_manipulation_low", "price", "data"),
    _f("po3_manipulation_end", "flag", "data"),
    _f("po3_manipulation_direction", "direction", "data"),
    _f("po3_distribution", "flag", "data"),
    _f("po3_distribution_direction", "direction", "data"),
    _f("po3_sweep_time_ns", "epoch_ns", "data"),
    _f("po3_reclaim_time_ns", "epoch_ns", "sparse"),
)
PO3_DISTRIBUTION_AFTER_IFVG = _f("po3_distribution_after_ifvg", "flag", "data")
# The reclaim_then_ifvg lifecycle has its own 26 columns per timeframe (build_po3_ifvg_state). They
# replace PO3_STATE and PO3_DISTRIBUTION_AFTER_IFVG in that phase mode.
PO3_RECLAIM_STATE = (
    _f("po3_manipulation_active", "flag", "data"),
    _f("po3_manipulation_high", "price", "data"),
    _f("po3_manipulation_low", "price", "data"),
    _f("po3_manipulation_end", "flag"),
    _f("po3_manipulation_direction", "direction"),
    _f("po3_distribution", "flag"),
    _f("po3_distribution_direction", "direction"),
    _f("po3_waiting_ifvg", "flag"),
    _f("po3_ifvg_confirmed", "flag"),
    _f("po3_distribution_started", "flag"),
    _f("po3_distribution_after_ifvg", "flag"),
    _f("po3_setup_id", "count"),
    _f("po3_sweep_reference", "price", "data"),
    _f("po3_sweep_reference_tf_code", "category_code"),
    _f("po3_sweep_pivot_time_ns", "epoch_ns", "data"),
    _f("po3_sweep_confirmed_at_ns", "epoch_ns", "data"),
    _f("po3_sweep_time_ns", "epoch_ns", "data"),
    _f("po3_reclaim_time_ns", "epoch_ns", "sparse"),
    _f("po3_ifvg_time_ns", "epoch_ns", "sparse"),
    _f("po3_ifvg_confirmation_tf_code", "category_code"),
    _f("po3_ifvg_fvg_origin_bar", "bars", "sparse"),
    _f("po3_ifvg_fvg_origin_time_ns", "epoch_ns", "sparse"),
    _f("po3_ifvg_low", "price", "sparse"),
    _f("po3_ifvg_high", "price", "sparse"),
    _f("po3_ifvg_through_zone_extreme", "price", "sparse"),
    _f("po3_sweep_conflict", "flag"),
)
BOS = (
    _f("bos_up", "flag", dtype="int64"),
    _f("bos_down", "flag", dtype="int64"),
    _f("bos_up_level", "price", "sparse"),
    _f("bos_down_level", "price", "sparse"),
)
BOS_DISTANCE = (
    _f("bos_up_dist_atr", "atr_multiple", "sparse"),
    _f("bos_down_dist_atr", "atr_multiple", "sparse"),
)
MSS = (
    _f("mss_up", "flag", dtype="int64"),
    _f("mss_down", "flag", dtype="int64"),
    _f("mss_up_level", "price", "sparse"),
    _f("mss_down_level", "price", "sparse"),
)
MSS_DISTANCE = (
    _f("mss_up_dist_atr", "atr_multiple", "sparse"),
    _f("mss_down_dist_atr", "atr_multiple", "sparse"),
)
ASIAN_RANGE = (
    _f("asian_range", "price", "data"),
    _f("price_to_asian_high_atr", "atr_multiple", "data"),
    _f("price_to_asian_low_atr", "atr_multiple", "data"),
    _f("manipulation_low_distance_atr", "atr_multiple", "data"),
    _f("manipulation_high_distance_atr", "atr_multiple", "data"),
)
IFVG_ZONE = (
    _f("ifvg_bull_active", "flag", "data"),
    _f("ifvg_bull_low", "price", "data"),
    _f("ifvg_bull_high", "price", "data"),
    _f("price_in_ifvg_bull", "flag", "data"),
    _f("ifvg_bull_distance_atr", "atr_multiple", "data"),
    _f("ifvg_retest_bull", "flag"),
    _f("ifvg_bear_active", "flag", "data"),
    _f("ifvg_bear_low", "price", "data"),
    _f("ifvg_bear_high", "price", "data"),
    _f("price_in_ifvg_bear", "flag", "data"),
    _f("ifvg_bear_distance_atr", "atr_multiple", "data"),
    _f("ifvg_retest_bear", "flag"),
    _f("ifvg_bull_origin", "price", "sparse"),
    _f("ifvg_bear_origin", "price", "sparse"),
    _f("ifvg_bull_age", "bars", "data"),
    _f("ifvg_bear_age", "bars", "data"),
    _f("ifvg_bull_fvg_origin_bar", "bars", "sparse"),
    _f("ifvg_bear_fvg_origin_bar", "bars", "sparse"),
    _f("ifvg_bull_confirmed_at_time_ns", "epoch_ns", "sparse"),
    _f("ifvg_bear_confirmed_at_time_ns", "epoch_ns", "sparse"),
    _f("ifvg_bull_retest_confirmed_at_time_ns", "epoch_ns", "sparse"),
    _f("ifvg_bear_retest_confirmed_at_time_ns", "epoch_ns", "sparse"),
    _f("ifvg_bull_fvg_origin_time_ns", "epoch_ns", "sparse"),
    _f("ifvg_bear_fvg_origin_time_ns", "epoch_ns", "sparse"),
)
IFVG_CONFIRMATION = (
    _f("ifvg_bull_confirmed", "flag"),
    _f("ifvg_bear_confirmed", "flag"),
    _f("ifvg_bull_confirmation_tf_code", "category_code"),
    _f("ifvg_bear_confirmation_tf_code", "category_code"),
)
SESSION_WINDOWS = tuple(
    _f(f"{window}_ct_{field}", "price", "data")
    for window in ("asian", "london", "ny")
    for field in ("open", "high", "low", "close")
)
SESSION_PRIOR_DAY = (
    _f("yesterday_high", "price", "prior"),
    _f("yesterday_low", "price", "prior"),
)
SESSION_PRIOR_OTHER = (
    _f("lastweek_high", "price", "data"),
    _f("lastweek_low", "price", "data"),
    _f("prev_ny_high", "price", "data"),
    _f("prev_ny_low", "price", "data"),
)
# Session VWAP price level of the session stage (vwap_level). Data-dependent: it needs session_id and
# activity, and is appended only with include_session_ohlc. A bar without activity is null, so the
# level is null-when-inactive, not finite after its first value.
SESSION_VWAP = (_f("vwap", "price", "sparse"),)
PREVIOUS_SESSION = (
    _f("previous_session_high", "price", "data"),
    _f("previous_session_low", "price", "data"),
    _f("previous_session_midpoint", "price", "data"),
    _f("previous_session_code", "category_code"),
    _f("previous_session_completed_at_ns", "epoch_ns", "data"),
)
DECISION_CLOSE = (_f("decision_close", "price"),)
PO3_FULL = (
    _f("entry_long", "flag", dtype="int64"),
    _f("entry_short", "flag", dtype="int64"),
    _f("entry_trigger_type", "category_code"),
)
# Price-based and distance-based outputs of the swing-retracement block: the level list is
# configured, so the tokens are derived from it in ``candidate_geometry_families``.
CANDIDATE_BASE = (
    _f("standard_deviation_entry_long", "flag", "data"),
    _f("standard_deviation_entry_short", "flag", "data"),
    _f("standard_deviation_leg_valid", "flag", "data"),
    _f("standard_deviation_leg_direction", "direction", "data"),
    _f("standard_deviation_retracement_fraction", "ratio", "sparse"),
    _f("standard_deviation_band_low", "price", "sparse"),
    _f("standard_deviation_band_high", "price", "sparse"),
    _f("standard_deviation_leg_start_time_ns", "epoch_ns", "sparse"),
    _f("standard_deviation_leg_end_time_ns", "epoch_ns", "sparse"),
)


def candidate_geometry_families(levels: Sequence[float]) -> tuple[Family, ...]:
    """Return the swing-retracement outputs for a configured level ladder.

    Args:
        levels: Configured ladder levels, in declaration order.

    Returns:
        Base outputs, then one price per level, then one distance per level.
    """
    tokens = [level_token(float(value)) for value in levels]
    prices = tuple(_f(f"standard_deviation_level_{t}_price", "price", "sparse") for t in tokens)
    distances = tuple(
        _f(f"standard_deviation_level_{t}_distance", "ratio", "sparse") for t in tokens
    )
    return (*CANDIDATE_BASE, *prices, *distances)


def entry_idea_families() -> tuple[Family, ...]:
    """Return the multi-hot entry-idea flags and their counts, in the order they are appended.

    Returns:
        Long and short flags per idea and timeframe, then the counts and overlaps.
    """
    out: list[Family] = [_f("entry_idea_po3_long", "flag"), _f("entry_idea_po3_short", "flag")]
    for side in ("long", "short"):
        out += [
            _f(f"entry_idea_order_block_{side}", "flag"),
            _f(f"entry_idea_fvg_retest_{side}", "flag"),
            _f(f"entry_idea_ifvg_retest_{side}", "flag"),
            _f(f"entry_idea_ifvg_unretested_{side}", "flag"),
            _f(f"entry_idea_standard_deviation_{side}", "flag"),
        ]
        for timeframe in ENTRY_IDEA_TIMEFRAMES:
            out += [
                _f(f"entry_idea_{idea}_{timeframe}_{side}", "flag") for idea in ENTRY_IDEA_NAMES
            ]
            out.append(_f(f"entry_idea_overlap_{timeframe}_{side}", "flag"))
    out += [
        _f("entry_idea_long_count", "count"),
        _f("entry_idea_short_count", "count"),
        _f("entry_idea_overlap_long", "flag"),
        _f("entry_idea_overlap_short", "flag"),
    ]
    return tuple(out)


# ---- node construction ----------------------------------------------------------------------


def _policy(families: Sequence[Family], *, primary: bool) -> tuple[str, int]:
    """Return the validity policy and warmup of a node from its outputs' leading-run classes.

    Args:
        families: Outputs of the node.
        primary: Whether the node is on the primary (M1) spine, where a constant lead is measured
            in bars; higher-timeframe leads are aligned and therefore not a constant.

    Returns:
        Validity policy name and warmup bars.
    """
    leads = [family.lead for family in families]
    if any(lead == "sparse" for lead in leads):
        return "null_when_inactive", 0
    if leads and all(lead == "prior" for lead in leads):
        return "finite_after_prior_day", 0
    if all(lead == "none" for lead in leads):
        return "finite_after_warmup", 0
    if primary and all(lead == "none" or lead.startswith("const:") for lead in leads):
        constants = [int(lead.split(":", 1)[1]) for lead in leads if lead.startswith("const:")]
        return "finite_after_warmup", max(constants, default=0)
    return "finite_after_first_confirmation", 0


def _node(
    block: str,
    timeframe: str,
    families: Sequence[Family],
    *,
    prefix: str,
    extra_dependencies: Sequence[str] = (),
    config: dict[str, Any],
    implementation: tuple[Callable[..., Any], ...],
) -> FeatureNode:
    """Declare one opt-in block for one timeframe as a feature node.

    Args:
        block: Block name, unique within the timeframe.
        timeframe: Timeframe label the node belongs to.
        families: Output families in column order.
        prefix: Text prepended to each output name (``""`` or ``"{timeframe}_"``).
        extra_dependencies: Node ids the block reads besides its bars.
        config: Configuration values recorded in the node identity.
        implementation: Functions whose source is part of the node identity.

    Returns:
        The declared feature node.
    """
    policy, warmup = _policy(families, primary=timeframe == PRIMARY)
    outputs = tuple(OutputColumn(prefix + f.name, f.dtype, f.units) for f in families)
    return FeatureNode(
        node_id=f"{timeframe}.{block}",
        version="1",
        dependencies=(f"{timeframe}.bars", *extra_dependencies),
        required_columns=BAR_COLUMNS,
        timeframe=timeframe,
        warmup_bars=warmup,
        availability="bar_close",
        validity=policy,
        outputs=outputs,
        fit_scope="none",
        config=config,
        implementation=implementation,
    )


def _tf_prefix(timeframe: str) -> str:
    """Return the column prefix of a higher-timeframe output, for example ``"M5_"``.

    Args:
        timeframe: Timeframe label.

    Returns:
        The label followed by an underscore.
    """
    return f"{timeframe}_"


def _select(cfg: DictConfig, key: str, default: Any) -> Any:
    """Read a configuration key, returning ``default`` when it is absent.

    Args:
        cfg: The configuration node to read.
        key: Dotted key relative to ``cfg``.
        default: Value returned when the key is absent.

    Returns:
        The configured value or ``default``.
    """
    return OmegaConf.select(cfg, key, default=default)


def _timeframes(cfg: DictConfig, block: str, default: tuple[str, ...]) -> list[str]:
    """Return a block's configured timeframes in uppercase, with the builder's default.

    Args:
        cfg: The resolved ``features`` configuration node.
        block: Feature block name whose ``timeframes`` are read.
        default: Timeframes used when the block configures none.

    Returns:
        Uppercase timeframe labels in configured order.
    """
    return [str(tf).upper() for tf in configured_feature_timeframes(cfg, block, default)]


def smt_nodes(cfg: DictConfig, *, secondary: bool) -> list[FeatureNode]:
    """Declare the SMT divergence block: M1 plus configured TFs when enabled and secondary is given.

    Args:
        cfg: The resolved ``features`` configuration node.
        secondary: Whether the build receives a secondary (correlated) series.

    Returns:
        M1 node first, then one node per enabled timeframe, or ``[]`` when
        ``secondary`` is false or ``smt`` is disabled.
    """
    if not secondary or not feature_block_enabled(cfg, "smt", False):
        return []
    config = {
        "swing_period": int(_select(cfg, "smt_swing_period", 5)),
        "corr_window": int(_select(cfg, "smt_corr_window", 20)),
    }
    nodes = [_node("smt", PRIMARY, SMT, prefix="", config=config, implementation=(smt_divergence,))]
    for timeframe in configured_feature_timeframes(cfg, "smt", DEFAULT_MTF_CONTEXT_TIMEFRAMES):
        if str(timeframe) == PRIMARY:
            continue
        nodes.append(
            _node(
                "smt",
                str(timeframe),
                SMT,
                prefix=_tf_prefix(str(timeframe)),
                config=config,
                implementation=(smt_divergence,),
            )
        )
    return nodes


def po3_tag_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the PO3 time-of-day phase tag (``include_po3``).

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        The M1 PO3 tag node, or nothing when the block is off.
    """
    if not bool(_select(cfg, "include_po3", False)):
        return []
    return [
        _node(
            "po3_tag",
            PRIMARY,
            PO3_TAG,
            prefix="",
            config={},
            implementation=(build_po3_phase_features,),
        )
    ]


def fvg_nodes(cfg: DictConfig, htf_timeframes: Sequence[str]) -> list[FeatureNode]:
    """Declare the FVG zone block (``include_fvg_ifvg``): normalized nodes, then raw nodes.

    Args:
        cfg: The resolved ``features`` configuration node.
        htf_timeframes: The configured higher timeframes (``htf_timeframes``).

    Returns:
        Normalized zone nodes for each FVG timeframe, then raw nodes for the same timeframes.
    """
    if not bool(_select(cfg, "include_fvg_ifvg", False)):
        return []
    configured = _select(cfg, "fvg_timeframes", None)
    timeframes = (
        [str(tf) for tf in configured] if configured is not None else [PRIMARY, *htf_timeframes]
    )
    config = {
        "reaction_buffer_enabled": bool(_select(cfg, "gap_reaction_buffer_enabled", True)),
        "reaction_buffer_fraction": float(_select(cfg, "gap_reaction_buffer_fraction", 0.1)),
    }
    implementation = (build_fvg_zone_features, split_raw_fvg_features)
    nodes = [
        _node(
            "fvg_zone",
            str(tf),
            FVG_ZONE,
            prefix=_tf_prefix(str(tf)),
            config=config,
            implementation=implementation,
        )
        for tf in timeframes
    ]
    nodes += [
        _node(
            "fvg_raw",
            str(tf),
            FVG_RAW,
            prefix=_tf_prefix(str(tf)),
            config=config,
            implementation=implementation,
        )
        for tf in timeframes
    ]
    if PRIMARY in timeframes:
        nodes.append(
            _node(
                "fvg_raw_unprefixed",
                PRIMARY,
                FVG_RAW,
                prefix="",
                config=config,
                implementation=implementation,
            )
        )
    return nodes


def order_block_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the order-block block (``order_blocks.enabled``).

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        M1 node when M1 is configured, then one node per other configured timeframe.
    """
    if not feature_block_enabled(cfg, "order_blocks", False):
        return []
    config = {
        "swing_period": int(_select(cfg, "order_blocks.swing_period", 5)),
        "impulse_atr": float(_select(cfg, "order_blocks.impulse_atr", 0.5)),
        "search_bars": int(_select(cfg, "order_blocks.search_bars", 10)),
        "max_age_bars": int(_select(cfg, "order_blocks.max_age_bars", 240)),
    }
    implementation = (build_order_block_features,)
    nodes: list[FeatureNode] = []
    timeframes = _timeframes(cfg, "order_blocks", _ORDER_BLOCK_DEFAULT)
    if PRIMARY in timeframes:
        nodes.append(
            _node(
                "order_blocks",
                PRIMARY,
                ORDER_BLOCK,
                prefix="",
                config=config,
                implementation=implementation,
            )
        )
    for timeframe in timeframes:
        if timeframe == PRIMARY:
            continue
        nodes.append(
            _node(
                "order_blocks",
                timeframe,
                ORDER_BLOCK,
                prefix=_tf_prefix(timeframe),
                config=config,
                implementation=implementation,
            )
        )
    return nodes


def po3_full_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the full HTF FVG to LTF IFVG entry triggers (``include_po3_full``).

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        The M1 entry node, or nothing when the block is off.
    """
    if not bool(_select(cfg, "include_po3_full", False)):
        return []
    config = {
        "po3_htf": str(_select(cfg, "po3_htf", "M15")).upper(),
        "po3_ltf": str(_select(cfg, "po3_ltf", "M5")).upper(),
    }
    return [
        _node(
            "po3_full",
            PRIMARY,
            PO3_FULL,
            prefix="",
            config=config,
            implementation=(detect_po3_entries,),
        )
    ]


def pd_context_nodes(cfg: DictConfig, htf_timeframes: Sequence[str]) -> list[FeatureNode]:
    """Declare the premium/discount context (``include_pd_context``) and its higher-timeframe rows.

    Args:
        cfg: The resolved ``features`` configuration node.
        htf_timeframes: The configured higher timeframes (``htf_timeframes``).

    Returns:
        The M1 context node, the previous-day and previous-week nodes, then one node per HTF.
    """
    if not bool(_select(cfg, "include_pd_context", False)):
        return []
    config = {"session_timezone": str(_select(cfg, "sessions.tz", "America/Chicago"))}
    nodes = [
        _node(
            "pd_context",
            PRIMARY,
            PD_CONTEXT,
            prefix="",
            config=config,
            implementation=(build_pd_context_features,),
        ),
        _node(
            "pd_previous_day",
            PRIMARY,
            PD_PREVIOUS_DAY,
            prefix="",
            config=config,
            implementation=(build_pd_context_features,),
        ),
        _node(
            "pd_previous_week",
            PRIMARY,
            PD_PREVIOUS_WEEK,
            prefix="",
            config=config,
            implementation=(build_pd_context_features,),
        ),
    ]
    for timeframe in htf_timeframes:
        name = str(timeframe).upper()
        nodes.append(
            _node(
                "pd_htf",
                name,
                PD_HTF,
                prefix=_tf_prefix(name),
                config={"timeframe": name},
                implementation=(build_htf_pd_distance_features,),
            )
        )
    return nodes


def trader_context_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the trader-context columns the builder appends when PD context is off.

    With PD context on, these columns already exist and the trader block only rewrites them.

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        The M1 trader-context node when strategy state is on and PD context is off, else nothing.
    """
    if not bool(_select(cfg, "include_strategy_state", False)) or bool(
        _select(cfg, "include_pd_context", False)
    ):
        return []
    return [
        _node(
            "trader_context",
            PRIMARY,
            TRADER_CONTEXT,
            prefix="",
            config={},
            implementation=(build_trader_context_features,),
        )
    ]


def liquidity_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the liquidity sweeps and swing events per higher timeframe (``liquidity.enabled``).

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        One node per configured non-M1 timeframe.
    """
    if not feature_block_enabled(cfg, "liquidity", False):
        return []
    swing = int(_select(cfg, "smt_swing_period", 5))
    nodes = []
    for timeframe in configured_feature_timeframes(
        cfg, "liquidity", DEFAULT_MTF_CONTEXT_TIMEFRAMES
    ):
        name = str(timeframe)
        if name == PRIMARY:
            continue
        nodes.append(
            _node(
                "liquidity",
                name,
                (*SWEEP, *LIQUIDITY_EVENTS),
                prefix=_tf_prefix(name),
                config={"swing_period": swing},
                implementation=(
                    detect_liquidity_sweeps,
                    detect_pivots,
                    detect_swings,
                ),
            )
        )
    return nodes


def strategy_sweep_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the M1 liquidity sweeps of the strategy-state block.

    The higher-timeframe reference mode (``htf_confirmed``) builds sweeps without the wick columns
    and adds the reference-timeframe, pivot and candidate columns.

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        The M1 sweep node when strategy state is on, else nothing.
    """
    if not bool(_select(cfg, "include_strategy_state", False)):
        return []
    families: tuple[Family, ...] = SWEEP
    if str(_select(cfg, "po3_reference_mode", "m1_legacy")) == "htf_confirmed":
        families = (
            *(f for f in SWEEP if f.name not in _SWEEP_WICK_NAMES),
            *SWEEP_HTF_CONFIRMED_EXTRA,
        )
    return [
        _node(
            "strategy_sweeps",
            PRIMARY,
            families,
            prefix="",
            config={"reference_mode": str(_select(cfg, "po3_reference_mode", "m1_legacy"))},
            implementation=(detect_liquidity_sweeps,),
        )
    ]


def strategy_state_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the PO3, IFVG and BOS state of the strategy-state block (M1 and MTF).

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        M1 BOS, PO3 state, IFVG zones and confirmations, IFVG MTF nodes, the asian-range block,
        PO3 MTF nodes and the M1 distribution-after-IFVG node, in the order the builder appends them.
    """
    if not bool(_select(cfg, "include_strategy_state", False)):
        return []
    config = {
        "reference_mode": str(_select(cfg, "po3_reference_mode", "m1_legacy")),
        "phase_mode": str(_select(cfg, "po3_phase_mode", "legacy")),
    }
    # The reclaim_then_ifvg lifecycle has its own PO3 columns (PO3_RECLAIM_STATE) and no separate
    # after-IFVG distribution column, so the legacy PO3 nodes are not declared for that mode.
    reclaim = config["phase_mode"] == "reclaim_then_ifvg"
    nodes = [
        _node(
            "strategy_bos",
            PRIMARY,
            BOS,
            prefix="",
            config=config,
            implementation=(append_po3_state_features,),
        ),
    ]
    if reclaim:
        nodes.append(
            _node(
                "strategy_po3_reclaim",
                PRIMARY,
                PO3_RECLAIM_STATE,
                prefix="",
                config=config,
                implementation=(build_po3_ifvg_state,),
            )
        )
    else:
        nodes.append(
            _node(
                "strategy_po3",
                PRIMARY,
                PO3_STATE,
                prefix="",
                config=config,
                implementation=(build_po3_state,),
            )
        )
    nodes += [
        _node(
            "strategy_ifvg",
            PRIMARY,
            (*IFVG_ZONE, *IFVG_CONFIRMATION),
            prefix="",
            config=config,
            implementation=(build_ifvg_zone_features, align_ifvg_zone_timeframes),
        ),
    ]
    if feature_block_enabled(cfg, "ifvg_mtf", False):
        for timeframe in _timeframes(cfg, "ifvg_mtf", _MTF_STATE_TIMEFRAMES):
            if timeframe == PRIMARY:
                continue
            nodes.append(
                _node(
                    "ifvg_mtf",
                    timeframe,
                    IFVG_ZONE,
                    prefix=_tf_prefix(timeframe),
                    config=config,
                    implementation=(build_ifvg_zone_features, align_ifvg_zone_timeframes),
                )
            )
    nodes.append(
        _node(
            "strategy_levels",
            PRIMARY,
            ASIAN_RANGE,
            prefix="",
            config=config,
            implementation=(append_po3_state_features,),
        )
    )
    if feature_block_enabled(cfg, "po3_state_mtf", False):
        for timeframe in _timeframes(cfg, "po3_state_mtf", _MTF_STATE_TIMEFRAMES):
            if timeframe == PRIMARY:
                continue
            if reclaim:
                families: tuple[Family, ...] = PO3_RECLAIM_STATE
                implementation: tuple[Callable[..., Any], ...] = (build_po3_ifvg_state,)
            else:
                families = (*PO3_STATE, PO3_DISTRIBUTION_AFTER_IFVG)
                implementation = (build_po3_state, build_distribution_after_ifvg)
            nodes.append(
                _node(
                    "po3_mtf",
                    timeframe,
                    families,
                    prefix=_tf_prefix(timeframe),
                    config=config,
                    implementation=implementation,
                )
            )
    if not reclaim:
        nodes.append(
            _node(
                "strategy_po3_after_ifvg",
                PRIMARY,
                (PO3_DISTRIBUTION_AFTER_IFVG,),
                prefix="",
                config=config,
                implementation=(build_distribution_after_ifvg,),
            )
        )
    return nodes


def ltf_structure_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the M1 BOS and MSS stack the builder adds for PD context or strategy state.

    The BOS levels are declared here only when strategy state, which declares them earlier, is off.

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        BOS, BOS distances, MSS and MSS distances, in builder order, when the stack is needed.
    """
    strategy = bool(_select(cfg, "include_strategy_state", False))
    pd_context = bool(_select(cfg, "include_pd_context", False))
    if not (strategy or pd_context):
        return []
    config: dict[str, Any] = {}
    nodes: list[FeatureNode] = []
    if not strategy:
        nodes.append(
            _node("ltf_bos", PRIMARY, BOS, prefix="", config=config, implementation=(detect_bos,))
        )
    nodes.append(
        _node(
            "ltf_bos_distance",
            PRIMARY,
            BOS_DISTANCE,
            prefix="",
            config=config,
            implementation=(detect_bos,),
        )
    )
    nodes.append(
        _node("ltf_mss", PRIMARY, MSS, prefix="", config=config, implementation=(detect_mss,))
    )
    nodes.append(
        _node(
            "ltf_mss_distance",
            PRIMARY,
            MSS_DISTANCE,
            prefix="",
            config=config,
            implementation=(detect_mss,),
        )
    )
    return nodes


def session_nodes(cfg: DictConfig, *, session_vwap: bool = False) -> list[FeatureNode]:
    """Declare the session OHLC (``include_session_ohlc``) and previous-session PD blocks.

    Args:
        cfg: The resolved ``features`` configuration node.
        session_vwap: Whether the bars carry ``session_id`` and activity, so the session stage
            appends its VWAP level (``vwap_session`` on).

    Returns:
        Session windows, prior-period levels, quadrants per range, the session VWAP level when
        ``session_vwap`` is set, then the previous-session block.
    """
    nodes: list[FeatureNode] = []
    if bool(_select(cfg, "include_session_ohlc", False)):
        tz = str(_select(cfg, "sessions.tz", "America/Chicago"))
        config = {"session_timezone": tz}
        ohlc_implementation = (session_ohlc, prior_period_high_low, prev_ny_high_low)
        nodes.append(
            _node(
                "session_windows",
                PRIMARY,
                SESSION_WINDOWS,
                prefix="",
                config=config,
                implementation=ohlc_implementation,
            )
        )
        nodes.append(
            _node(
                "session_prior_day",
                PRIMARY,
                SESSION_PRIOR_DAY,
                prefix="",
                config=config,
                implementation=ohlc_implementation,
            )
        )
        nodes.append(
            _node(
                "session_prior_other",
                PRIMARY,
                SESSION_PRIOR_OTHER,
                prefix="",
                config=config,
                implementation=ohlc_implementation,
            )
        )
        ranges = list(_select(cfg, "sessions.quadrant_ranges", ["yesterday", "lastweek"]))
        for range_name in ranges:
            name = str(range_name)
            lead = "prior" if name == "yesterday" else "data"
            families = tuple(
                _f(f"{name}_q_{quadrant}", "price", lead)
                for quadrant in ("upper_outer", "upper_inner", "lower_inner", "lower_outer")
            )
            nodes.append(
                _node(
                    f"session_quadrants_{name}",
                    PRIMARY,
                    families,
                    prefix="",
                    config=config,
                    implementation=(range_quadrants,),
                )
            )
        if session_vwap:
            nodes.append(
                _node(
                    "session_vwap",
                    PRIMARY,
                    SESSION_VWAP,
                    prefix="",
                    config={},
                    implementation=(vwap_level,),
                )
            )
    if bool(_select(cfg, "include_previous_session_pd", False)):
        nodes.append(
            _node(
                "previous_session",
                PRIMARY,
                PREVIOUS_SESSION,
                prefix="",
                config={"session_timezone": str(_select(cfg, "sessions.tz", "America/Chicago"))},
                implementation=(previous_labeled_session_ohlc,),
            )
        )
    return nodes


def decision_close_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the decision close the builder keeps for the previous-session PD block.

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        The M1 decision-close node when the previous-session block is on, else nothing.
    """
    if not bool(_select(cfg, "include_previous_session_pd", False)):
        return []
    return [
        _node(
            "decision_close",
            PRIMARY,
            DECISION_CLOSE,
            prefix="",
            config={},
            implementation=(previous_labeled_session_ohlc,),
        )
    ]


def candidate_geometry_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the swing-retracement geometry per timeframe (``entry_ideas.enabled``).

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        M1 node first, then one node per other configured timeframe.
    """
    if not feature_block_enabled(cfg, "entry_ideas", False):
        return []
    levels = tuple(float(v) for v in _select(cfg, "entry_ideas.levels", SWING_LEVELS))
    families = candidate_geometry_families(levels)
    config: dict[str, Any] = {
        "retracement_low": float(_select(cfg, "entry_ideas.retracement_low", 0.5)),
        "retracement_high": float(_select(cfg, "entry_ideas.retracement_high", 0.786)),
        "levels": list(levels),
    }
    nodes = []
    for timeframe in _timeframes(cfg, "entry_ideas", ("M1", *DEFAULT_MTF_CONTEXT_TIMEFRAMES)):
        prefix = "" if timeframe == PRIMARY else _tf_prefix(timeframe)
        nodes.append(
            _node(
                "candidate_geometry",
                timeframe,
                families,
                prefix=prefix,
                config=config,
                implementation=(build_swing_retracement_features,),
            )
        )
    return nodes


def entry_idea_nodes(cfg: DictConfig) -> list[FeatureNode]:
    """Declare the multi-hot entry-idea flags (``entry_ideas.enabled``), appended last.

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        The M1 entry-idea node when the block is enabled, else nothing.
    """
    if not feature_block_enabled(cfg, "entry_ideas", False):
        return []
    return [
        _node(
            "entry_ideas",
            PRIMARY,
            entry_idea_families(),
            prefix="",
            config={"ideas": list(ENTRY_IDEA_NAMES)},
            implementation=(build_entry_idea_features,),
        )
    ]


def opt_in_timeframes(cfg: DictConfig) -> set[str]:
    """Return every higher timeframe an enabled opt-in block reads its bars from.

    Args:
        cfg: The resolved ``features`` configuration node.

    Returns:
        Uppercase timeframe labels that need a bars node.
    """
    names: set[str] = set()
    if feature_block_enabled(cfg, "smt", False):
        names |= set(_timeframes(cfg, "smt", DEFAULT_MTF_CONTEXT_TIMEFRAMES))
    if feature_block_enabled(cfg, "order_blocks", False):
        names |= set(_timeframes(cfg, "order_blocks", _ORDER_BLOCK_DEFAULT))
    if feature_block_enabled(cfg, "liquidity", False):
        names |= set(_timeframes(cfg, "liquidity", DEFAULT_MTF_CONTEXT_TIMEFRAMES))
    if feature_block_enabled(cfg, "entry_ideas", False):
        names |= set(_timeframes(cfg, "entry_ideas", ("M1", *DEFAULT_MTF_CONTEXT_TIMEFRAMES)))
    if feature_block_enabled(cfg, "ifvg_mtf", False):
        names |= set(_timeframes(cfg, "ifvg_mtf", _MTF_STATE_TIMEFRAMES))
    if feature_block_enabled(cfg, "po3_state_mtf", False):
        names |= set(_timeframes(cfg, "po3_state_mtf", _MTF_STATE_TIMEFRAMES))
    return names


def opt_in_nodes(
    cfg: DictConfig,
    *,
    secondary: bool,
    htf_timeframes: Sequence[str],
    session_id: bool = False,
    activity: bool = False,
) -> dict[str, list[FeatureNode]]:
    """Declare every opt-in block, grouped by the builder stage that appends it.

    The stage keys name where the block sits in the builder order. ``registry_nodes`` places each
    group where the builder appends it.

    Args:
        cfg: The resolved ``features`` configuration node.
        secondary: Whether the build receives a secondary (correlated) series.
        htf_timeframes: The configured higher timeframes (``htf_timeframes``).
        session_id: Whether the primary bars carry a ``session_id`` column.
        activity: Whether the primary bars carry tick-count or volume activity.

    Returns:
        Nodes keyed by stage: ``smt``, ``po3_tag``, ``fvg``, ``order_blocks``, ``po3_full``,
        ``pd``, ``liquidity``, ``strategy``, ``ltf``, ``session``, ``trader``, ``decision_close``,
        ``candidates``, ``entry_ideas``.
    """
    return {
        "smt": smt_nodes(cfg, secondary=secondary),
        "po3_tag": po3_tag_nodes(cfg),
        "fvg": fvg_nodes(cfg, htf_timeframes),
        "order_blocks": order_block_nodes(cfg),
        "po3_full": po3_full_nodes(cfg),
        "pd": pd_context_nodes(cfg, htf_timeframes),
        "liquidity": liquidity_nodes(cfg),
        "strategy_sweeps": strategy_sweep_nodes(cfg),
        "strategy": strategy_state_nodes(cfg),
        "ltf": ltf_structure_nodes(cfg),
        "session": session_nodes(
            cfg,
            session_vwap=session_id and activity and bool(_select(cfg, "vwap_session", False)),
        ),
        "trader": trader_context_nodes(cfg),
        "decision_close": decision_close_nodes(cfg),
        "candidates": candidate_geometry_nodes(cfg),
        "entry_ideas": entry_idea_nodes(cfg),
    }


__all__ = [
    "ENTRY_IDEA_TIMEFRAMES",
    "Family",
    "candidate_geometry_families",
    "entry_idea_families",
    "opt_in_nodes",
    "opt_in_timeframes",
]
