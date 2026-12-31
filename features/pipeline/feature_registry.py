"""Declared causal feature families (CAUSAL-FEATURE-GRAPH).

Outputs match ``build_features`` default columns; ``warmup_bars`` is the measured leading-null run.
Undeclared: HTF structure/BOS and opt-in blocks (PO3, FVG/IFVG, SMT, order blocks, liquidity).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from features import source_identity
from features.context.liquidity import detect_bos
from features.expressions import compute_expression_series
from features.pipeline.feature_build_inputs import (
    DEFAULT_MTF_CONTEXT_TIMEFRAMES,
    RAW_PRICE_LEVEL_COLUMNS,
    configured_feature_timeframes,
    feature_block_enabled,
)
from features.pipeline.feature_graph import FeatureNode, OutputColumn, implementation_hash
from features.pipeline.opt_in_nodes import opt_in_nodes, opt_in_timeframes
from features.pipeline.schema import UNSWEPT_SWING_SLOTS
from features.pipeline.session_context_features import ensure_london_atr_distances
from features.pipeline.structure_stage import htf_swing_distances
from features.pipeline.walkforward_feature_fitting import (
    apply_fixed_width_fractional_difference,
    fixed_width_fractional_difference_state,
)
from features.promoted import expression_bindings
from features.technical import indicators as ind
from features.technical import structure as struct
from features.technical import swings as sw
from market_data.transforms.activity import activity_series

PRIMARY = "M1"
BAR_COLUMNS = ("open", "high", "low", "close", "volume")
TECHNICAL = (
    "ema",
    "macd",
    "rsi",
    "atr",
    "adx",
    "bollinger",
    "stochastic",
    "returns",
    "realized_vol",
    "time",
    "atr_norm",
)
# fmt: off
STRUCTURE = ("last_swing_high", "last_swing_low", "dist_to_last_high_atr", "dist_to_last_low_atr",
             "dist_to_nearest_swing_atr", "last_swing_side", "last_swing_size_atr",
             "bars_since_last_swing", "hh", "hl", "lh", "ll", "swing_high_event", "swing_low_event",
             *(f"swing_{side}_{i}" for i in (1, 2, 3) for side in ("high", "low")))
UNSWEPT_SWINGS = tuple(
    f"swing_{side}_unswept_{slot}"
    for side in ("high", "low")
    for slot in range(1, UNSWEPT_SWING_SLOTS + 1)
)
SESSION = ("asian_high", "asian_low", "london_high", "london_low", "prev_day_close")
# Implementation functions per family; their source is hashed into node identity.
IMPLEMENTATIONS: dict[str, tuple[Callable[..., Any], ...]] = {
    "ema": (ind.technical_family_frame, ind.ema, ind.ema_features),
    "macd": (ind.technical_family_frame, ind.ema, ind.macd),
    "rsi": (ind.technical_family_frame, ind.rsi),
    "atr": (ind.technical_family_frame, ind._true_range, ind.atr),
    "adx": (ind.technical_family_frame, ind._true_range, ind.adx),
    "bollinger": (ind.technical_family_frame, ind.bollinger),
    "stochastic": (ind.technical_family_frame, ind.stochastic),
    "returns": (ind.technical_family_frame, ind.returns),
    "realized_vol": (ind.technical_family_frame, ind.realized_vol),
    "time": (ind.technical_family_frame, ind.time_features),
    "atr_norm": (ind.technical_family_frame, ind._true_range, ind.atr, ind.atr_normalized_price),
    "structure": (struct.structure_levels, sw.detect_swings, sw.classify_structure,
                  sw.swing_features, sw.swing_history),
    "session_levels": (struct.detect_session_levels,),
    "htf_structure": (struct.structure_levels, detect_bos),
    "htf_structure_distance": (htf_swing_distances,),
    "prev_day_range": (struct.detect_session_levels,),
    "volume_spike": (ind.volume_spike, activity_series),
    "atr_5": (ind._true_range, ind.atr),
    "sweep_velocity": (ind.sweep_velocity,),
    "wick_ratio": (ind.wick_ratio,),
    "london_distance": (ensure_london_atr_distances,),
    "ny_session": (ind.ny_session_clock,),
    "fixed_width_fractional_difference": (
        apply_fixed_width_fractional_difference,
        fixed_width_fractional_difference_state,
    ),
}
# fmt: on


_REPO_ROOT = Path(__file__).resolve().parents[2]
# Seed source trees of the feature build. The identity also covers every project module these
# import (PO3, FVG, SMT, order blocks, decisioning/trade_setup, market_data loaders, artifacts), so
# an edit to any of them rebuilds the cache instead of reusing a stale matrix.
SOURCE_ROOTS: tuple[Path, ...] = (
    _REPO_ROOT / "features",
    _REPO_ROOT / "market_data" / "transforms",
)


def source_files() -> list[Path]:
    """Return the Python sources covered by the cache identity.

    Returns:
        Sorted source files: the seed trees under SOURCE_ROOTS and every project module they import.
    """
    return list(source_identity.source_files(SOURCE_ROOTS, _REPO_ROOT))


def code_identity() -> str:
    """Return sha256 over the declared family implementations and the whole build-path source.

    The per-family hashes name the declared nodes. The build-path digest covers every module the
    feature build can execute, so an edit to an undeclared block also changes the cache key.
    Configuration is not part of this identity.

    Returns:
        Hex digest of the declared family implementations and build-path source.
    """
    digest = hashlib.sha256()
    for family in sorted(IMPLEMENTATIONS):
        digest.update(family.encode())
        digest.update(implementation_hash(IMPLEMENTATIONS[family]).encode())
    digest.update(source_identity.code_digest(SOURCE_ROOTS, _REPO_ROOT).encode())
    return digest.hexdigest()


Names = tuple[str, ...]
# (output name, units) pairs, in column order.
Columns = tuple[tuple[str, str], ...]
# Units of the non-technical M1 outputs. An output missing here fails the registry build.
UNIT_OF: dict[str, str] = {
    "last_swing_high": "price",
    "last_swing_low": "price",
    "dist_to_last_high_atr": "atr_multiple",
    "dist_to_last_low_atr": "atr_multiple",
    "dist_to_nearest_swing_atr": "atr_multiple",
    "last_swing_side": "direction",
    "last_swing_size_atr": "atr_multiple",
    "bars_since_last_swing": "bars",
    "hh": "flag",
    "hl": "flag",
    "lh": "flag",
    "ll": "flag",
    "swing_high_event": "flag",
    "swing_low_event": "flag",
    **{f"swing_{side}_{i}": "price" for side in ("high", "low") for i in (1, 2, 3)},
    **{
        f"swing_{side}_unswept_{slot}": "price"
        for side in ("high", "low")
        for slot in range(1, UNSWEPT_SWING_SLOTS + 1)
    },
    "asian_high": "price",
    "asian_low": "price",
    "london_high": "price",
    "london_low": "price",
    "prev_day_close": "price",
    "prev_day_high": "price",
    "prev_day_low": "price",
    "volume_spike": "ratio",
    "atr_5": "price",
    "atr_points": "price",
    "sweep_velocity_bullish": "atr_multiple",
    "sweep_velocity_bearish": "atr_multiple",
    "wick_ratio": "ratio",
    "price_to_london_high_atr": "atr_multiple",
    "price_to_london_low_atr": "atr_multiple",
    "ny_session_sin": "unit_circle",
    "ny_session_cos": "unit_circle",
    "ny_minutes_to_close": "unit_interval",
}


def _columns(names: Names) -> Columns:
    """Pair non-technical output names with their declared units.

    Args:
        names: Output names of one family.

    Returns:
        ``(name, units)`` pairs in the given order.
    """
    return tuple((name, UNIT_OF[name]) for name in names)


# fmt: off
def _node(family: str, tf: str, deps: Names, outputs: Columns, warmup: int,
          config: Mapping[str, Any], validity: str = "finite_after_warmup") -> FeatureNode:
    """Build one bar-close feature node with float64 outputs and train-independent fit scope.

    Args:
        family: Feature family name, also the implementation lookup key.
        tf: Timeframe label the node belongs to (for example ``M1``).
        deps: Node ids this node depends on.
        outputs: ``(name, units)`` pairs, each stored as float64.
        warmup: Number of leading bars that are null before values are valid.
        config: Configuration values recorded in the node identity.
        validity: Validity policy from ``VALIDITY_POLICIES``.

    Returns:
        The declared feature node.
    """
    return FeatureNode(node_id=f"{tf}.{family}", version="1", dependencies=deps,
                       required_columns=BAR_COLUMNS, timeframe=tf, warmup_bars=warmup,
                       availability="bar_close", validity=validity, fit_scope="none",
                       outputs=tuple(OutputColumn(n, "float64", u) for n, u in outputs),
                       config=config, implementation=IMPLEMENTATIONS.get(family, ()))
# fmt: on


def _technical(
    tf: str, f: Mapping[str, Any], *, with_session_id: bool = False, split_raw_ema: bool = False
) -> list[FeatureNode]:
    """Declare the eleven indicator families of ``build_indicators`` for one timeframe.

    With ``vwap_session`` on and a ``session_id`` column in the bars, the session VWAP distance
    follows the stochastic family, as ``technical_families`` orders it.

    Args:
        tf: Timeframe label used as the node id prefix.
        f: Plain ``features`` configuration mapping.
        with_session_id: Whether the bars of this timeframe carry a ``session_id`` column.
        split_raw_ema: When True on M1, omit raw EMA price levels split out before normalization.

    Returns:
        One node per technical family, in ``TECHNICAL`` order, with ``vwap`` after ``stochastic``
        when it applies.
    """
    periods = [int(p) for p in f["ema_periods"]]
    horizons = [int(h) for h in f["return_horizons"]]
    k, d = int(f["stoch_k"]), int(f["stoch_d"])
    prefix = "" if tf == PRIMARY else f"{tf}_"
    ema_outputs = tuple(
        c
        for p in periods
        for c in (
            (f"ema_{p}", "price"),
            (f"ema_{p}_slope", "price_per_bar"),
            (f"ema_{p}_dist", "ratio"),
        )
        if not (split_raw_ema and tf == PRIMARY and c[0] in RAW_PRICE_LEVEL_COLUMNS)
    )
    # family: (outputs with units, warmup bars, configuration); warmup is the measured leading-null run.
    # fmt: off
    specs: dict[str, tuple[Columns, int, dict[str, Any]]] = {
        "ema": (ema_outputs, 2, {"periods": periods}),
        "macd": ((("macd", "price"), ("macd_signal", "price"), ("macd_hist", "price")), 1, {"fast": f["macd_fast"], "slow": f["macd_slow"], "signal": f["macd_signal"]}),
        "rsi": ((("rsi", "percent"),), 5, {"period": f["rsi_period"]}),
        "atr": ((("atr", "price"),), 1, {"period": f["atr_period"]}),
        "adx": ((("adx", "percent"), ("plus_di", "percent"), ("minus_di", "percent")), 2 * int(f["adx_period"]), {"period": f["adx_period"]}),
        "bollinger": ((("bb_pct_b", "ratio"), ("bb_width", "ratio"), ("bb_mid", "price")), int(f["bb_period"]), {"period": f["bb_period"], "std": f["bb_std"]}),
        "stochastic": ((("stoch_k", "percent"), ("stoch_d", "percent")), k + d - 1, {"k": k, "d": d}),
        "returns": (tuple((f"ret_{h}", "log_return") for h in horizons), max(horizons) + 1, {"horizons": horizons}),
        "realized_vol": ((("realized_vol", "log_return_stdev"),), int(f["realized_vol_period"]) + 1, {"period": f["realized_vol_period"]}),
        "time": ((("tod_sin", "unit_circle"), ("tod_cos", "unit_circle"), ("dow_sin", "unit_circle"), ("dow_cos", "unit_circle")), 1, {}),
        "atr_norm": ((("atr_norm_price", "atr_multiple"),), 2, {"period": f["atr_period"]}),
    }
    # fmt: on
    nodes = []
    for family in TECHNICAL:
        outputs, warmup, config = specs[family]
        deps = (f"{tf}.bars", f"{tf}.atr") if family == "atr_norm" else (f"{tf}.bars",)
        prefixed = tuple((prefix + name, units) for name, units in outputs)
        # RSI is null until the smoothed loss is positive, that is until the first down move. The run
        # is a price-path event, not a bar count, so it is declared as a confirmation event.
        if family == "rsi":
            nodes.append(
                _node(family, tf, deps, prefixed, 0, config, "finite_after_first_confirmation")
            )
            continue
        nodes.append(_node(family, tf, deps, prefixed, warmup, config))
        if family == "stochastic" and with_session_id and bool(f.get("vwap_session", False)):
            nodes.append(_session_vwap_node(tf))
    return nodes


def _session_vwap_node(tf: str) -> FeatureNode:
    """Declare the session VWAP distance of the technical block (``technical_family_frame``).

    It is tick-count weighted, resets per ``session_id``, and its leading run is the bars before
    the first non-zero activity. The distance is normalized by the VWAP, not by ATR.

    Args:
        tf: Timeframe label of the bars that carry ``session_id``.

    Returns:
        The declared feature node, outputs ``{tf}_vwap_dist`` (prefix empty on M1).
    """
    prefix = "" if tf == PRIMARY else f"{tf}_"
    return _node(
        "vwap",
        tf,
        (f"{tf}.bars",),
        ((prefix + "vwap_dist", "ratio"),),
        0,
        {"source": "tick_count_session"},
        "null_when_inactive",
    )


# M1 families that the builder appends after the HTF structure blocks: (extra deps, outputs, warmup,
# configuration, validity). Their position in the matrix is fixed by ``registry_nodes``.
# fmt: off
M1_FAMILIES: dict[str, tuple[Names, Names, int, dict[str, Any], str]] = {
    "structure": ((), STRUCTURE, 33, {}, "finite_after_warmup"),
    "unswept_swings": ((), UNSWEPT_SWINGS, 0, {}, "null_when_inactive"),
    "session_levels": ((), SESSION, 604, {}, "finite_after_warmup"),
    "prev_day_range": ((), ("prev_day_high", "prev_day_low"), 0, {}, "finite_after_prior_day"),
    "volume_spike": ((), ("volume_spike",), 0, {"window": 20}, "finite_after_warmup"),
    "atr_5": ((), ("atr_5",), 0, {"period": 5}, "finite_after_warmup"),
    "atr_points": ((), ("atr_points",), 0, {}, "finite_after_warmup"),
    "sweep_velocity": (("session_levels", "atr_5"), ("sweep_velocity_bullish", "sweep_velocity_bearish"), 604, {"atr_period": 5}, "finite_after_warmup"),
    "wick_ratio": ((), ("wick_ratio",), 0, {}, "finite_after_warmup"),
    "london_distance": (("session_levels", "atr_5"), ("price_to_london_high_atr", "price_to_london_low_atr"), 604, {}, "finite_after_warmup"),
    "ny_session": ((), ("ny_session_sin", "ny_session_cos", "ny_minutes_to_close"), 0, {}, "finite_after_warmup"),
}
# fmt: on


def _m1(family: str) -> FeatureNode:
    """Declare one M1 family from ``M1_FAMILIES``.

    Args:
        family: Key of ``M1_FAMILIES``.

    Returns:
        The declared M1 feature node.
    """
    extra, outputs, warmup, config, validity = M1_FAMILIES[family]
    deps = (f"{PRIMARY}.bars", *(f"{PRIMARY}.{e}" for e in extra))
    return _node(family, PRIMARY, deps, _columns(outputs), warmup, config, validity)


def _candidate_outputs(count: int) -> tuple[tuple[str, str], ...]:
    """Name the optional candidate columns the structure stage adds for ``count`` > 1.

    Args:
        count: Configured ``swing_candidate_count``, between 1 and 3.

    Returns:
        ``(name, units)`` pairs in the order the structure stage keeps them.
    """
    if count <= 1:
        return ()
    units = {
        "": "price",
        "_pivot_time_ms": "epoch_ms",
        "_confirmed_at_ms": "epoch_ms",
        "_age_bars": "bars",
    }
    return tuple(
        (f"swing_{side}_candidate_{slot}{suffix}", units[suffix])
        for side in ("high", "low")
        for slot in range(1, count + 1)
        for suffix in ("", "_pivot_time_ms", "_confirmed_at_ms", "_age_bars")
    )


def _htf_structure_timeframes(features_cfg: DictConfig) -> list[str]:
    """Return the higher timeframes the structure stage emits, in configured order.

    Args:
        features_cfg: The resolved ``features`` configuration node.

    Returns:
        Empty when the structure block is disabled, otherwise every configured non-M1 timeframe.
    """
    if not feature_block_enabled(features_cfg, "structure", False):
        return []
    timeframes = configured_feature_timeframes(
        features_cfg, "structure", DEFAULT_MTF_CONTEXT_TIMEFRAMES
    )
    return [tf for tf in timeframes if str(tf) != PRIMARY]


def _htf_structure_nodes(features_cfg: DictConfig, timeframes: list[str]) -> list[FeatureNode]:
    """Declare the swing levels and BOS flags the structure stage aligns per higher timeframe.

    Args:
        features_cfg: The resolved ``features`` configuration node.
        timeframes: Higher timeframes returned by ``_htf_structure_timeframes``.

    Returns:
        One structure node per timeframe, in the order the builder appends them.
    """
    count = int(OmegaConf.select(features_cfg, "structure.swing_candidate_count", default=1))
    nodes = []
    for tf in timeframes:
        pairs = (
            ("last_swing_high", "price"),
            ("last_swing_low", "price"),
            *_candidate_outputs(count),
            ("bos_up", "flag"),
            ("bos_down", "flag"),
        )
        outputs = tuple((f"{tf}_{name}", units) for name, units in pairs)
        nodes.append(
            _node(
                "htf_structure",
                tf,
                (f"{tf}.bars",),
                outputs,
                0,
                {"timeframe": tf, "swing_candidate_count": count},
                "finite_after_first_confirmation",
            )
        )
    return nodes


def _htf_distance_nodes(timeframes: list[str]) -> list[FeatureNode]:
    """Declare the ATR-scaled distance from the M1 close to each higher-timeframe swing level.

    Args:
        timeframes: Higher timeframes returned by ``_htf_structure_timeframes``.

    Returns:
        One distance node per timeframe, in the order the builder appends them.
    """
    nodes = []
    for tf in timeframes:
        outputs = (
            (f"{tf}_dist_to_swing_high_atr", "atr_multiple"),
            (f"{tf}_dist_to_swing_low_atr", "atr_multiple"),
        )
        deps = (f"{tf}.htf_structure", f"{PRIMARY}.atr_5", f"{PRIMARY}.bars")
        nodes.append(
            _node(
                "htf_structure_distance",
                tf,
                deps,
                outputs,
                0,
                {"timeframe": tf},
                "finite_after_first_confirmation",
            )
        )
    return nodes


def technical_nodes(features_cfg: DictConfig, timeframes: Sequence[str]) -> list[FeatureNode]:
    """Declare the eleven technical families for each timeframe, each preceded by its bars node.

    This is the unit the technical node store keys: one node per family per timeframe, with the
    node identity covering the family's own configuration and the bars it reads.

    Args:
        features_cfg: The resolved ``features`` configuration node.
        timeframes: Uppercase timeframe labels, for example ``("M1", "M5")``.

    Returns:
        For each timeframe in order: its bars node, then the families in ``TECHNICAL`` order.
    """
    f: dict[str, Any] = OmegaConf.to_container(features_cfg, resolve=True)  # type: ignore[assignment]
    nodes: list[FeatureNode] = []
    for tf in timeframes:
        nodes += [_node("bars", tf, (), (), 0, {}), *_technical(tf, f)]
    return nodes


def registry_nodes(
    features_cfg: DictConfig,
    *,
    with_secondary: bool = False,
    with_session_id: bool = False,
    with_activity: bool = False,
) -> list[FeatureNode]:
    """Declare every family for the given ``features`` configuration node.

    The declaration order equals the column order of the built matrix for the same configuration,
    so the checkpoint observation layout is the same whether it is read from the matrix or from
    the declarations. Opt-in blocks are placed where ``build_features`` appends them; each block's
    declaration lives in ``features.pipeline.opt_in_nodes``.

    Args:
        features_cfg: The resolved ``features`` configuration node.
        with_secondary: Whether the build receives a secondary (correlated) series, which adds the
            M1 SMT divergence columns.
        with_session_id: Whether the primary bars carry a ``session_id`` column, which adds the
            session VWAP distance to the M1 technical block when ``vwap_session`` is on.
        with_activity: Whether the primary bars carry tick-count or volume activity, which the
            session VWAP level needs.

    Returns:
        Feature nodes for the primary timeframe, each higher timeframe and each opt-in block.
    """
    f: dict[str, Any] = OmegaConf.to_container(features_cfg, resolve=True)  # type: ignore[assignment]
    htf_tfs = [str(t).upper() for t in f["htf_timeframes"]]
    structure_tfs = _htf_structure_timeframes(features_cfg)
    opt = opt_in_nodes(
        features_cfg,
        secondary=with_secondary,
        htf_timeframes=htf_tfs,
        session_id=with_session_id,
        activity=with_activity,
    )
    nodes = [
        _node("bars", PRIMARY, (), (), 0, {}),
        *_technical(PRIMARY, f, with_session_id=with_session_id, split_raw_ema=True),
    ]
    ffd_cfg = f.get("fixed_width_fractional_difference", {})
    if isinstance(ffd_cfg, dict) and bool(ffd_cfg.get("enabled", False)):
        degree = float(ffd_cfg["degree"])
        threshold = float(ffd_cfg["threshold"])
        ffd_state = fixed_width_fractional_difference_state(degree, threshold)
        nodes.append(
            _node(
                "fixed_width_fractional_difference",
                PRIMARY,
                (f"{PRIMARY}.bars",),
                (("ffd_close", "price"),),
                len(ffd_state.weights) - 1,
                {"degree": degree, "threshold": threshold, "width": len(ffd_state.weights)},
            )
        )
    nodes += opt["smt"]
    for tf in htf_tfs:
        nodes += [_node("bars", tf, (), (), 0, {}), *_technical(tf, f)]
    nodes += opt["po3_tag"]
    nodes += opt["fvg"]
    raw_ema_cols = tuple(
        (f"ema_{int(p)}", "price")
        for p in f["ema_periods"]
        if f"ema_{int(p)}" in RAW_PRICE_LEVEL_COLUMNS
    )
    if raw_ema_cols:
        nodes.append(_node("raw_price_levels", PRIMARY, (f"{PRIMARY}.bars",), raw_ema_cols, 0, {}))
    # A structure timeframe outside htf_timeframes still needs its own bars node.
    for tf in structure_tfs:
        if tf not in htf_tfs:
            nodes.append(_node("bars", tf, (), (), 0, {}))
    nodes.append(_m1("structure"))
    nodes.append(_m1("unswept_swings"))
    nodes += _htf_structure_nodes(features_cfg, structure_tfs)
    nodes += opt["order_blocks"]
    nodes += opt["po3_full"]
    for family in (
        "session_levels",
        "prev_day_range",
        "volume_spike",
        "atr_5",
        "atr_points",
    ):
        nodes.append(_m1(family))
    atr_period = int(f.get("atr_period", 14))
    for tf in htf_tfs:
        nodes.append(
            _node(
                "atr_points",
                tf,
                (f"{tf}.bars",),
                ((f"{tf}_atr_points", "price"),),
                1,
                {"period": atr_period},
            )
        )
    nodes += opt["pd"]
    nodes += [_m1("sweep_velocity"), _m1("wick_ratio")]
    nodes += opt["liquidity"]
    nodes += _htf_distance_nodes(structure_tfs)
    nodes += opt["strategy_sweeps"]
    nodes += opt["strategy"]
    nodes += opt["ltf"]
    nodes += opt["session"]
    nodes += opt["trader"]
    # The builder skips the London ATR distances when the PD context already provides its pair.
    if not bool(OmegaConf.select(features_cfg, "include_pd_context", default=False)):
        nodes.append(_m1("london_distance"))
    nodes += opt["decision_close"]
    nodes.append(_m1("ny_session"))
    nodes += opt["candidates"]
    nodes += opt["entry_ideas"]
    # Bars nodes for opt-in timeframes that no default family declares. They carry no outputs.
    declared_bars = {node.timeframe for node in nodes if node.node_id.endswith(".bars")}
    for tf in sorted(opt_in_timeframes(features_cfg) - declared_bars):
        nodes.append(_node("bars", tf, (), (), 0, {}))
    for binding in expression_bindings(f.get("expressions") or []):
        tf, name = binding["timeframe"], binding["name"]
        if not any(n.node_id == f"{tf}.bars" for n in nodes):
            nodes.append(_node("bars", tf, (), (), 0, {}))
        column = name if tf == PRIMARY else f"{tf}_{name}"
        nodes.append(
            FeatureNode(
                node_id=f"{tf}.expression_{name}",
                version="1",
                dependencies=(f"{tf}.bars",),
                required_columns=BAR_COLUMNS,
                timeframe=tf,
                warmup_bars=0,
                availability="bar_close",
                validity="finite_after_first_confirmation",
                outputs=(OutputColumn(column, "float64", "ratio"),),
                fit_scope="none",
                config=binding,
                implementation=(compute_expression_series,),
            )
        )
    return nodes
