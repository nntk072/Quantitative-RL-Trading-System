"""Trade-setup and strategy entry inputs of the native kernel (NATIVE-ENVIRONMENT, D-71).

``attach_trade_setup`` hands the native environment, once per episode configuration, the values the trade-setup
entry path needs for every decision bar: the feature row as menu columns, the candidate-eligibility mask, both
strategy reads (a long and a short, since the agent chooses the direction after the bar is built), the minimum
stop distance, the reachable take-profit distance and the ATR. Decoding and placement stay in the decisioning
crate; this module reads the production environment and never changes it.

The strategy's three reads (``sl_candidates``, ``sl_reference``, ``manipulation_filter``) are the same calls
``native_candidate_bridge`` makes, so the observation path and the entry path read the strategy identically.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simulation.environment import candidate_geometry_observation as geometry
from simulation.environment.native_candidate_bridge import (
    _entry_reference,
    _strategy_reads,
    native_trade_setup_mask,
)

_NS_PER_MS = 1_000_000


def _schema_flags(env: Any) -> dict[str, bool]:
    """Read the declared trade-setup schema flags from the environment's action schema.

    Args:
        env: The production trading environment.

    Returns:
        The five schema flags the native schema is built from.

    Raises:
        ValueError: When the environment has no trade-setup action schema.
    """
    schema = getattr(env, "action_schema", None)
    # The strategy schema (`strategy_actions`) carries the same stop/target flags and no entry execution; the kernel's
    # strategy path places from the same bridge inputs, so both schemas attach here.
    if schema is None or not (
        bool(getattr(env, "trade_setup_actions", False))
        or bool(getattr(env, "strategy_actions", False))
    ):
        raise ValueError(
            "attach_trade_setup requires env.trade_setup_actions or env.strategy_actions"
        )
    return {
        "has_sl_mode": bool(schema.has_sl_mode),
        "has_tp_mode": bool(schema.has_tp_mode),
        "has_multi_tp": bool(schema.has_multi_tp),
        "has_simplex": bool(schema.has_simplex),
        "has_entry_execution": bool(getattr(schema, "has_entry_execution", False)),
    }


def trade_setup_spec(env: Any) -> dict[str, Any]:
    """The per-configuration trade-setup values: schema flags, decoder parameters and placement parameters.

    Args:
        env: The production trading environment.

    Returns:
        The spec dict read by ``TradingEnvironment.attach_trade_setup``.
    """
    flags = _schema_flags(env)
    params: dict[str, Any] = {
        "risk_frac_range": tuple(float(value) for value in env.risk_frac_range),
        "allow_ema_exit": bool(env.allow_ema_exit),
        "default_sl_mode": str(env.sl_mode),
        "config_tp_mode": str(env.tp_mode),
        "allow_agent_tp_mode": bool(env.allow_agent_tp_mode),
        "sl_mode_defer_threshold": float(env.sl_mode_defer_threshold),
        "tp_mode_defer_threshold": float(env.tp_mode_defer_threshold),
        "entry_limits": (
            {
                "max_offset_atr": float(env.limit_order_max_offset_atr),
                "max_ttl_bars": int(env.limit_order_max_ttl_bars),
            }
            if flags["has_entry_execution"]
            else None
        ),
    }
    placement: dict[str, Any] = {
        "buffer_pts": float(env.sl_buffer_pts),
        # The production placement passes the point size as the price increment (policy_actions.py).
        "price_increment": float(env.cost_model.point_size),
        # TradingEnv has no front-run offset: the reference default of place_strategy_order is 0.0.
        "target_front_run_pts": 0.0,
        "htf": [str(value) for value in env._target_timeframes],
        "entry_timeframe_floor": "M1",
        "standard_deviation_timeframes": None,
        "rr_bounds": (float(env.rr_ratio_range[0]), float(env.rr_ratio_range[1])),
        "allow_multi_tp": bool(env.allow_multi_tp),
        "allow_simplex": bool(env.allow_simplex),
        "ema_runner_fraction": float(env.ema_runner_fraction),
        "point_size": float(env.cost_model.point_size),
        "require_trade_through": bool(env.limit_order_require_trade_through),
    }
    return {**flags, "params": params, "placement": placement}


def _menu_columns(env: Any, row: Any) -> tuple[list[tuple[str, float]], int]:
    """The feature row as ordered ``(name, value)`` pairs, and its decision time in milliseconds.

    Args:
        env: The production trading environment.
        row: Feature row of the decision bar.

    Returns:
        The columns in the row's order and the decision time in whole milliseconds.
    """
    index_map = row.index
    names = sorted(index_map, key=index_map.__getitem__)
    columns = [(name, float(row._values[index_map[name]])) for name in names]
    return columns, int(row.decision_at_ms)


def _placement_bar(env: Any, index: int) -> dict[str, Any]:
    """One decision bar of the trade-setup inputs.

    Args:
        env: The production trading environment.
        index: Decision bar index.

    Returns:
        The bar dict read by ``TradingEnvironment.attach_trade_setup``.
    """
    row = env._feature_row_at(index)
    columns, decision_ms = _menu_columns(env, row)
    atr = geometry._resolve_atr(row)
    atr_value = float("nan") if atr is None else float(atr)
    # Minimum stop distance of policy_actions.py: the configured floor, raised by the ATR multiple when valid.
    min_dist = float(env.min_sl_points)
    if np.isfinite(atr_value) and atr_value > 0.0:
        min_dist = max(min_dist, float(env.min_sl_atr_mult) * atr_value)
    max_tp_dist = getattr(env, "_max_tp_dist", None)
    max_tp = float("nan")
    if max_tp_dist is not None and 0 <= index < len(max_tp_dist):
        max_tp = float(max_tp_dist[index])
    long_reads = _strategy_reads(env, 1, row)
    short_reads = _strategy_reads(env, -1, row)
    mask = native_trade_setup_mask(env, index)
    stop_pattern_bands: list[list[tuple[float, float | None]]] | None = None
    if bool(getattr(env, "trade_pattern_filter", False)):
        from decisioning.trade_setup import NO_TRADE_ID, trade_setup_candidate
        from simulation.entry_candidate_mask import pattern_filtered_candidate_mask
        from trading.orders.patterns import (
            _pattern_matches,
            _trade_side,
            session_of,
            validate_trade_patterns,
        )

        patterns = validate_trade_patterns(getattr(env, "allowed_trade_patterns", None))
        time = env._pattern_times[index]
        h1_trend = float(env._pattern_h1_trend[index])
        atr_m15 = float(env._pattern_atr_m15[index])
        session = session_of(time)
        mask = pattern_filtered_candidate_mask(
            mask,
            patterns=patterns,
            time=time,
            h1_trend=h1_trend,
        )
        atr_valid = bool(np.isfinite(atr_m15) and atr_m15 > 0.0)
        stop_pattern_bands = []
        for cid in range(len(mask)):
            if cid == NO_TRADE_ID:
                stop_pattern_bands.append([])
                continue
            cand = trade_setup_candidate(cid)
            side = _trade_side(int(cand.direction), h1_trend)
            bands: list[tuple[float, float | None]] = []
            for pattern in patterns:
                if _pattern_matches(
                    pattern,
                    setup=str(cand.idea),
                    timeframe=str(cand.setup_timeframe),
                    direction=int(cand.direction),
                    session=session,
                    side=side,
                    stop_ratio=None,
                    check_stop=False,
                ):
                    if "stop_atr" not in pattern:
                        bands.append((0.0, None))
                    elif atr_valid:
                        lo, hi = pattern["stop_atr"]
                        bands.append(
                            (float(lo) * atr_m15, None if hi is None else float(hi) * atr_m15)
                        )
            stop_pattern_bands.append(bands)
    return {
        "mask": [float(value) for value in mask],
        "columns": list(columns),
        "decision_ns": decision_ms * _NS_PER_MS,
        "strategy_long": _strategy_dict(long_reads, _entry_reference(env, 1, row)),
        "strategy_short": _strategy_dict(short_reads, _entry_reference(env, -1, row)),
        "min_dist": min_dist,
        "max_tp_distance": max_tp,
        "atr": atr_value,
        "stop_pattern_bands": stop_pattern_bands,
    }


def _strategy_dict(
    reads: tuple[list[tuple[str, float]], float | None, str | None],
    entry_reference: float | None = None,
) -> dict[str, Any]:
    """Shape the strategy reads as the native snapshot dict.

    Args:
        reads: The candidates, the fallback reference and the manipulation filter of one direction.
        entry_reference: The strategy's ``sl_reference`` value at the decision bar, recorded as the entry's stop
            reference when the placed stop is ``sl_reference``.

    Returns:
        The snapshot dict read by the native parser.
    """
    candidates, reference, manipulation = reads
    return {
        "sl_candidates": [(name, price) for name, price in candidates],
        "sl_reference": reference,
        "entry_reference": entry_reference,
        "manipulation_filter": manipulation,
    }


def trade_setup_bars(env: Any) -> list[dict[str, Any]]:
    """The placement inputs of every decision bar of the environment.

    Args:
        env: The production trading environment.

    Returns:
        One bar dict per decision bar, in dataset order.
    """
    return [_placement_bar(env, index) for index in range(int(env._n_bars))]


def attach_trade_setup(native_env: Any, env: Any) -> None:
    """Attach the trade-setup inputs of ``env`` to the native environment.

    Args:
        native_env: The native ``TradingEnvironment`` built for the same dataset.
        env: The production trading environment.
    """
    native_env.attach_trade_setup(trade_setup_spec(env), trade_setup_bars(env))


__all__ = ["attach_trade_setup", "trade_setup_bars", "trade_setup_spec"]
