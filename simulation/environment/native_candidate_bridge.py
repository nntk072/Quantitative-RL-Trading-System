"""Opt-in live-environment path for the candidate-geometry observation (NATIVE-DECISIONING item 5).

When ``TradingEnv`` is built with ``native_candidate_observation=True`` (default off), its candidate
observation and trade-setup mask are computed by the native ``qrl_native`` decisioning binding instead of
``candidate_geometry_observation.build_candidate_geometry_observation`` and ``_trade_setup_mask_for_step``.

What is native: the reference quote and its tick-book window, the trade-setup mask, the source zone, the
signal quality, the protective distance bounds (through the strategy's menus), the passive-limit price, the
admission of the market and limit slots, and the frame. What stays Python, and is passed in as a value: the
session clock (``_session_remaining``, which needs the session calendar: DATA), the candidate age
(``_candidate_age_fraction``, from the event identities), and the strategy's three reads (``sl_candidates``,
``sl_reference`` and ``manipulation_filter``), which the strategy computes.

The flag off path is not touched by this module. Requires the ``qrl_native`` wheel; a missing wheel raises
ImportError when the flag is on. The tick book is converted once per environment and cached on it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from decisioning.trade_setup import TRADE_SETUP_CANDIDATES, TRADE_SETUP_CATEGORY_COUNT
from simulation.environment import candidate_geometry_observation as geometry


def _native() -> Any:
    """Return the qrl_native module, failing clearly when the wheel is missing.

    Returns:
        The imported qrl_native module.

    Raises:
        ImportError: When the native wheel is not installed.
    """
    try:
        import qrl_native  # type: ignore[import-not-found, import-untyped, unused-ignore]
    except ImportError as exc:  # pragma: no cover - exercised only without the wheel
        raise ImportError(
            "native_candidate_observation=True requires the qrl_native wheel"
        ) from exc
    return qrl_native


def _tick_book(env: Any, native: Any) -> Any | None:
    """Return the native tick book of the env, built once and cached on the env, or None.

    Args:
        env: The trading environment whose tick book is read.
        native: The qrl_native module.

    Returns:
        The native tick book, or None when the env has no tick book.
    """
    tickbook = getattr(env, "_tickbook", None)
    if tickbook is None:
        return None
    cached = getattr(env, "_native_tick_book", None)
    if cached is None:
        cached = native.NativeTickBook(
            [int(value) for value in tickbook._ts],
            [float(value) for value in tickbook._bid],
            [float(value) for value in tickbook._ask],
        )
        env._native_tick_book = cached
    return cached


def _no_trade_mask() -> list[float]:
    """Return the mask that allows only the no-trade action.

    Returns:
        A list of trade-setup category flags with only the no-trade entry set.
    """
    mask = [0.0] * TRADE_SETUP_CATEGORY_COUNT
    mask[0] = 1.0
    return mask


def native_trade_setup_mask(env: Any, step_idx: int) -> np.ndarray[Any, Any]:
    """The trade-setup mask of one step, computed natively; equal to ``env._trade_setup_mask_for_step``.

    Args:
        env: The trading environment at the decision step.
        step_idx: Decision bar index.

    Returns:
        The float32 trade-setup mask for the step.
    """
    native = _native()
    if not bool(getattr(env, "trade_setup_actions", False)) or not 0 <= step_idx < int(env._n_bars):
        values = _no_trade_mask()
    else:
        raw = env._features_arr[step_idx, env._trade_setup_feature_indices]
        values = list(
            native.native_trade_setup_mask(
                [float(value) for value in raw],
                [int(value) for value in env._trade_setup_candidate_ids],
            )
        )
    return np.asarray(values, dtype=np.float32)


def _strategy_reads(
    env: Any, direction: int, row: Any
) -> tuple[list[tuple[str, float]], float | None, str | None]:
    """Read the strategy stop candidates, its fallback reference and its manipulation filter.

    Args:
        env: The trading environment whose strategy is read.
        direction: Trade direction of the candidate.
        row: Feature row of the decision bar.

    Returns:
        The named stop candidates, the fallback reference if any, and the manipulation filter.
    """
    strategy = env.strategy
    raw = [
        (str(name), float(price))
        for name, price in strategy.sl_candidates(direction=direction, row=row)
    ]
    reference: float | None = None
    if not raw and hasattr(strategy, "sl_reference"):
        value = strategy.sl_reference(direction=direction, row=row)
        reference = None if value is None else float(value)
    manipulation = getattr(strategy, "manipulation_filter", None)
    return raw, reference, None if manipulation is None else str(manipulation)


def _entry_reference(env: Any, direction: int, row: Any) -> float | None:
    """The strategy's ``sl_reference`` value at the decision bar, for the entry's stop reference.

    Production records it at the open (``_open_entry_position``) whenever the placed stop is named ``sl_reference``,
    whether or not the value was also the fallback candidate of ``_strategy_reads``.

    Args:
        env: The trading environment whose strategy is read.
        direction: Trade direction of the candidate.
        row: Feature row of the decision bar.

    Returns:
        The finite reference price, or ``None`` when the strategy does not define it.
    """
    strategy = env.strategy
    if not hasattr(strategy, "sl_reference"):
        return None
    value = strategy.sl_reference(direction=direction, row=row)
    return None if value is None or not np.isfinite(float(value)) else float(value)


def native_candidate_observation(
    env: Any, step_idx: int | None = None
) -> dict[str, np.ndarray[Any, Any]]:
    """The candidate observation of one step, computed natively; same keys and dtypes as the reference.

    Args:
        env: The trading environment at the decision step.
        step_idx: Decision bar index; defaults to the env step.

    Returns:
        Observation entries keyed as the Python reference, with the same dtypes.
    """
    native = _native()
    index = int(env.step_idx if step_idx is None else step_idx)
    in_range = 0 <= index < int(env._n_bars)
    enabled = bool(getattr(env, "candidate_geometry_actions", False))
    setup_ids = getattr(env, "_trade_setup_candidate_ids", None)
    setup_list = None if setup_ids is None else [int(value) for value in setup_ids]

    row_names: list[str] = []
    row_values: list[float] = []
    decision_ms = 0
    inputs: dict[str, Any] = {
        "enabled": enabled,
        "in_range": in_range,
        "setup_ids": setup_list,
        "point_size": float(env.cost_model.point_size),
        "default_spread_points": float(env.cost_model.spread_points),
        "commission_per_lot": float(getattr(env.cost_model, "commission_per_lot", 0.0)),
        "point_value": float(getattr(env.cost_model, "point_value", 1.0)),
        "contract_size": float(getattr(env, "contract_size", float("nan"))),
        "tick_fill_slippage_points": float(getattr(env, "tick_fill_slippage_points", 0.0)),
        "limit_order_max_ttl_bars": int(env.limit_order_max_ttl_bars),
        "limit_order_max_offset_atr": float(env.limit_order_max_offset_atr),
        "bar_time_ns": 0,
        "tick_bar_minutes": max(1, int(round(float(env._minutes_per_step)))),
        "tick_execution_required": bool(getattr(env, "tick_execution_required", False)),
        "bar_close": 0.0,
        "bar_spread_points": None,
        "atr": None,
        "session": None,
        "trade_setup_mask": _no_trade_mask(),
    }
    ages: dict[int, float | None] = {}
    snapshots: dict[int, tuple[list[tuple[str, float]], float | None, str | None]] = {}
    row: Any = None
    if enabled and in_range:
        row = env._feature_row_at(index)
        index_map = row.index
        row_names = sorted(index_map, key=index_map.__getitem__)
        row_values = [float(row._values[index_map[name]]) for name in row_names]
        decision_ms = int(row.decision_at_ms)
        bar = env._bar_at(index)
        inputs["bar_time_ns"] = pd.Timestamp(env._bar_time(index)).value
        inputs["bar_close"] = float(bar.close)
        inputs["bar_spread_points"] = float(bar.spread)
        inputs["atr"] = geometry._resolve_atr(row)
        session = geometry._session_remaining(env, index)
        inputs["session"] = None if session is None else (int(session[0]), float(session[1]))
        mask_fn = getattr(env, "_trade_setup_mask_for_step", None)
        mask_values = mask_fn(index) if callable(mask_fn) else native_trade_setup_mask(env, index)
        inputs["trade_setup_mask"] = list(map(float, mask_values))
        for candidate_id in range(1, TRADE_SETUP_CATEGORY_COUNT):
            if inputs["trade_setup_mask"][candidate_id] > 0.0:
                ages[candidate_id] = geometry._candidate_age_fraction(env, row, candidate_id, index)

    env_constants = {
        "min_sl_points": float(env.min_sl_points),
        "min_sl_atr_mult": float(env.min_sl_atr_mult),
        "buffer_pts": float(env.sl_buffer_pts),
        "rr_bounds": (float(env.rr_ratio_range[0]), float(env.rr_ratio_range[1])),
        "htf": [str(value) for value in env._target_timeframes],
        "point_size": float(env.cost_model.point_size),
    }

    def bounds(candidate_id: int, entry_price: float) -> list[float] | None:
        """Return the protective bounds of one candidate at one entry price, or None when absent.

        Args:
            candidate_id: Trade-setup candidate identifier.
            entry_price: Price the candidate would enter at.

        Returns:
            The bounds list, or None when the candidate has no recorded bounds.
        """
        candidate = TRADE_SETUP_CANDIDATES[candidate_id]
        direction = int(candidate.direction)
        if direction not in snapshots:
            snapshots[direction] = _strategy_reads(env, direction, row)
        raw, reference, manipulation = snapshots[direction]
        env_values = dict(env_constants, max_tp_distance=float(env._max_tp_here()))
        result = native.native_geometry_distances(
            raw,
            reference,
            manipulation,
            row_names,
            row_values,
            decision_ms,
            str(candidate.idea),
            str(candidate.setup_timeframe),
            direction,
            float(entry_price),
            float(inputs["atr"]),
            env_values,
        )
        return None if result is None else list(result)

    out = native.native_candidate_step(
        _tick_book(env, native) if in_range and enabled else None,
        row_names,
        row_values,
        ages,
        inputs,
        bounds,
    )
    return {
        "candidate_ids": np.asarray(out["candidate_ids"], dtype=np.int64),
        "candidate_features": np.asarray(out["features"], dtype=np.float32).reshape(
            len(out["candidate_ids"]), -1
        ),
        "candidate_mask": np.asarray(out["mask"], dtype=np.bool_),
    }


__all__ = ["native_candidate_observation", "native_trade_setup_mask"]
