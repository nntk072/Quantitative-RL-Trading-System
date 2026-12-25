"""Causal fixed-width candidate-geometry observations for trade-setup policies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from decisioning.trade_setup import (
    CANDIDATE_GEOMETRY_FEATURE_NAMES,
    NO_TRADE_ID,
    TRADE_SETUP_CANDIDATES,
    candidate_geometry_slot,
    candidate_geometry_slot_count,
    candidate_geometry_slot_semantics,
)
from features.context.entry_ideas import entry_idea_context
from features.context.trade_setup_candidates import trade_setup_candidate_event_identities
from market_data.transforms.sessions import session_reference_index
from trading.orders import limit_price_from_atr_offset, place_strategy_order

from .mixin_base import _price_increment_for

_FEATURE_INDEX = {name: index for index, name in enumerate(CANDIDATE_GEOMETRY_FEATURE_NAMES)}


def _finite(value: Any) -> float | None:
    """Convert a scalar to a finite float when possible.

    Args:
        value: Scalar-like value to convert.

    Returns:
        A finite float, or ``None`` for invalid and non-finite values.
    """
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _source_zone(
    row: Any, candidate: Any, context: dict[str, Any] | None = None
) -> tuple[float, float] | None:
    """Resolve causal source-zone geometry used by candidate proposal audits.

    Args:
        row: Causal feature row containing source-zone values.
        candidate: Setup definition identifying the source idea and timeframe.
        context: Optional precomputed entry-idea context for the candidate direction.

    Returns:
        Source-zone low and high bounds, or ``None`` when unavailable.
    """
    if candidate.idea == "standard_deviation":
        timeframe = str(candidate.setup_timeframe).upper()
        prefix = "" if timeframe == "M1" else f"{timeframe}_"
        low = _finite(row.get(f"{prefix}standard_deviation_band_low", np.nan))
        high = _finite(row.get(f"{prefix}standard_deviation_band_high", np.nan))
        if low is not None and high is not None and low <= high:
            return low, high
        return None

    context = (
        entry_idea_context(row, int(candidate.direction), include_zones=True)
        if context is None
        else context
    )
    matching = [
        zone
        for zone in context.get("zones", ())
        if str(zone.get("idea", "")) == str(candidate.idea)
        and str(zone.get("timeframe", "")).upper() == str(candidate.setup_timeframe).upper()
    ]
    if candidate.idea == "po3":
        ifvg = [zone for zone in matching if str(zone.get("family", "")).lower() == "ifvg"]
        if ifvg:
            matching = ifvg
    if not matching:
        return None

    def _sort_value(zone: dict[str, Any], key: str, default: float) -> float:
        """Return a sortable value, using a fallback for malformed zone fields.

        Args:
            zone: Candidate source zone being ordered.
            key: Numeric zone field used in the sort key.
            default: Fallback value when the zone field is invalid.

        Returns:
            Parsed finite value or the supplied fallback.
        """
        value = _finite(zone.get(key))
        return default if value is None else value

    matching.sort(
        key=lambda zone: (
            _sort_value(zone, "start_time_ns", 0.0),
            _sort_value(zone, "low", np.inf),
            _sort_value(zone, "high", np.inf),
        ),
        reverse=True,
    )
    low = _finite(matching[0].get("low"))
    high = _finite(matching[0].get("high"))
    if low is None or high is None or low > high:
        return None
    return low, high


def _reference_quote(env: Any, index: int) -> tuple[float, float] | None:
    """Use the last causal tick in the decision bar, with bar-price fallback.

    Args:
        env: Environment providing the tick book and bar quote.
        index: Completed decision-bar index.

    Returns:
        Valid bid and ask values, or ``None`` when a required quote is absent.
    """
    bar = env._bar_at(index)
    if getattr(env, "_tickbook", None) is not None:
        bar_time = pd.Timestamp(env._bar_time(index))
        last_quote = env._tickbook.last_bar_quote_ns(
            bar_time, bar_minutes=max(1, int(round(float(env._minutes_per_step))))
        )
        if last_quote is not None:
            _quote_time, bid, ask = last_quote
            return float(bid), float(ask)
        if bool(getattr(env, "tick_execution_required", False)):
            return None
    bid, ask = env._bar_quote(bar)
    if not (np.isfinite(bid) and np.isfinite(ask) and 0.0 < bid <= ask):
        return None
    return float(bid), float(ask)


_NATIVE_SESSION_FALLBACK = object()


def _native_session_remaining(env: Any, now: pd.Timestamp, source_date: str) -> Any:
    """Scheduled-close New York case through ``qrl_native`` (NATIVE-DECISIONING B6, flag ``_native_session_clock``).

    Returns the native result, ``None`` (closed or invalid, as the Python path does), or the fallback sentinel when
    the case is outside the native scope: another timezone, another source clock model, or no scheduled close for
    the date. The extension must be importable when the flag is on; a missing module raises (fails closed).

    Args:
        env: Environment providing the session settings.
        now: Decision timestamp.
        source_date: Source-clock date of the decision, as ISO text.

    Returns:
        The native result, None when closed or invalid, or the fallback sentinel outside the native scope.
    """
    if str(getattr(env, "_source_clock_model", "native")) != "native":
        return _NATIVE_SESSION_FALLBACK
    if getattr(env, "_session_timezone", None) != "America/New_York":
        return _NATIVE_SESSION_FALLBACK
    closes = getattr(env, "_scheduled_session_closes", {})
    close_text = closes.get(source_date) if isinstance(closes, dict) else None
    if not (isinstance(close_text, str) and close_text.strip()):
        return _NATIVE_SESSION_FALLBACK
    # raises ImportError when the extension is absent
    from qrl_native import (  # type: ignore[import-not-found, import-untyped, unused-ignore]
        ny_session_remaining,
    )

    def hhmm(text: str) -> tuple[int, int]:
        """Parses an ``HH:MM`` clock string into its hour and minute.

        Args:
            text: Clock string in HH:MM form.

        Returns:
            Hour and minute as integers.
        """
        hour, minute = str(text).strip().split(":")
        return int(hour), int(minute)

    try:
        close_hhmm = hhmm(close_text)
        start_hhmm = hhmm(getattr(env, "_session_start", ""))
    except ValueError:
        return None
    if now.tz is None:
        return _NATIVE_SESSION_FALLBACK
    utc_seconds = int(now.tz_convert("UTC").timestamp())
    result = ny_session_remaining(utc_seconds, close_hhmm, start_hhmm, float(env._minutes_per_step))
    return None if result is None else (int(result[0]), float(result[1]))


def _session_remaining(env: Any, index: int) -> tuple[int, float] | None:
    """Measure the time left to the configured session close without reading future rows.

    Args:
        env: Environment providing session times and bar duration.
        index: Completed decision-bar index.

    Returns:
        ``(bars_remaining, fraction_of_session_remaining)`` with the fraction clipped to
        ``[0, 1]``, or ``None`` when the session is closed or has no remaining time.

    Raises:
        ValueError: If the legacy FTMO source clock is configured and the bar timestamp is
            timezone-naive.
    """
    now = pd.Timestamp(env._bar_time(index))
    source_date = now.date().isoformat()
    session_timezone = getattr(env, "_session_timezone", None)
    source_clock_model = str(getattr(env, "_source_clock_model", "native"))
    if getattr(env, "_native_session_clock", False):
        native = _native_session_remaining(env, now, source_date)
        if native is not _NATIVE_SESSION_FALLBACK:
            return cast(tuple[int, float] | None, native)

    def source_clock_time(wall_time: str) -> pd.Timestamp:
        """Convert a scheduled close to the configured session timezone.

        Args:
            wall_time: Scheduled close as a source-clock ``HH:MM`` value.

        Returns:
            The scheduled close in the configured session zone.

        Raises:
            ValueError: If the ``ftmo_mt5_us_dst`` source clock is used with a timezone-naive
                current timestamp.
        """
        wall = pd.Timestamp(f"{source_date} {wall_time}")
        if source_clock_model == "native":
            source_tz = now.tz or session_timezone
            if source_tz is None:
                return wall
            return wall.tz_localize(source_tz).tz_convert(session_timezone or source_tz)
        source = pd.DatetimeIndex([wall])
        if source_clock_model == "ftmo_mt5_us_dst":
            if now.tz is None:
                raise ValueError("legacy FTMO source clock requires timezone-aware timestamps")
            source = source.tz_localize(now.tz)
        source_instant = session_reference_index(source, source_clock_model)[0]
        return source_instant.tz_convert(session_timezone) if session_timezone else source_instant

    closes = getattr(env, "_scheduled_session_closes", {})
    close_text = closes.get(source_date) if isinstance(closes, dict) else None
    try:
        if source_clock_model != "native":
            now_source = pd.DatetimeIndex([now])
            if source_clock_model == "ftmo_mt5_us_dst" and now_source.tz is None:
                return None
            now = session_reference_index(now_source, source_clock_model)[0]
        if session_timezone is not None:
            now = now.tz_convert(session_timezone)
        scheduled_close = isinstance(close_text, str) and bool(close_text.strip())
        if not scheduled_close:
            close_text = str(getattr(env, "_session_end", ""))
        if not close_text:
            return None
        if scheduled_close:
            close = source_clock_time(close_text)
        elif session_timezone is not None:
            close = pd.Timestamp(f"{source_date} {close_text}").tz_localize(session_timezone)
        elif now.tz is not None:
            close = pd.Timestamp(f"{source_date} {close_text}").tz_localize(now.tz)
        else:
            close = pd.Timestamp(f"{source_date} {close_text}")
        start_text = str(getattr(env, "_session_start", ""))
        if session_timezone is not None:
            session_start = pd.Timestamp(f"{source_date} {start_text}").tz_localize(
                session_timezone
            )
        elif now.tz is not None:
            session_start = pd.Timestamp(f"{source_date} {start_text}").tz_localize(now.tz)
        else:
            session_start = pd.Timestamp(f"{source_date} {start_text}")
    except (TypeError, ValueError):
        return None
    decision_time = now + pd.Timedelta(minutes=float(env._minutes_per_step))
    session_duration = (close - session_start).total_seconds()
    seconds_remaining = (close - decision_time).total_seconds()
    if session_duration <= 0.0 or seconds_remaining <= 0.0:
        return None
    minutes_per_step = max(float(env._minutes_per_step), 1e-9)
    bars_remaining = max(1, int(np.ceil(seconds_remaining / (60.0 * minutes_per_step))))
    return bars_remaining, float(np.clip(seconds_remaining / session_duration, 0.0, 1.0))


def _resolve_atr(row: Any) -> float | None:
    """Read the decision ATR, preferring ``atr_5`` and refusing a present but invalid value.

    Args:
        row: Causal feature row with ``atr_5`` and optionally ``atr``.

    Returns:
        Positive finite ATR, or ``None`` when the value is absent, non-finite or not positive.
    """
    atr = _finite(row.get("atr_5", row.get("atr", np.nan)))
    if atr is None or atr <= 0.0:
        return None
    return atr


def _candidate_age_fraction(env: Any, row: Any, candidate_id: int, index: int) -> float | None:
    """Measure candidate age from its latest identified source event.

    Args:
        env: Environment supplying the decision timestamp and age limit.
        row: Causal feature row containing candidate event identities.
        candidate_id: Stable trade-setup identifier.
        index: Completed bar index used for the decision.

    Returns:
        Age as a fraction of the configured limit, or ``None`` when invalid.
    """
    identities = trade_setup_candidate_event_identities(row, [candidate_id])
    if len(identities) != 1 or identities[0].status != "identified":
        return None
    source_times = [int(value) for _, value in identities[0].source_event_times_ns]
    if not source_times:
        return None
    decision_ns = pd.Timestamp(env._bar_time(index)).value + int(
        round(float(env._minutes_per_step) * 60.0 * 1_000_000_000)
    )
    age_bars = (decision_ns - max(source_times)) / max(
        float(env._minutes_per_step) * 60.0 * 1_000_000_000, 1.0
    )
    max_age = max(1, int(getattr(env, "candidate_max_age_bars", 1)))
    if age_bars < 0.0 or age_bars > max_age:
        return None
    return float(np.clip(age_bars / max_age, 0.0, 1.0))


def _max_tp_at(env: Any, index: int) -> float:
    """Reachable take-profit distance at the decision ``index``, or NaN when none.

    ``env._max_tp_here`` reads the environment's current step, which is not the index the candidate observation is
    built for (a native episode builds it at its own index), so the per-bar array is read at ``index`` directly.

    Args:
        env: Environment holding the per-bar reachable take-profit array.
        index: Decision bar index.

    Returns:
        The reachable take-profit distance, or NaN when the array is absent or out of range.
    """
    if not hasattr(env, "_max_tp_dist"):
        reader = getattr(env, "_max_tp_here", None)
        return float(reader()) if reader is not None else float("nan")
    distances = env._max_tp_dist
    if distances is None or not 0 <= index < len(distances):
        return float("nan")
    return float(distances[index])


def _geometry_distances(
    env: Any,
    row: Any,
    candidate: Any,
    entry_price: float,
    atr: float,
    max_tp_distance: float | None = None,
) -> tuple[float, float, float, float] | None:
    """Calculate executable stop and target distance ranges in ATR units.

    Args:
        env: Environment providing strategy, risk, and instrument settings.
        row: Causal feature row used to construct protective levels.
        candidate: Stable setup proposal whose geometry is being measured.
        entry_price: Proposed executable entry price.
        atr: Positive average true range used for normalization.
        max_tp_distance: Reachable take-profit distance at the decision bar; read from the environment's current step
            when omitted.

    Returns:
        Minimum and maximum stop and target distances, or ``None`` if unavailable.
    """
    placed = place_strategy_order(
        env.strategy,
        direction=int(candidate.direction),
        entry_price=float(entry_price),
        feat_row=row,
        min_dist=float(env._min_sl_distance(row)),
        sl_fraction=0.5,
        tp_fraction=0.5,
        exit_mode="structural",
        buffer_pts=float(env.sl_buffer_pts),
        max_tp_distance=float(env._max_tp_here() if max_tp_distance is None else max_tp_distance),
        rr_bounds=(float(env.rr_ratio_range[0]), float(env.rr_ratio_range[1])),
        htf=tuple(str(value) for value in env._target_timeframes),
        entry_timeframe_floor=str(candidate.setup_timeframe),
        standard_deviation_timeframes=(
            (str(candidate.setup_timeframe),)
            if str(candidate.idea) == "standard_deviation"
            else None
        ),
        allow_multi_tp=False,
        allow_simplex=True,
        price_increment=_price_increment_for(env),
        trade_setup=candidate,
    )
    stop_distances = [abs(float(entry_price) - float(price)) / atr for _, price in placed.sl_menu]
    target_distances = [abs(float(price) - float(entry_price)) / atr for _, price in placed.tp_menu]
    if not stop_distances or not target_distances:
        return None
    values = (
        min(stop_distances),
        max(stop_distances),
        min(target_distances),
        max(target_distances),
    )
    return values if all(np.isfinite(value) and value > 0.0 for value in values) else None


def _feature_vector(
    *,
    candidate: Any,
    entry_type: str,
    entry_price: float,
    reference_price: float,
    zone: tuple[float, float],
    atr: float,
    spread: float,
    round_trip_cost: float,
    distances: tuple[float, float, float, float],
    ttl_fraction: float,
    age_fraction: float,
    session_fraction: float,
    source_zone_width_atr: float,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Encode one proposal's causal geometry using the versioned feature order.

    Args:
        candidate: Stable setup semantics for the proposal.
        entry_type: Either ``market`` or ``limit``.
        entry_price: Proposed entry price.
        reference_price: Causal market price used for relative offsets.
        zone: Low and high bounds of the source zone.
        atr: Positive average true range.
        spread: Current bid-ask spread in price units.
        round_trip_cost: Estimated round-trip execution cost in price units.
        distances: Stop and target distance bounds in ATR units.
        ttl_fraction: Limit lifetime as a fraction of its configured maximum.
        age_fraction: Candidate age as a fraction of its configured maximum.
        session_fraction: Time until session close as a fraction of session length.
        source_zone_width_atr: Source-zone width divided by ATR.

    Returns:
        Float32 candidate feature vector in schema order.
    """
    values = np.zeros(len(CANDIDATE_GEOMETRY_FEATURE_NAMES), dtype=np.float32)
    low, high = zone
    values[_FEATURE_INDEX["direction"]] = float(candidate.direction)
    values[_FEATURE_INDEX["entry_type_limit"]] = 1.0 if entry_type == "limit" else 0.0
    values[_FEATURE_INDEX["entry_price_offset_atr"]] = float((entry_price - reference_price) / atr)
    values[_FEATURE_INDEX["source_zone_low_offset_atr"]] = float((low - reference_price) / atr)
    values[_FEATURE_INDEX["source_zone_high_offset_atr"]] = float((high - reference_price) / atr)
    values[_FEATURE_INDEX["atr_over_reference_price"]] = float(atr / reference_price)
    values[_FEATURE_INDEX["spread_atr"]] = float(spread / atr)
    values[_FEATURE_INDEX["round_trip_cost_atr"]] = float(round_trip_cost / atr)
    values[_FEATURE_INDEX["minimum_stop_distance_atr"]] = float(distances[0])
    values[_FEATURE_INDEX["maximum_stop_distance_atr"]] = float(distances[1])
    values[_FEATURE_INDEX["minimum_target_distance_atr"]] = float(distances[2])
    values[_FEATURE_INDEX["maximum_target_distance_atr"]] = float(distances[3])
    values[_FEATURE_INDEX["limit_ttl_fraction"]] = float(ttl_fraction)
    values[_FEATURE_INDEX["candidate_age_fraction"]] = float(age_fraction)
    values[_FEATURE_INDEX["session_close_time_fraction"]] = float(session_fraction)
    values[_FEATURE_INDEX["source_zone_width_atr"]] = float(source_zone_width_atr)
    return values


def build_candidate_geometry_observation(
    env: Any, step_idx: int | None = None
) -> dict[str, np.ndarray[Any, Any]]:
    """Build the causal candidate-geometry observation for policy selection.

    Only information available by the decision boundary is used. Candidate
    outcome replay, future fills, future protective triggers, and realized
    returns are intentionally absent.

    Args:
        env: Trading environment supplying causal market and execution state.
        step_idx: Optional completed bar index; defaults to the current index.

    Returns:
        Fixed-width candidate IDs, geometry features, and boolean eligibility mask.
    """
    index = int(env.step_idx if step_idx is None else step_idx)
    count = candidate_geometry_slot_count()
    candidate_ids = np.asarray(
        [candidate_geometry_slot_semantics(slot)[0] for slot in range(count)],
        dtype=np.int64,
    )
    setup_ids = getattr(env, "_trade_setup_candidate_ids", None)
    if setup_ids is not None:
        candidate_ids[~np.isin(candidate_ids, [NO_TRADE_ID, *setup_ids])] = NO_TRADE_ID
    features = np.zeros((count, len(CANDIDATE_GEOMETRY_FEATURE_NAMES)), dtype=np.float32)
    mask = np.zeros(count, dtype=np.bool_)
    mask[NO_TRADE_ID] = True
    if not bool(getattr(env, "candidate_geometry_actions", False)):
        return {
            "candidate_ids": candidate_ids,
            "candidate_features": features,
            "candidate_mask": mask,
        }
    if not 0 <= index < int(env._n_bars):
        return {
            "candidate_ids": candidate_ids,
            "candidate_features": features,
            "candidate_mask": mask,
        }

    setup_mask = env._trade_setup_mask_for_step(index)
    row = env._feature_row_at(index)
    quote = _reference_quote(env, index)
    if quote is None:
        return {
            "candidate_ids": candidate_ids,
            "candidate_features": features,
            "candidate_mask": mask,
        }
    bid, ask = quote
    reference_price = float(env._bar_at(index).close)
    atr = _finite(row.get("atr_5", row.get("atr", np.nan)))
    if atr is None or atr <= 0.0 or reference_price <= 0.0:
        return {
            "candidate_ids": candidate_ids,
            "candidate_features": features,
            "candidate_mask": mask,
        }

    spread = ask - bid
    slippage = _finite(getattr(env, "tick_fill_slippage_points", 0.0))
    commission = _finite(getattr(env.cost_model, "commission_per_lot", 0.0))
    contract_size = _finite(getattr(env, "contract_size", None))
    point_value = _finite(getattr(env.cost_model, "point_value", 1.0))
    if (
        spread < 0.0
        or slippage is None
        or slippage < 0.0
        or commission is None
        or commission < 0.0
        or contract_size is None
        or contract_size <= 0.0
        or point_value is None
        or point_value <= 0.0
    ):
        return {
            "candidate_ids": candidate_ids,
            "candidate_features": features,
            "candidate_mask": mask,
        }
    round_trip_cost = spread + 2.0 * slippage + 2.0 * commission / (contract_size * point_value)
    session_clock = _session_remaining(env, index)
    if session_clock is None:
        return {
            "candidate_ids": candidate_ids,
            "candidate_features": features,
            "candidate_mask": mask,
        }
    remaining_bars, session_fraction = session_clock
    max_ttl = max(1, int(env.limit_order_max_ttl_bars))
    ttl_bars = max(1, min(max_ttl, remaining_bars if remaining_bars > 0 else 1))
    ttl_fraction = float(ttl_bars / max_ttl)
    active_candidate_ids = np.flatnonzero(setup_mask[1:] > 0.0) + 1
    active_directions = {
        int(TRADE_SETUP_CANDIDATES[int(candidate_id)].direction)
        for candidate_id in active_candidate_ids
    }
    contexts = {
        direction: entry_idea_context(row, direction, include_zones=True)
        for direction in active_directions
    }

    for candidate_id in active_candidate_ids:
        candidate = TRADE_SETUP_CANDIDATES[int(candidate_id)]
        zone = _source_zone(row, candidate, contexts.get(int(candidate.direction)))
        age_fraction = _candidate_age_fraction(env, row, int(candidate_id), index)
        if zone is None or age_fraction is None:
            continue
        side = "long" if int(candidate.direction) == 1 else "short"
        signal_name = f"entry_idea_{candidate.idea}_{candidate.setup_timeframe}_{side}"
        raw_quality = _finite(row.get(signal_name, np.nan))
        if raw_quality is None or raw_quality <= 0.0:
            continue
        # Candidate eligibility is binary; it is not a signal-quality score.
        # Geometry v2 uses the measured source-zone width instead.

        market_entry = ask if int(candidate.direction) == 1 else bid
        market_distances = _geometry_distances(
            env, row, candidate, market_entry, atr, _max_tp_at(env, index)
        )
        if market_distances is not None:
            slot = candidate_geometry_slot(int(candidate_id), "market")
            values = _feature_vector(
                candidate=candidate,
                entry_type="market",
                entry_price=market_entry,
                reference_price=reference_price,
                zone=zone,
                atr=atr,
                spread=spread,
                round_trip_cost=round_trip_cost,
                distances=market_distances,
                ttl_fraction=0.0,
                age_fraction=age_fraction,
                session_fraction=session_fraction,
                source_zone_width_atr=(zone[1] - zone[0]) / atr,
            )
            if np.isfinite(values).all():
                features[slot] = values
                mask[slot] = True

        midpoint = 0.5 * (float(zone[0]) + float(zone[1]))
        passive_offset = int(candidate.direction) * (reference_price - midpoint) / atr
        if not (
            np.isfinite(passive_offset) and 0.0 < passive_offset <= env.limit_order_max_offset_atr
        ):
            continue
        try:
            limit_entry = limit_price_from_atr_offset(
                direction=int(candidate.direction),
                reference_price=reference_price,
                atr=atr,
                offset_atr=float(passive_offset),
                point_size=_price_increment_for(env),
            )
        except ValueError:
            continue
        if int(candidate.direction) == 1 and not limit_entry < ask:
            continue
        if int(candidate.direction) == -1 and not limit_entry > bid:
            continue
        if not float(zone[0]) <= limit_entry <= float(zone[1]):
            continue
        limit_distances = _geometry_distances(
            env, row, candidate, limit_entry, atr, _max_tp_at(env, index)
        )
        if limit_distances is None:
            continue
        slot = candidate_geometry_slot(int(candidate_id), "limit")
        values = _feature_vector(
            candidate=candidate,
            entry_type="limit",
            entry_price=limit_entry,
            reference_price=reference_price,
            zone=zone,
            atr=atr,
            spread=spread,
            round_trip_cost=round_trip_cost,
            distances=limit_distances,
            ttl_fraction=ttl_fraction,
            age_fraction=age_fraction,
            session_fraction=session_fraction,
            source_zone_width_atr=(zone[1] - zone[0]) / atr,
        )
        if np.isfinite(values).all():
            features[slot] = values
            mask[slot] = True

    return {
        "candidate_ids": candidate_ids,
        "candidate_features": features,
        "candidate_mask": mask,
    }


__all__ = ["build_candidate_geometry_observation"]


def _standard_deviation_zone(low_value: Any, high_value: Any) -> tuple[float, float] | None:
    """Accept a standard-deviation band only when both edges are finite and ordered.

    Args:
        low_value: Raw lower band edge from the causal feature row.
        high_value: Raw upper band edge from the causal feature row.

    Returns:
        Low and high bounds, or ``None`` when either edge is invalid or inverted.
    """
    low = _finite(low_value)
    high = _finite(high_value)
    if low is not None and high is not None and low <= high:
        return low, high
    return None


def _select_zone(
    zones: Sequence[Mapping[str, Any]], idea: str, timeframe: str
) -> tuple[float, float] | None:
    """Pick the latest zone of one idea and timeframe, preferring IFVG for PO3.

    Args:
        zones: Entry-idea zones of the decision row, each with idea, timeframe and bounds.
        idea: Setup idea whose zone is required.
        timeframe: Setup timeframe of the zone.

    Returns:
        Low and high bounds of the selected zone, or ``None`` when none is valid.
    """
    matching = [
        zone
        for zone in zones
        if str(zone.get("idea", "")) == idea
        and str(zone.get("timeframe", "")).upper() == timeframe.upper()
    ]
    if idea == "po3":
        ifvg = [zone for zone in matching if str(zone.get("family", "")).lower() == "ifvg"]
        if ifvg:
            matching = ifvg
    if not matching:
        return None
    matching.sort(
        key=lambda zone: (
            int(zone.get("start_time_ns") or 0),
            float(zone.get("low", np.inf)),
            float(zone.get("high", np.inf)),
        ),
        reverse=True,
    )
    low = _finite(matching[0].get("low"))
    high = _finite(matching[0].get("high"))
    if low is None or high is None or low > high:
        return None
    return low, high


def _select_reference_quote(
    *,
    tickbook_present: bool,
    last_quote: tuple[float, float] | None,
    tick_execution_required: bool,
    bar_quote: Callable[[], tuple[float, float]],
) -> tuple[float, float] | None:
    """Choose the decision quote: last causal tick, else the bar quote when ticks are optional.

    Args:
        tickbook_present: Whether the environment has a tick book.
        last_quote: Bid and ask of the last tick in the decision bar, when one exists.
        tick_execution_required: Whether a tick quote is mandatory for the decision.
        bar_quote: Lazily reads the bar-price bid and ask fallback.

    Returns:
        Valid bid and ask values, or ``None`` when a required quote is absent or invalid.
    """
    if tickbook_present:
        if last_quote is not None:
            return last_quote
        if tick_execution_required:
            return None
    bid, ask = bar_quote()
    if not (np.isfinite(bid) and np.isfinite(ask) and 0.0 < bid <= ask):
        return None
    return float(bid), float(ask)


def _age_fraction_from_sources(
    source_times_ns: Sequence[int],
    decision_ns: int,
    minutes_per_step: float,
    max_age_bars: int,
) -> float | None:
    """Measure age from the latest source event against the decision time.

    Args:
        source_times_ns: UTC nanosecond times of the candidate's source events.
        decision_ns: UTC nanosecond decision time, one bar after the completed bar.
        minutes_per_step: Bar length in minutes.
        max_age_bars: Configured candidate lifetime in bars, floored at one.

    Returns:
        Age as a fraction of the lifetime, or ``None`` without sources or outside the lifetime.
    """
    if not source_times_ns:
        return None
    age_bars = (decision_ns - max(source_times_ns)) / max(
        float(minutes_per_step) * 60.0 * 1_000_000_000, 1.0
    )
    max_age = max(1, int(max_age_bars))
    if age_bars < 0.0 or age_bars > max_age:
        return None
    return float(np.clip(age_bars / max_age, 0.0, 1.0))


def _distance_bounds(
    entry_price: float,
    atr: float,
    stop_prices: Sequence[float],
    target_prices: Sequence[float],
) -> tuple[float, float, float, float] | None:
    """Reduce protective menus to stop and target distance bounds in ATR units.

    Args:
        entry_price: Proposed executable entry price.
        atr: Positive average true range used for normalization.
        stop_prices: Stop prices of the protective menu.
        target_prices: Target prices of the protective menu.

    Returns:
        Minimum and maximum stop and target distances, or ``None`` when a menu is empty or a
        bound is not finite and positive.
    """
    stop_distances = [abs(float(entry_price) - float(price)) / atr for price in stop_prices]
    target_distances = [abs(float(price) - float(entry_price)) / atr for price in target_prices]
    if not stop_distances or not target_distances:
        return None
    values = (
        min(stop_distances),
        max(stop_distances),
        min(target_distances),
        max(target_distances),
    )
    return values if all(np.isfinite(value) and value > 0.0 for value in values) else None
