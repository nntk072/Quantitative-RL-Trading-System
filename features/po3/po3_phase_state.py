"""PO3 manipulation/distribution state machine and IFVG active zones.

All outputs are causal: they are computed from the current and earlier bars
only, so adding future bars never changes historical values.

Long-side manipulation and distribution sequence:

1. Asian accumulation context is available (``asian_high``/``asian_low``).
2. A sell-side liquidity sweep fires (``sweep_low`` event).
3. The manipulation leg starts: ``po3_manipulation_low/high`` track the
   running extremes from the sweep bar onward.
4. The first bar whose close exceeds the manipulation-leg high as of the
   previous bar confirms the post-manipulation direction — that bar marks
   ``po3_manipulation_end = 1`` and starts the distribution phase
   (``po3_distribution = 1``, ``po3_distribution_direction = +1``).
5. The manipulation extremes freeze at the end bar and persist while the
   distribution phase is active (the environment needs the raw price for
   structural SL placement). A fresh same-side sweep re-arms the setup with
   new extremes; an opposite-side sweep flips the setup to the mirror side.

The short side mirrors all of the above.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from features.po3.fvg_detection import FVGConfig, detect_fvg
from features.po3.ifvg_detection import IFVGConfig, detect_ifvg_confirmation
from features.technical.indicators import atr

_IDLE, _MANIP_LONG, _MANIP_SHORT, _DIST_LONG, _DIST_SHORT = 0, 1, 2, 3, 4


def _asian_context(asian_levels: pd.DataFrame | None, n: int) -> npt.NDArray[np.bool_]:
    """Return a per-bar mask of where Asian accumulation levels are available.

    Args:
        asian_levels: Frame with ``asian_high`` and ``asian_low``, or ``None``.
        n: Number of bars, used when no Asian levels are supplied.

    Returns:
        Boolean array of length ``n``. All ``True`` when ``asian_levels`` is ``None`` or has no
        ``asian_high`` column; otherwise ``True`` where both levels are present.
    """
    if asian_levels is None or "asian_high" not in asian_levels.columns:
        return np.ones(n, dtype=bool)
    ah = asian_levels["asian_high"].to_numpy(dtype=float)
    al = asian_levels["asian_low"].to_numpy(dtype=float)
    out: npt.NDArray[np.bool_] = ~(np.isnan(ah) | np.isnan(al))
    return out


def build_po3_state(
    bars: pd.DataFrame,
    sweeps: pd.DataFrame,
    asian_levels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build causal PO3 manipulation/distribution state columns.

    Args:
        bars: OHLC DataFrame with 'high', 'low', 'close' columns.
        sweeps: Output of :func:`features.context.liquidity.detect_liquidity_sweeps`.
        asian_levels: DataFrame with ``asian_high``/``asian_low`` columns (e.g. the output
            of ``detect_session_levels``). Rows with NaN levels carry no context.

    Returns:
        pd.DataFrame: Columns ``po3_manipulation_active``, ``po3_manipulation_high``,
            ``po3_manipulation_low``, ``po3_manipulation_end``,
            ``po3_distribution``, ``po3_distribution_direction``.
    """
    n = len(bars)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    sw_high = sweeps["sweep_high"].to_numpy(dtype=float)
    sw_low = sweeps["sweep_low"].to_numpy(dtype=float)
    ctx = _asian_context(asian_levels, n)

    manip_active = np.zeros(n)
    manip_h = np.full(n, np.nan)
    manip_l = np.full(n, np.nan)
    end = np.zeros(n)
    dist = np.zeros(n)
    direction = np.zeros(n)
    manip_direction = np.zeros(n)
    sweep_time_ns = np.full(n, np.nan)
    reclaim_time_ns = np.full(n, np.nan)
    current_sweep_time_ns = np.nan
    current_reclaim_time_ns = np.nan

    state = _IDLE
    run_h = np.nan
    run_l = np.nan

    for t in range(n):
        new_low = sw_low[t] == 1 and ctx[t]
        new_high = sw_high[t] == 1 and ctx[t]

        if state in (_IDLE, _DIST_LONG, _DIST_SHORT):
            if new_low:
                state, run_h, run_l = _MANIP_LONG, high[t], low[t]
                current_sweep_time_ns = pd.Timestamp(bars.index[t]).value
                current_reclaim_time_ns = np.nan
            elif new_high:
                state, run_h, run_l = _MANIP_SHORT, high[t], low[t]
                current_sweep_time_ns = pd.Timestamp(bars.index[t]).value
                current_reclaim_time_ns = np.nan
        elif state == _MANIP_LONG:
            if new_high:  # opposite sweep re-arms the mirror setup
                state, run_h, run_l = _MANIP_SHORT, high[t], low[t]
                current_sweep_time_ns = pd.Timestamp(bars.index[t]).value
                current_reclaim_time_ns = np.nan
            elif new_low:  # fresh sell-side sweep re-arms with new extremes
                run_h, run_l = high[t], low[t]
                current_sweep_time_ns = pd.Timestamp(bars.index[t]).value
                current_reclaim_time_ns = np.nan
            elif close[t] > run_h:  # reclaim of the manipulation-leg high
                end[t] = 1.0
                state = _DIST_LONG
                current_reclaim_time_ns = pd.Timestamp(bars.index[t]).value
            else:
                run_h = max(run_h, high[t])
                run_l = min(run_l, low[t])
        elif state == _MANIP_SHORT:
            if new_low:
                state, run_h, run_l = _MANIP_LONG, high[t], low[t]
                current_sweep_time_ns = pd.Timestamp(bars.index[t]).value
                current_reclaim_time_ns = np.nan
            elif new_high:
                run_h, run_l = high[t], low[t]
                current_sweep_time_ns = pd.Timestamp(bars.index[t]).value
                current_reclaim_time_ns = np.nan
            elif close[t] < run_l:  # reclaim of the manipulation-leg low
                end[t] = 1.0
                state = _DIST_SHORT
                current_reclaim_time_ns = pd.Timestamp(bars.index[t]).value
            else:
                run_h = max(run_h, high[t])
                run_l = min(run_l, low[t])

        if state in (_MANIP_LONG, _MANIP_SHORT):
            manip_active[t] = 1.0
            manip_h[t] = run_h
            manip_l[t] = run_l
            # Impulse sign: sell-side manip = down (-1), buy-side = up (+1).
            manip_direction[t] = -1.0 if state == _MANIP_LONG else 1.0
        elif state == _DIST_LONG:
            manip_h[t] = run_h
            manip_l[t] = run_l
            dist[t] = 1.0
            direction[t] = 1.0
            manip_direction[t] = -1.0
        elif state == _DIST_SHORT:
            manip_h[t] = run_h
            manip_l[t] = run_l
            dist[t] = 1.0
            direction[t] = -1.0
            manip_direction[t] = 1.0

        if state != _IDLE:
            sweep_time_ns[t] = current_sweep_time_ns
            reclaim_time_ns[t] = current_reclaim_time_ns

    return pd.DataFrame(
        {
            "po3_manipulation_active": manip_active,
            "po3_manipulation_high": manip_h,
            "po3_manipulation_low": manip_l,
            "po3_manipulation_end": end,
            "po3_manipulation_direction": manip_direction,
            "po3_distribution": dist,
            "po3_distribution_direction": direction,
            "po3_sweep_time_ns": sweep_time_ns,
            "po3_reclaim_time_ns": reclaim_time_ns,
        },
        index=bars.index,
    )


def build_distribution_after_ifvg(
    distribution_direction: npt.NDArray[np.float64],
    manipulation_active: npt.NDArray[np.float64],
    manipulation_direction: npt.NDArray[np.float64],
    bull_confirmed: npt.NDArray[np.float64],
    bear_confirmed: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return 1 on distribution bars after the opposing gap fails in this leg.

    A sell-side manipulation is the long setup, and a buy-side manipulation
    is the short setup. The leg starts disarmed. A bullish inverse-gap
    confirmation arms the following bars of a long leg; a bearish confirmation
    arms a short leg. The confirmation bar itself stays off. A new leg, or a
    return to idle, clears the arm. A confirmation from an earlier leg does
    not carry over.

    Args:
        distribution_direction: Per-bar distribution direction; positive is long, negative short,
            zero none.
        manipulation_active: Per-bar flag that a manipulation leg is active.
        manipulation_direction: Per-bar manipulation direction; positive is buy-side.
        bull_confirmed: Per-bar bullish inverse-gap confirmation flag.
        bear_confirmed: Per-bar bearish inverse-gap confirmation flag.

    Returns:
        Float array of 0.0 and 1.0, aligned with the inputs.
    """
    n = int(distribution_direction.shape[0])
    out = np.zeros(n, dtype=float)
    setup = 0
    pending = False
    armed = False
    for t in range(n):
        dist = float(distribution_direction[t])
        if dist != 0.0:
            new_setup = 1 if dist > 0.0 else -1
        elif float(manipulation_active[t]) > 0.0:
            manip = float(manipulation_direction[t])
            new_setup = -1 if manip > 0.0 else 1
        else:
            new_setup = 0
        if new_setup != setup:
            setup = new_setup
            pending = False
            armed = False
        if setup == 0:
            continue
        matched = (setup > 0 and float(bull_confirmed[t]) > 0.0) or (
            setup < 0 and float(bear_confirmed[t]) > 0.0
        )
        if dist != 0.0 and armed:
            out[t] = 1.0
        if matched:
            pending = True
        elif pending:
            armed = True
            if dist != 0.0:
                out[t] = 1.0
    return out


def build_ifvg_zone_features(
    bars: pd.DataFrame,
    *,
    max_age_bars: int = 50,
    fvg_config: FVGConfig | None = None,
    ifvg_config: IFVGConfig | None = None,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Model/environment-facing IFVG active-zone features.

    Reuses :func:`features.po3.fvg_detection.detect_fvg` +
    :func:`features.po3.ifvg_detection.detect_ifvg_confirmation` (no second
    IFVG implementation). A confirmed zone stays live until a candle body
    closes through its far boundary or it reaches ``max_age_bars``. A bull
    zone invalidates on a close below its low; a bear zone on a close above
    its high. ``ifvg_retest_*`` confirms only after a later candle closes
    beyond the high (bullish) or low (bearish) of a candle that retested it.

    Args:
        bars: OHLC DataFrame with 'high', 'low', 'close' columns.
        max_age_bars: Zone lifetime in bars after confirmation.
        fvg_config: Optional configuration for fair-value-gap detection.
        ifvg_config: Optional configuration for inverse-gap confirmation.
        atr_period: ATR period used to normalise the price-to-zone distance.

    Returns:
        Columns ``ifvg_bull_active``, ``ifvg_bull_low``, ``ifvg_bull_high``,
        ``price_in_ifvg_bull``, ``ifvg_bull_distance_atr``, ``ifvg_retest_bull``,
        ``ifvg_bull_origin`` and the bearish mirrors, plus age, origin, and confirmation-time
        columns. ``ifvg_*_origin`` is the low (bull) or high (bear) of candle 1 in the 1-2-3 that
        left the gap. Distance is 5 when no zone is live or ATR is unavailable.
    """
    n = len(bars)
    idx = bars.index
    out = pd.DataFrame(
        0.0,
        index=idx,
        columns=[
            "ifvg_bull_active",
            "ifvg_bull_low",
            "ifvg_bull_high",
            "price_in_ifvg_bull",
            "ifvg_bull_distance_atr",
            "ifvg_retest_bull",
            "ifvg_bear_active",
            "ifvg_bear_low",
            "ifvg_bear_high",
            "price_in_ifvg_bear",
            "ifvg_bear_distance_atr",
            "ifvg_retest_bear",
            "ifvg_bull_origin",
            "ifvg_bear_origin",
            "ifvg_bull_age",
            "ifvg_bear_age",
            "ifvg_bull_fvg_origin_bar",
            "ifvg_bear_fvg_origin_bar",
            "ifvg_bull_confirmed",
            "ifvg_bear_confirmed",
            "ifvg_bull_confirmed_at_time_ns",
            "ifvg_bear_confirmed_at_time_ns",
            "ifvg_bull_retest_confirmed_at_time_ns",
            "ifvg_bear_retest_confirmed_at_time_ns",
            "ifvg_bull_fvg_origin_time_ns",
            "ifvg_bear_fvg_origin_time_ns",
        ],
    )
    out["ifvg_bull_distance_atr"] = 5.0
    out["ifvg_bear_distance_atr"] = 5.0
    out["ifvg_bull_origin"] = np.nan
    out["ifvg_bear_origin"] = np.nan
    out["ifvg_bull_age"] = -1.0
    out["ifvg_bear_age"] = -1.0
    out["ifvg_bull_fvg_origin_bar"] = np.nan
    out["ifvg_bear_fvg_origin_bar"] = np.nan
    out["ifvg_bull_confirmed_at_time_ns"] = np.nan
    out["ifvg_bear_confirmed_at_time_ns"] = np.nan
    out["ifvg_bull_retest_confirmed_at_time_ns"] = np.nan
    out["ifvg_bear_retest_confirmed_at_time_ns"] = np.nan
    out["ifvg_bull_fvg_origin_time_ns"] = np.nan
    out["ifvg_bear_fvg_origin_time_ns"] = np.nan
    if n == 0:
        return out

        # Keep the per-bar state machine in NumPy storage. Scalar .at/.iat writes
        # repeatedly resolve timestamp labels and DataFrame blocks on long M1
        # histories, although this algorithm is already expressed by row offsets.
    values = out.to_numpy(copy=True)

    fvg = detect_fvg(bars, fvg_config)
    conf = detect_ifvg_confirmation(bars, fvg, ifvg_config)
    inverse_opposing = bool(ifvg_config and ifvg_config.inverse_opposing_fvg)
    reaction_buffer_fraction = (
        ifvg_config.close_through_threshold
        if ifvg_config is not None and ifvg_config.close_through_buffer_enabled
        else 0.1
        if ifvg_config is None
        else 0.0
    )
    atr_arr = atr(bars, atr_period).to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    fvg_bull_flag = fvg["fvg_bullish"].to_numpy(dtype=int)
    fvg_bear_flag = fvg["fvg_bearish"].to_numpy(dtype=int)
    fvg_bull_lo = fvg["fvg_bullish_low"].to_numpy(dtype=float)
    fvg_bull_hi = fvg["fvg_bullish_high"].to_numpy(dtype=float)
    fvg_bear_lo = fvg["fvg_bearish_low"].to_numpy(dtype=float)
    fvg_bear_hi = fvg["fvg_bearish_high"].to_numpy(dtype=float)

    def _candle1(confirm_i: int, zlo: float, zhi: float, *, bull: bool) -> float:
        """Return the low of candle 1 for a bull gap, or the high of candle 1 for a bear gap.

        Walks back from ``confirm_i`` to the gap whose bounds match ``zlo`` and ``zhi`` and takes
        the
        candle two bars before it.

        Args:
            confirm_i: Bar index of the confirmation.
            zlo: Lower bound of the zone.
            zhi: Upper bound of the zone.
            bull: Whether the gap is bullish.

        Returns:
            The price, or NaN when no matching gap exists or it has no candle 1.
        """
        flag = fvg_bull_flag if bull else fvg_bear_flag
        lo = fvg_bull_lo if bull else fvg_bear_lo
        hi = fvg_bull_hi if bull else fvg_bear_hi
        for j in range(confirm_i, -1, -1):
            if flag[j] != 1 or not np.isfinite(lo[j]) or not np.isfinite(hi[j]):
                continue
            if abs(lo[j] - zlo) > 1e-6 or abs(hi[j] - zhi) > 1e-6:
                continue
            c1 = j - 2
            if c1 < 0:
                return float("nan")
            return float(low[c1] if bull else high[c1])
        return float("nan")

    conf_bull = conf["ifvg_bullish_confirmed"].to_numpy(dtype=int)
    conf_bear = conf["ifvg_bearish_confirmed"].to_numpy(dtype=int)
    bull_low = conf["ifvg_bullish_low"].to_numpy(dtype=float)
    bull_high = conf["ifvg_bullish_high"].to_numpy(dtype=float)
    bear_low = conf["ifvg_bearish_low"].to_numpy(dtype=float)
    bear_high = conf["ifvg_bearish_high"].to_numpy(dtype=float)
    bull_fvg_origin = conf["ifvg_bullish_origin_bar"].to_numpy(dtype=float)
    bear_fvg_origin = conf["ifvg_bearish_origin_bar"].to_numpy(dtype=float)

    # Latest confirmed zone per side. Ends on a fill or at max_age_bars.
    bull_start, bull_zl, bull_zh = -1, np.nan, np.nan
    bear_start, bear_zl, bear_zh = -1, np.nan, np.nan
    bull_dead = bear_dead = False
    bull_left = bear_left = False
    bull_pending_retest: tuple[int, float] | None = None
    bear_pending_retest: tuple[int, float] | None = None
    bull_origin = bear_origin = float("nan")
    bull_origin_bar = bear_origin_bar = float("nan")
    bull_origin_time_ns = bear_origin_time_ns = np.nan
    bull_confirmed_at = bear_confirmed_at = np.nan
    bull_confirmation_time_col = cast(int, out.columns.get_loc("ifvg_bull_confirmed_at_time_ns"))
    bear_confirmation_time_col = cast(int, out.columns.get_loc("ifvg_bear_confirmed_at_time_ns"))
    bull_retest_time_col = cast(int, out.columns.get_loc("ifvg_bull_retest_confirmed_at_time_ns"))
    bear_retest_time_col = cast(int, out.columns.get_loc("ifvg_bear_retest_confirmed_at_time_ns"))
    bull_origin_time_col = cast(int, out.columns.get_loc("ifvg_bull_fvg_origin_time_ns"))
    bear_origin_time_col = cast(int, out.columns.get_loc("ifvg_bear_fvg_origin_time_ns"))
    for i in range(n):
        if conf_bull[i] == 1:
            bull_start, bull_zl, bull_zh = i, bull_low[i], bull_high[i]
            bull_dead = bull_left = False
            bull_pending_retest = None
            bull_origin = _candle1(i, bull_zl, bull_zh, bull=not inverse_opposing)
            bull_origin_bar = bull_fvg_origin[i]
            bull_origin_time_ns = (
                pd.Timestamp(idx[int(bull_origin_bar)]).value
                if np.isfinite(bull_origin_bar) and 0 <= int(bull_origin_bar) < n
                else np.nan
            )
            bull_confirmed_at = pd.Timestamp(idx[i]).value
            values[i, 18] = 1.0
        if conf_bear[i] == 1:
            bear_start, bear_zl, bear_zh = i, bear_low[i], bear_high[i]
            bear_dead = bear_left = False
            bear_pending_retest = None
            bear_origin = _candle1(i, bear_zl, bear_zh, bull=inverse_opposing)
            bear_origin_bar = bear_fvg_origin[i]
            bear_origin_time_ns = (
                pd.Timestamp(idx[int(bear_origin_bar)]).value
                if np.isfinite(bear_origin_bar) and 0 <= int(bear_origin_bar) < n
                else np.nan
            )
            bear_confirmed_at = pd.Timestamp(idx[i]).value
            values[i, 19] = 1.0

        # Preserve the 5.0 missing-distance sentinel when ATR cannot normalize
        # a live zone; a unit-price fallback would invent scale-dependent data.
        atr_available = np.isfinite(atr_arr[i]) and atr_arr[i] > 0
        if bull_start >= 0 and not bull_dead and close[i] < bull_zl:
            bull_dead = True
            bull_pending_retest = None
        if bull_start >= 0 and not bull_dead and i - bull_start < max_age_bars:
            values[i, 0] = 1.0
            values[i, 14] = float(i - bull_start)
            values[i, 16] = bull_origin_bar
            values[i, bull_confirmation_time_col] = bull_confirmed_at
            values[i, bull_origin_time_col] = bull_origin_time_ns
            values[i, 1] = bull_zl
            values[i, 2] = bull_zh
            if bull_zl <= close[i] <= bull_zh:
                values[i, 3] = 1.0
            if atr_available:
                values[i, 4] = min(abs(close[i] - bull_zl), abs(close[i] - bull_zh)) / atr_arr[i]
            if (
                bull_pending_retest is not None
                and i > bull_pending_retest[0]
                and close[i]
                > max(
                    bull_pending_retest[1],
                    bull_zh + (bull_zh - bull_zl) * reaction_buffer_fraction,
                )
            ):
                values[i, 5] = 1.0
                values[i, bull_retest_time_col] = pd.Timestamp(idx[i]).value
                bull_pending_retest = None
            if bull_left and low[i] <= bull_zh and high[i] >= bull_zl:
                bull_pending_retest = (
                    i if bull_pending_retest is None else bull_pending_retest[0],
                    high[i]
                    if bull_pending_retest is None
                    else max(bull_pending_retest[1], high[i]),
                )
            values[i, 12] = bull_origin
            if low[i] > bull_zh:
                bull_left = True
        if bear_start >= 0 and not bear_dead and close[i] > bear_zh:
            bear_dead = True
            bear_pending_retest = None
        if bear_start >= 0 and not bear_dead and i - bear_start < max_age_bars:
            values[i, 6] = 1.0
            values[i, 15] = float(i - bear_start)
            values[i, 17] = bear_origin_bar
            values[i, bear_confirmation_time_col] = bear_confirmed_at
            values[i, bear_origin_time_col] = bear_origin_time_ns
            values[i, 7] = bear_zl
            values[i, 8] = bear_zh
            if bear_zl <= close[i] <= bear_zh:
                values[i, 9] = 1.0
            if atr_available:
                values[i, 10] = min(abs(close[i] - bear_zl), abs(close[i] - bear_zh)) / atr_arr[i]
            if (
                bear_pending_retest is not None
                and i > bear_pending_retest[0]
                and close[i]
                < min(
                    bear_pending_retest[1],
                    bear_zl - (bear_zh - bear_zl) * reaction_buffer_fraction,
                )
            ):
                values[i, 11] = 1.0
                values[i, bear_retest_time_col] = pd.Timestamp(idx[i]).value
                bear_pending_retest = None
            if bear_left and low[i] <= bear_zh and high[i] >= bear_zl:
                bear_pending_retest = (
                    i if bear_pending_retest is None else bear_pending_retest[0],
                    low[i] if bear_pending_retest is None else min(bear_pending_retest[1], low[i]),
                )
            values[i, 13] = bear_origin
            if high[i] < bear_zl:
                bear_left = True

    return pd.DataFrame(values, index=idx, columns=out.columns)


def align_ifvg_zone_timeframes(
    primary_bars: pd.DataFrame,
    primary_zones: pd.DataFrame,
    higher: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    availability_times: dict[str, pd.Series] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causally align HTF IFVG zones and merge their confirmation pulses.

    ``higher`` maps timeframe names to (resampled bars, native zone features).
    A confirmation from a higher timeframe is visible on the M1 row at the
    next HTF boundary, after the confirming candle has closed. M1 wins when
    confirmations of the same side coincide; otherwise the first timeframe
    in mapping order wins. Origin bars are translated to M1 bar indexes before
    passing the merged events to the M1 PO3 state machine. Values are forward
    aligned from the bar close; nothing is backward filled.

    Args:
        primary_bars: M1 bars that define the output index.
        primary_zones: IFVG zone features of the M1 bars.
        higher: Mapping of timeframe label to ``(resampled bars, native zone features)``.
        availability_times: Optional per-timeframe bar close timestamps; when given they define when
            each
            higher-timeframe value becomes visible.

    Returns:
        ``(primary zones merged with higher-timeframe confirmations, per-timeframe aligned zone
        blocks)``. The second frame is empty when ``higher`` is empty.

    Raises:
        ValueError: If the primary bars and zones, or a higher-timeframe's bars and zones, do not
            share
            an index, or a timeframe label is unsupported.
    """
    from market_data.transforms.align import align_timeframes

    if not primary_bars.index.equals(primary_zones.index):
        raise ValueError("primary bars and IFVG zones must share an index")
    merged = primary_zones.copy()
    visible_blocks: dict[str, pd.DataFrame] = {}
    # Native M1 confirmations and zone metadata have first priority.
    for side in ("bull", "bear"):
        merged[f"_ifvg_{side}_confirmation_tf_code"] = np.where(
            merged[f"ifvg_{side}_confirmed"] > 0, 1.0, 0.0
        )
    tf_codes = {
        "M1": 1.0,
        "M3": 3.0,
        "M5": 5.0,
        "M10": 10.0,
        "M15": 15.0,
        "M30": 30.0,
        "H1": 60.0,
        "H4": 240.0,
        "D1": 1440.0,
    }

    def event_pulse(values: pd.Series, closes: pd.Series | None) -> npt.NDArray[np.float64]:
        """Place confirmed higher-timeframe events on their eligible primary bars.

        Args:
            values: Per-source-bar event strengths.
            closes: Event availability timestamps, or ``None`` for shifted bars.

        Returns:
            Primary-indexed event pulse values with no pre-close visibility.
        """
        result = np.zeros(len(primary_bars), dtype=float)
        if closes is None:
            return values.shift(1).reindex(primary_bars.index).fillna(0.0).to_numpy(dtype=float)
        for close, value in zip(closes, values.to_numpy(dtype=float), strict=True):
            if pd.isna(close) or value <= 0.0:
                continue
            position = primary_bars.index.searchsorted(close, side="left")
            if position < len(result):
                result[position] = max(result[position], value)
        return result

    for tf, (tf_bars, tf_zones) in higher.items():
        tf = tf.upper()
        if tf not in tf_codes:
            raise ValueError(f"unsupported IFVG timeframe code: {tf!r}")
        if not tf_bars.index.equals(tf_zones.index):
            raise ValueError(f"{tf} bars and IFVG zones must share an index")
        zone_cols = tf_zones.drop(
            columns=["ifvg_bull_confirmed", "ifvg_bear_confirmed"], errors="ignore"
        )
        close_times = (availability_times or {}).get(tf)
        aligned = align_timeframes(
            primary_bars.iloc[:, 0:0],
            {tf: zone_cols},
            availability_times={tf: close_times} if close_times is not None else None,
        )
        for side in ("bull", "bear"):
            # Retest is an event pulse, not a state value: expose it once at
            # source-bar completion instead of forward-filling it all period.
            aligned[f"{tf}_ifvg_retest_{side}"] = event_pulse(
                tf_zones[f"ifvg_retest_{side}"], close_times
            )
        visible_blocks[tf] = aligned
        pulses = {
            side: event_pulse(tf_zones[f"ifvg_{side}_confirmed"], close_times)
            for side in ("bull", "bear")
        }
        for side in ("bull", "bear"):
            confirm_col = f"ifvg_{side}_confirmed"
            available = merged[confirm_col].to_numpy(dtype=float) <= 0.0
            use = (pulses[side] > 0.0) & available
            if not use.any():
                continue
            merged.loc[use, confirm_col] = 1.0
            merged.loc[use, f"_ifvg_{side}_confirmation_tf_code"] = tf_codes[tf]
            for edge in ("low", "high"):
                aligned_col = f"{tf}_ifvg_{side}_{edge}"
                merged.loc[use, f"ifvg_{side}_{edge}"] = aligned.loc[use, aligned_col]
            origin_col = f"{tf}_ifvg_{side}_fvg_origin_bar"
            confirmed_time_col = f"{tf}_ifvg_{side}_confirmed_at_time_ns"
            if confirmed_time_col in aligned.columns:
                merged.loc[use, f"ifvg_{side}_confirmed_at_time_ns"] = aligned.loc[
                    use, confirmed_time_col
                ].to_numpy(dtype=float)
            native_origin = aligned.loc[use, origin_col].to_numpy(dtype=float)
            mapped_origin = np.full(len(native_origin), np.nan)
            for j, value in enumerate(native_origin):
                if not np.isfinite(value):
                    continue
                native_i = int(value)
                if native_i < 0 or native_i >= len(tf_bars):
                    continue
                origin_time = tf_bars.index[native_i]
                m1_i = primary_bars.index.searchsorted(origin_time)
                if m1_i < len(primary_bars) and primary_bars.index[m1_i] == origin_time:
                    mapped_origin[j] = float(m1_i)
            merged.loc[use, f"ifvg_{side}_fvg_origin_bar"] = mapped_origin
            origin_time_col = f"{tf}_ifvg_{side}_fvg_origin_time_ns"
            if origin_time_col in aligned.columns:
                merged.loc[use, f"ifvg_{side}_fvg_origin_time_ns"] = aligned.loc[
                    use, origin_time_col
                ].to_numpy(dtype=float)
    return merged, pd.concat(visible_blocks.values(), axis=1) if visible_blocks else pd.DataFrame(
        index=primary_bars.index
    )
