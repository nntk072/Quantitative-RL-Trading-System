"""Pre-stop geometry of trade-idea candidates: fixed ATR stops, reward:risk exits and session range.

The product places a swing stop between 1 and 3 ATR of the setup timeframe and exits at real market levels.
This module asks the question before that choice: on the same candidates, what does a fixed stop of k ATR
return with fixed reward:risk exits, before and after tick costs, and how wide is that stop against the range
of the cash session.

Conventions follow the product. A candidate is entered at the next M1 open. Its own ATR is the ATR14 of the
setup timeframe at decision time. The stop sits k times that ATR from entry on the stop side. A fixed exit sits
R times the stop distance. Breakeven is off, so the stop distance is the only geometry being compared. A stop
and a target on the same bar count as the stop. A trade still open at the day close exits at that close.
Costs are the tick model of ``costs.tick_costs`` applied to each fixed exit. Random entries repeat the product's
draws (same year, time of day and side) with the stop scaled by M15 ATR, and are compared before costs only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from evaluation.trade_ideas.costs import TickQuotes, tick_costs
from evaluation.trade_ideas.settings import hhmm
from trading.orders import pattern_context

ATR_STOP_MULTIPLES: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0)
REWARD_RISK_EXITS: tuple[float, ...] = (1.0, 2.0, 3.0)
EXIT_STOP, EXIT_TARGET, EXIT_DAY_END = 0, 1, 2
EXIT_NAMES = {EXIT_STOP: "stop", EXIT_TARGET: "target", EXIT_DAY_END: "day_end"}


def own_atr_points(
    features: pd.DataFrame, timeframes: Sequence[str] | NDArray[Any], stamps_ns: NDArray[np.int64]
) -> NDArray[np.float64]:
    """ATR14 in points on each candidate's own timeframe, from the last feature row at or before its decision.

    Args:
        features: Feature frame indexed by tz-aware datetimes, with ``atr_points`` (M1) and
            ``{tf}_atr_points`` columns for each timeframe used.
        timeframes: Setup timeframe of each candidate.
        stamps_ns: Decision time of each candidate in UTC nanoseconds.

    Returns:
        ATR in points per candidate; NaN where no feature row at or before the decision carries it.
    """
    ft = (
        pd.DatetimeIndex(features.index)
        .tz_convert("UTC")
        .to_numpy(dtype="datetime64[ns]")
        .view("i8")
    )
    row = np.searchsorted(ft, stamps_ns, side="right") - 1
    tfs = np.asarray(timeframes, dtype=object)
    out = np.full(len(tfs), np.nan)
    for tf in np.unique(tfs):
        column = "atr_points" if tf == "M1" else f"{tf}_atr_points"
        mask = (tfs == tf) & (row >= 0)
        out[mask] = features[column].to_numpy(float)[row[mask]]
    return out


def session_ranges(
    bars: pd.DataFrame, session_tz: str, start: str, end: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Range in points of the cash session, so far at each bar and over the whole session of its day.

    A bar counts toward the session when its local time in ``session_tz`` lies in [start, end). The range so far
    is the highest high less the lowest low from the session start through that bar. The full range is the
    same over the whole session of that bar's day, which is only known after the close.

    Args:
        bars: M1 bars with ``high`` and ``low`` columns, indexed by tz-aware time.
        session_tz: Exchange time zone of the session.
        start: Session start, ``HH:MM`` in ``session_tz``.
        end: Session end, ``HH:MM`` in ``session_tz``; exclusive.

    Returns:
        The range so far and the full range per bar, in points; NaN outside the session.
    """
    local = pd.DatetimeIndex(bars.index).tz_convert(session_tz)
    minutes = (local.hour * 60 + local.minute).to_numpy()
    inside = (minutes >= hhmm(start)) & (minutes < hhmm(end))
    day = local.tz_localize(None).normalize()
    frame = pd.DataFrame(
        {
            "day": day,
            "hi": np.where(inside, bars["high"].to_numpy(float), -np.inf),
            "lo": np.where(inside, bars["low"].to_numpy(float), np.inf),
        }
    )
    grouped = frame.groupby("day", sort=False)
    so_far = grouped["hi"].cummax().to_numpy(float) - grouped["lo"].cummin().to_numpy(float)
    full = grouped["hi"].transform("max").to_numpy(float) - grouped["lo"].transform("min").to_numpy(
        float
    )
    return np.where(inside, so_far, np.nan), np.where(inside, full, np.nan)


def fixed_stop_paths(
    entry_at: NDArray[np.int64],
    end_at: NDArray[np.int64],
    side: NDArray[np.int64],
    stop_points: NDArray[np.float64],
    bars_arrays: tuple[NDArray[Any], ...],
    reward_risk: Sequence[float] = REWARD_RISK_EXITS,
) -> dict[str, NDArray[Any]]:
    """Gross R, outcome and exit bar of one fixed stop per candidate, for each fixed reward:risk exit.

    The window runs from the entry bar to the bar before ``end_at``. A stop and a target on one bar count as the
    stop. A trade that neither stops nor reaches its target exits at the close of the window's last bar, marked
    to that close in R. Gross R is before costs.

    Args:
        entry_at: Entry bar index per candidate (the next M1 bar after its decision).
        end_at: Bar index that closes each candidate's window (the day close).
        side: Direction per candidate, +1 long and -1 short.
        stop_points: Stop distance in points per candidate; NaN marks no trade.
        bars_arrays: Open, high, low and close arrays of the M1 bars.
        reward_risk: Fixed exits, as multiples of the stop distance.

    Returns:
        Arrays named ``rr{R}_gross``, ``rr{R}_won``, ``rr{R}_how`` (exit code) and ``rr{R}_exit`` (bar index).
    """
    op, hi, lo, cl = bars_arrays
    n = len(side)
    out: dict[str, NDArray[Any]] = {
        f"rr{rr:g}_{field}": np.full(n, np.nan)
        for rr in reward_risk
        for field in ("gross", "won", "how", "exit")
    }
    for i in range(n):
        a, b, s, d = int(entry_at[i]), int(end_at[i]), float(stop_points[i]), int(side[i])
        if not np.isfinite(s) or s <= 0.0 or b <= a or a >= len(op):
            continue
        entry = op[a]
        n_bars = b - a
        span = slice(a, b)
        fav = np.maximum.accumulate((hi[span] - entry) if d > 0 else (entry - lo[span]))
        adverse = (entry - lo[span]) if d > 0 else (hi[span] - entry)
        stop_hits = np.flatnonzero(adverse >= s - 1e-9)
        first_stop = int(stop_hits[0]) if len(stop_hits) else n_bars
        for rr in reward_risk:
            target_hits = np.flatnonzero(fav >= rr * s - 1e-9)
            first_target = int(target_hits[0]) if len(target_hits) else n_bars
            if first_stop < n_bars and first_stop <= first_target:
                gross, won, how, bar = -1.0, 0.0, EXIT_STOP, a + first_stop
            elif first_target < n_bars:
                gross, won, how, bar = float(rr), 1.0, EXIT_TARGET, a + first_target
            else:
                gross, won, how, bar = d * (cl[b - 1] - entry) / s, 0.0, EXIT_DAY_END, b - 1
            prefix = f"rr{rr:g}_"
            out[prefix + "gross"][i] = gross
            out[prefix + "won"][i] = won
            out[prefix + "how"][i] = how
            out[prefix + "exit"][i] = bar
    return out


def priced_fixed_stop(
    dec: pd.DatetimeIndex,
    setup: NDArray[Any],
    timeframe: NDArray[Any],
    direction: NDArray[np.int64],
    stop_points: NDArray[np.float64],
    gross: NDArray[np.float64],
    won: NDArray[np.float64],
    exit_bar: NDArray[np.float64],
    bars: pd.DataFrame,
    quotes: TickQuotes,
    *,
    max_slip: float,
    breakeven_buffer: float,
) -> dict[str, NDArray[Any]]:
    """Tick cost and net R of each fixed-stop trade, aligned to the candidates.

    Wraps ``costs.tick_costs``. Candidates without a stop or an exit bar are left unpriced. A candidate whose
    entry would have exceeded the slippage cap is marked ``refused`` and is not traded; a candidate without quotes
    is marked ``missing``.

    Args:
        dec: Decision time per candidate, tz-aware.
        setup: Setup family per candidate, as an array.
        timeframe: Setup timeframe per candidate, as an array.
        direction: Direction per candidate, +1 or -1.
        stop_points: Stop distance per candidate.
        gross: Gross R per candidate, before costs.
        won: 1 where the fixed target was reached, else 0.
        exit_bar: Exit bar index per candidate.
        bars: M1 bars used for the quotes' open and close.
        quotes: Time-sorted tick quotes.
        max_slip: Slippage cap in points (``costs.slippage_points``).
        breakeven_buffer: Breakeven buffer in points, used only to name exits.

    Returns:
        Arrays aligned to the candidates: ``cost`` in points, ``net`` in R, ``refused`` and ``missing``
        (1.0 or 0.0), and ``exit_name``.
    """
    trades = pd.DataFrame(
        {
            "dec": dec,
            "setup_family": setup,
            "source_timeframe": timeframe,
            "direction": direction,
            "stop_points": stop_points,
            "near_gross": gross,
            "near_won": won,
            "near_exit": exit_bar,
            "near_net": np.full(len(exit_bar), np.nan),
            "any_level": True,
        }
    )
    keep = np.flatnonzero((trades.stop_points.notna() & trades.near_exit.notna()).to_numpy())
    res = tick_costs(trades, bars, quotes, max_slip=max_slip, breakeven_buffer=breakeven_buffer)
    n = len(trades)
    out: dict[str, NDArray[Any]] = {
        "cost": np.full(n, np.nan),
        "net": np.full(n, np.nan),
        "refused": np.full(n, np.nan),
        "missing": np.full(n, np.nan),
        "exit_name": np.full(n, "", dtype=object),
    }
    if len(keep) != len(res):
        raise AssertionError("tick_costs returned a different number of trades than were submitted")
    out["cost"][keep] = res["cost"].to_numpy(float)
    out["net"][keep] = res["net_tick"].to_numpy(float)
    out["refused"][keep] = res["refused"].to_numpy(float)
    out["missing"][keep] = res["missing"].fillna(0.0).to_numpy(float)
    out["exit_name"][keep] = res["kind"].to_numpy(object)
    return out


def random_entry_paths(
    days: pd.DatetimeIndex,
    years: NDArray[np.int64],
    minutes: NDArray[np.int64],
    side: NDArray[np.int64],
    stop_points: NDArray[np.float64],
    atr15_at_signal: NDArray[np.float64],
    bars_arrays: tuple[NDArray[Any], ...],
    bar_ns: NDArray[np.int64],
    atr15: NDArray[np.float64],
    *,
    wall_clock_tz: str,
    close_minutes: int,
    draws: int,
    seed: int,
    reward_risk: Sequence[float] = REWARD_RISK_EXITS,
) -> dict[str, NDArray[Any]]:
    """Gross R of random entries with the same side, time of day and stop geometry as each candidate.

    Each draw moves every candidate to a random day of its own year at the same wall-clock minute. The stop is
    the candidate's stop in M15 ATR units, scaled by the M15 ATR at the random entry, as in the product's random
    baseline. Random entries are measured before costs.

    Args:
        days: Wall-clock decision day per candidate, naive.
        years: Calendar year per candidate.
        minutes: Wall-clock minute of day per candidate.
        side: Direction per candidate.
        stop_points: Stop distance per candidate in points, at its decision.
        atr15_at_signal: M15 ATR at each candidate's decision bar, in points.
        bars_arrays: Open, high, low and close arrays of the M1 bars.
        bar_ns: M1 bar open times in UTC nanoseconds.
        atr15: M15 ATR per M1 bar, in points.
        wall_clock_tz: Zone of the wall-clock days.
        close_minutes: Day close in minutes after midnight, wall clock.
        draws: Number of random draws.
        seed: Random seed.
        reward_risk: Fixed exits, as multiples of the stop distance.

    Returns:
        Mean gross R and mean target hit over the draws, named ``rnd_rr{R}_gross`` and ``rnd_rr{R}_won``.
    """
    rng = np.random.default_rng(seed)
    n = len(side)
    sums: dict[str, NDArray[np.float64]] = {}
    counts = np.zeros(n)
    for _ in range(draws):
        other = days.to_numpy().copy()
        for year in np.unique(years):
            pool = days[years == year].unique().to_numpy()
            other[years == year] = rng.choice(pool, size=int((years == year).sum()))
        other_days = pd.DatetimeIndex(other)
        at = np.searchsorted(
            bar_ns,
            wall_to_utc_ns(other_days + pd.to_timedelta(minutes, unit="min"), wall_clock_tz),
            side="right",
        )
        end = np.searchsorted(
            bar_ns,
            wall_to_utc_ns(other_days + pd.Timedelta(minutes=close_minutes), wall_clock_tz),
            side="right",
        )
        scale = atr15[np.clip(at - 1, 0, len(bar_ns) - 1)]
        random_stop = stop_points / atr15_at_signal * scale
        drawn = fixed_stop_paths(at, end, side, random_stop, bars_arrays, reward_risk)
        valid = np.isfinite(drawn[f"rr{reward_risk[0]:g}_gross"])
        counts += valid
        for rr in reward_risk:
            for field in ("gross", "won"):
                key = f"rnd_rr{rr:g}_{field}"
                values = np.where(valid, drawn[f"rr{rr:g}_{field}"], 0.0)
                sums[key] = sums.get(key, np.zeros(n)) + values
    out: dict[str, NDArray[np.float64]] = {}
    for key, total in sums.items():
        out[key] = np.where(counts > 0, total / np.maximum(counts, 1), np.nan)
    return out


def wall_to_utc_ns(local: pd.DatetimeIndex, tz: str) -> NDArray[np.int64]:
    """UTC nanoseconds of wall-clock times in ``tz``; ambiguous times are dropped and gaps shift forward.

    Args:
        local: Naive wall-clock timestamps.
        tz: Wall-clock zone.

    Returns:
        Integer UTC nanoseconds for each timestamp.
    """
    localized = local.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").tz_convert(
        "UTC"
    )
    return np.asarray(localized.to_numpy(dtype="datetime64[ns]").view("i8"))


def atr15_by_bar(bars: pd.DataFrame) -> NDArray[np.float64]:
    """M15 ATR per M1 bar, as the product computes it for random-entry scaling.

    Args:
        bars: M1 bars with ``high``, ``low`` and ``close`` columns, indexed by tz-aware time.

    Returns:
        ATR in points per bar.
    """
    index = pd.DatetimeIndex(bars.index).tz_convert("UTC")
    _, atr = pattern_context(index, bars["high"], bars["low"], bars["close"])
    return np.asarray(atr, dtype=float)
