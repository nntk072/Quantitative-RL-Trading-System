"""Causal multi-TF alignment and US100/US500 join.

Higher-timeframe values are shifted by one HTF bar before forward-fill so M1
bar t only sees a *completed* higher-TF candle. Left-labeled bars spanning
``[T, T+period)`` become visible at ``T+period``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from market_data.futures.calendar import VenueCalendar

_TIMEFRAME_DURATION = {
    "M1": pd.Timedelta(minutes=1),
    "M3": pd.Timedelta(minutes=3),
    "M5": pd.Timedelta(minutes=5),
    "M10": pd.Timedelta(minutes=10),
    "M15": pd.Timedelta(minutes=15),
    "M30": pd.Timedelta(minutes=30),
    "H1": pd.Timedelta(hours=1),
    "H4": pd.Timedelta(hours=4),
    "D1": pd.Timedelta(days=1),
}


def timeframe_close_times(
    bars: pd.DataFrame,
    timeframe: str,
    scheduled_closes: dict[str, str] | None = None,
    session_start: str = "16:30",
) -> pd.Series:
    """Return bar close timestamps from open-stamped bars and the session calendar.

    Intraday bars normally close one timeframe after their open. If a bar
    overlaps a date's scheduled NY close, its availability is clipped to that
    known close. Daily bars keep their broker-midnight boundary.

    Args:
        bars: Open-stamped bars; the index holds each bar's open time.
        timeframe: Timeframe label such as ``M5``; matched case-insensitively.
        scheduled_closes: Optional mapping of local ``YYYY-MM-DD`` date to the scheduled NY close
            ``HH:MM`` time. When empty or ``None``, no bar is clipped.
        session_start: ``HH:MM`` time; bars opening before it on a date are never clipped.

    Returns:
        Series named ``availability_time`` indexed like ``bars``: the time each bar becomes
        complete and therefore usable.

    Raises:
        ValueError: If ``timeframe`` is not one of the supported labels.
    """
    tf = str(timeframe).upper()
    if tf not in _TIMEFRAME_DURATION:
        raise ValueError(f"unsupported timeframe for close-time calculation: {timeframe}")
    index = pd.DatetimeIndex(bars.index)
    closes = index + _TIMEFRAME_DURATION[tf]
    if tf == "D1" or not scheduled_closes or len(index) == 0:
        return pd.Series(closes, index=bars.index, name="availability_time")
    start = pd.Timestamp(f"2000-01-01 {session_start}").time()
    clipped = list(closes)
    for position, opened in enumerate(index):
        local_date = opened.strftime("%Y-%m-%d")
        scheduled = scheduled_closes.get(local_date)
        if scheduled is None or opened.time() < start:
            continue
        close_time = pd.Timestamp(f"{local_date} {scheduled}")
        if opened.tz is not None:
            close_time = close_time.tz_localize(opened.tz)
        if opened < close_time < closes[position]:
            clipped[position] = close_time
    return pd.Series(pd.DatetimeIndex(clipped), index=bars.index, name="availability_time")


def venue_timeframe_close_times(
    bars: pd.DataFrame,
    timeframe: str,
    calendar: VenueCalendar,
    *,
    as_of_ns: int | Sequence[int] | None = None,
) -> pd.Series:
    """Return availability only for bars wholly contained in one venue session segment.

    The calendar revision for each row is selected as of the row timestamp unless a
    caller supplies a frozen scalar or per-row publication cutoff. Bars outside a
    published session, overlapping a maintenance break, or extending past the session
    close have ``NaT`` availability and are not forward-aligned into later observations.

    Args:
        bars: Bars indexed by their timezone-aware timestamps.
        timeframe: Supported bar duration label, matched case-insensitively.
        calendar: Versioned venue calendar used to resolve session segments.
        as_of_ns: Optional scalar or per-bar UTC nanosecond publication cutoff.

    Returns:
        ``availability_time`` series indexed like ``bars``; invalid session bars are ``NaT``.

    Raises:
        ValueError: If timeframe is unsupported, timestamps are naive, or cutoff count differs.
    """
    tf = str(timeframe).upper()
    if tf not in _TIMEFRAME_DURATION:
        raise ValueError(f"unsupported timeframe for close-time calculation: {timeframe}")
    index = pd.DatetimeIndex(bars.index)
    if index.tz is None:
        raise ValueError("venue calendars require timezone-aware UTC bar timestamps")
    utc_index = index.tz_convert("UTC")
    timestamps = utc_index.to_numpy(dtype="datetime64[ns]").view("int64")
    cutoffs: NDArray[np.int64]
    if as_of_ns is None:
        cutoffs = timestamps
    elif type(as_of_ns) is int:
        cutoffs = np.full(len(index), as_of_ns, dtype=np.int64)
    else:
        cutoffs = np.asarray(as_of_ns, dtype=np.int64)
        if cutoffs.ndim != 1 or len(cutoffs) != len(index):
            raise ValueError("as_of_ns must have one timestamp per bar")
    availability: list[pd.Timestamp | None] = []
    duration_ns = int(_TIMEFRAME_DURATION[tf].value)
    for timestamp, cutoff in zip(timestamps, cutoffs, strict=True):
        opened_ns = int(timestamp)
        resolved = calendar.session_for_timestamp_date(opened_ns, int(cutoff))
        session = resolved.session
        if session.open_ns is None or session.close_ns is None:
            availability.append(None)
            continue
        if not session.open_ns <= opened_ns < session.close_ns:
            availability.append(None)
            continue
        bucket_close_ns = opened_ns + duration_ns
        overlaps_break = any(
            opened_ns < interval.end_ns and interval.start_ns < bucket_close_ns
            for interval in session.breaks
        )
        if bucket_close_ns > session.close_ns or overlaps_break:
            availability.append(None)
        else:
            availability.append(pd.Timestamp(bucket_close_ns, unit="ns", tz="UTC"))
    utc_availability = pd.DatetimeIndex(availability, tz="UTC")
    return pd.Series(utc_availability, index=bars.index, name="availability_time")


def source_print_availability_times(
    bars: pd.DataFrame,
    timeframe: str,
    source_available_at: pd.Series,
    *,
    source_complete: pd.Series | None = None,
) -> pd.Series:
    """Return HTF availability from every M1 source row included in each bucket.

    A bucket is available at the latest source ``available_at`` timestamp only when
    every included row has a valid timestamp and is explicitly complete. Only
    boolean values are accepted; missing or malformed completeness produces ``NaT``.
    The caller must ensure the completeness series covers the full expected source
    bucket: this function cannot infer absent source rows from the supplied rows.
    Regular calendar gaps such as maintenance breaks do not invalidate a bucket
    when the supplied included rows are complete.

    Args:
        bars: Resampled HTF bars with left-labeled, timezone-aware open timestamps.
        timeframe: Supported timeframe label.
        source_available_at: Per-source-row availability timestamps indexed by M1 open time.
        source_complete: Per-source-row completeness flags. Omission fails closed.

    Returns:
        UTC availability timestamps indexed like ``bars``; unknown buckets are ``NaT``.
    """
    tf = str(timeframe).upper()
    if tf not in _TIMEFRAME_DURATION:
        raise ValueError(f"unsupported timeframe for source availability: {timeframe}")
    index = pd.DatetimeIndex(bars.index)
    source_index = pd.DatetimeIndex(source_available_at.index)
    if source_available_at.empty:
        return pd.Series(
            pd.NaT, index=bars.index, name="availability_time", dtype="datetime64[ns, UTC]"
        )
    if index.tz is None or source_index.tz is None:
        raise ValueError("source-print availability requires timezone-aware indexes")
    if source_complete is None:
        return pd.Series(
            pd.NaT, index=bars.index, name="availability_time", dtype="datetime64[ns, UTC]"
        )
    complete = source_complete.reindex(source_available_at.index)
    available = pd.to_datetime(source_available_at, utc=True, errors="coerce")
    complete = complete.map(lambda value: isinstance(value, (bool, np.bool_)) and bool(value))
    source_index = source_index.tz_convert("UTC")
    bucket_index = index.tz_convert("UTC")
    duration = _TIMEFRAME_DURATION[tf]
    values: list[pd.Timestamp | None] = []
    for opened in bucket_index:
        mask = (source_index >= opened) & (source_index < opened + duration)
        if not bool(mask.any()) or not bool(complete.iloc[np.flatnonzero(mask)].all()):
            values.append(None)
            continue
        timestamps = available.iloc[np.flatnonzero(mask)]
        if timestamps.isna().any():
            values.append(None)
        else:
            values.append(pd.Timestamp(timestamps.max()))
    return pd.Series(pd.DatetimeIndex(values, tz="UTC"), index=bars.index, name="availability_time")


def _prefix_cols(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Return a copy of ``df`` with every column renamed to ``<prefix>_<column>``.

    Args:
        df: Frame to rename. It is not modified.
        prefix: Prefix prepended to each column name.

    Returns:
        The renamed copy.
    """
    df = df.copy()
    df.columns = [f"{prefix}_{c}" for c in df.columns]
    return df


def align_timeframes(
    m1: pd.DataFrame,
    higher: dict[str, pd.DataFrame],
    prefix: str = "",
    completed_bars: bool = True,
    availability_times: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Merge higher-TF DataFrames into the M1 spine causally.

    A higher-timeframe value becomes available only after its bar closes, and is carried onto
    M1 rows by forward fill; nothing is backward filled. With ``completed_bars=True`` and no
    ``availability_times``, each higher-TF frame is shifted one row so M1 at time t sees the
    last fully closed HTF candle, never the still-forming one. Callers whose inputs already carry
    the shift must pass ``completed_bars=False`` or align without this helper.

    Args:
        m1: M1 DataFrame (reference spine); must have a tz-aware DatetimeIndex.
        higher: Dict mapping timeframe label (e.g. ``"M5"``) to the corresponding
            bar DataFrame. ``None`` or empty frames are skipped.
        prefix: Optional column prefix (e.g. symbol name).
        completed_bars: If True (default), ``shift(1)`` before ffill. Ignored for a timeframe
            that has ``availability_times``.
        availability_times: Optional per-timeframe close timestamps indexed like ``higher[tf]``.
            A feature becomes visible on the M1 spine at its close timestamp. This
            handles gaps and shortened final bars without using the next observed
            HTF row as a proxy for the close. Rows with missing close times are dropped.
            When two rows share a close time, the last one is kept.

    Returns:
        Copy of ``m1`` with each higher-TF column added as ``<tf>_<column>``, or
        ``<prefix>_<tf>_<column>`` when ``prefix`` is set. Higher-TF rows that precede an M1 row
        supply its value; M1 rows before the first available value are missing.
    """
    result = m1.copy()
    if prefix:
        result = _prefix_cols(result, prefix)

    for tf, tf_df in higher.items():
        if tf_df is None or tf_df.empty:
            continue
        cols = {c: f"{prefix}_{tf}_{c}" if prefix else f"{tf}_{c}" for c in tf_df.columns}
        tf_renamed = tf_df.rename(columns=cols)
        close_times = (availability_times or {}).get(tf)
        if close_times is not None:
            close_times = pd.Series(close_times, index=tf_df.index)
            valid = close_times.notna()
            tf_renamed = tf_renamed.loc[valid].copy()
            tf_renamed.index = pd.DatetimeIndex(close_times.loc[valid])
            tf_renamed = tf_renamed.loc[~tf_renamed.index.duplicated(keep="last")]
        elif completed_bars:
            tf_renamed = tf_renamed.shift(1)
        tf_reindexed = tf_renamed.sort_index().reindex(result.index, method="ffill")
        result = pd.concat([result, tf_reindexed], axis=1)

    return result


def join_symbols(
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    secondary_prefix: str = "sec",
) -> pd.DataFrame:
    """Join secondary (e.g. US500) columns onto the primary (US100) spine.

    Uses ``merge_asof`` with ``direction="backward"``: each primary row takes the latest secondary
    row stamped at or before it. That matches on timestamps only; this function does not delay
    secondary values until the secondary bar closes, so callers align bar timeframes beforehand.
    Both frames are expected to have a ``datetime`` index.

    Args:
        primary: Primary-symbol bars; the returned rows follow its sorted index.
        secondary: Secondary-symbol bars. It is not modified.
        secondary_prefix: Prefix added to secondary columns; also the suffix for names that collide.

    Returns:
        Primary rows with prefixed secondary columns, indexed by ``datetime``.
    """
    sec = secondary.copy()
    sec = _prefix_cols(sec, secondary_prefix)
    merged = pd.merge_asof(
        primary.sort_index().reset_index(),
        sec.sort_index().reset_index(),
        on="datetime",
        direction="backward",
        suffixes=("", f"_{secondary_prefix}"),
    )
    merged = merged.set_index("datetime")
    return merged
