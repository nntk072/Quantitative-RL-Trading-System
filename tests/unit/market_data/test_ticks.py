"""Tests: TickBook quote lookup + chunked builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from market_data.cache.ticks import tick_cache_is_complete, write_tick_cache
from market_data.loading import build_tick_books, tick_book_pipeline
from market_data.loading.bars import iter_ticks_chunks, load_bars, load_ticks
from market_data.loading.ticks import (
    TICK_CACHE_VERSION,
    TickBook,
    TickBookBuildDiagnostics,
    _ffill_inplace,
    build_tick_book,
    limit_entry_execution_rng,
    nearest_exit_tick_quote,
    nearest_exit_tick_quote_with_time,
    nearest_tick_execution,
    resolve_tick_execution,
    resolve_tick_execution_by_deadline,
    resolve_tick_exit,
    resolve_tick_limit_execution,
    tick_execution_coverage,
    tick_price_reaches_level,
    ticks_covering,
)
from market_data.transforms.activity import (
    activity_series,
    attach_activity,
    load_tick_index,
    tick_counts_from_index,
)
from market_data.transforms.price_grid import tick_cache_filename


def _make_book() -> TickBook:
    times = pd.to_datetime(
        [
            "2025-01-06 16:30:00",
            "2025-01-06 16:30:05",
            "2025-01-06 16:30:10",
        ],
        utc=True,
    )
    ts_ns = times.values.astype("int64")
    bid = np.array([100.0, 100.5, 101.0])
    ask = np.array([100.6, 101.1, 101.6])
    return TickBook(ts_ns, bid, ask)


def test_quote_at_exact_tick():
    book = _make_book()
    ts = pd.Timestamp("2025-01-06 16:30:05", tz="UTC")
    quote = book.quote_at(ts)
    assert quote is not None
    bid, ask = quote
    assert bid == pytest.approx(100.5)
    assert ask == pytest.approx(101.1)


@pytest.mark.parametrize(
    ("source_wall_time", "expected_tick_utc"),
    (
        ("2025-12-31 22:49:00", "2025-12-31 20:50:30+00:00"),
        ("2025-07-01 22:49:00", "2025-07-01 19:50:30+00:00"),
    ),
)
def test_ticks_covering_interprets_helsinki_source_clock_for_dst(
    source_wall_time: str, expected_tick_utc: str
) -> None:
    bar_time = pd.Timestamp(source_wall_time, tz="Etc/GMT-3")
    tick_time = pd.Timestamp(expected_tick_utc)
    book = TickBook(
        np.array([tick_time.value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )
    bars = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex([bar_time]))

    sliced = ticks_covering(book, bars, source_clock_model="europe_helsinki")

    assert sliced is not None
    assert sliced.content_sha256() == book.content_sha256()


def test_tickbook_content_hash_includes_stable_quote_order() -> None:
    book = _make_book()
    identical = TickBook(book._ts.copy(), book._bid.copy(), book._ask.copy())
    reordered = TickBook(book._ts[::-1].copy(), book._bid[::-1].copy(), book._ask[::-1].copy())
    repriced = TickBook(book._ts.copy(), book._bid + 0.01, book._ask.copy())

    assert book.content_sha256() == identical.content_sha256()
    assert book.content_sha256() != reordered.content_sha256()
    assert book.content_sha256() != repriced.content_sha256()


def test_limit_latency_rng_is_stable_for_shared_order_intent() -> None:
    submission = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    environment_rng = limit_entry_execution_rng(42, submission, 1, 20_000.0, candidate_id=17)
    backtest_rng = limit_entry_execution_rng(42, submission, 1, 20_000.0, candidate_id=17)

    assert (
        environment_rng.integers(0, 10_000, size=8).tolist()
        == backtest_rng.integers(0, 10_000, size=8).tolist()
    )


@pytest.mark.parametrize(
    ("order_time", "direction", "limit_price", "candidate_id"),
    (
        (pd.Timestamp("2025-01-06 16:30:00"), 1, 20_000.0, 17),
        (pd.Timestamp("2025-01-06 16:30:00", tz="UTC"), 0, 20_000.0, 17),
        (pd.Timestamp("2025-01-06 16:30:00", tz="UTC"), 1, 0.0, 17),
        (pd.Timestamp("2025-01-06 16:30:00", tz="UTC"), 1, 20_000.0, -1),
    ),
)
def test_limit_latency_rng_rejects_invalid_order_identity(
    order_time: pd.Timestamp, direction: int, limit_price: float, candidate_id: int
) -> None:
    with pytest.raises(ValueError):
        limit_entry_execution_rng(42, order_time, direction, limit_price, candidate_id)


def test_equal_timestamp_quote_uses_first_source_row_across_chunks(tmp_path: Path):
    csv_path = tmp_path / "equal_timestamp_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "16:30:00.000", 100.0, 100.6),
            ("2025.01.06", "16:30:00.000", 100.2, 100.8),
            ("2025.01.06", "16:30:01.000", 101.0, 101.6),
        ],
    )
    book = build_tick_book(csv_path, session_start=None, session_end=None, chunksize=1)
    tick_time = pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3")

    event = book.quote_event_at(tick_time)
    fill = resolve_tick_execution(
        book,
        tick_time,
        np.random.default_rng(1729),
        max_latency_ns_exclusive=0,
    )

    assert event is not None
    assert event[1:] == pytest.approx((100.0, 100.6))
    assert fill is not None
    assert fill.tick_time == pd.Timestamp("2025-01-06 13:30:00", tz="UTC")
    assert (fill.bid, fill.ask) == pytest.approx((100.0, 100.6))


def test_quote_at_before_first_tick_returns_none():
    book = _make_book()
    ts = pd.Timestamp("2025-01-06 16:29:00", tz="UTC")
    assert book.quote_at(ts) is None


def test_quote_at_after_last_tick_returns_none_instead_of_stale_quote():
    book = _make_book()
    ts = pd.Timestamp("2025-01-06 16:30:11", tz="UTC")
    assert book.quote_at(ts) is None
    assert book.quote_event_at(ts) is None


def test_randomized_tick_execution_is_reproducible_and_never_uses_prearrival_tick():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    tick_times = pd.to_datetime(
        [start + pd.Timedelta(milliseconds=10), start + pd.Timedelta(milliseconds=40)],
        utc=True,
    )
    book = TickBook(
        tick_times.values.astype("int64"),
        np.array([100.0, 101.0]),
        np.array([100.5, 101.5]),
    )

    first = resolve_tick_execution(book, start, np.random.default_rng(1729))
    repeated = resolve_tick_execution(book, start, np.random.default_rng(1729))

    assert first == repeated
    assert first is not None
    assert 0 <= first.latency_ns < 30_000_000
    assert first.tick_time >= first.arrival_time


def test_randomized_execution_can_use_first_tick_after_coverage_start():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    first_tick = start + pd.Timedelta(seconds=1)
    book = TickBook(
        np.array([first_tick.value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    fill = resolve_tick_execution(book, start, np.random.default_rng(1729))

    assert fill is not None
    assert fill.tick_time == first_tick
    assert fill.tick_time >= fill.arrival_time
    assert fill.bid == pytest.approx(100.0)


def test_zero_latency_execution_uses_first_tick_at_or_after_order_time():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    tick_time = start + pd.Timedelta(milliseconds=2)
    book = TickBook(
        np.array([tick_time.value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    fill = resolve_tick_execution(
        book,
        start,
        np.random.default_rng(1729),
        max_latency_ns_exclusive=0,
    )

    assert fill is not None
    assert fill.latency_ns == 0
    assert fill.arrival_time == start
    assert fill.tick_time == tick_time
    assert fill.tick_time >= fill.arrival_time


def test_randomized_execution_rejects_first_tick_beyond_quote_wait_limit():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    book = TickBook(
        np.array([(start + pd.Timedelta(seconds=2)).value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )
    assert (
        resolve_tick_execution(
            book,
            start,
            np.random.default_rng(1729),
            max_quote_wait_ns=1_000_000_000,
        )
        is None
    )


def test_tick_execution_fails_closed_if_quote_accessor_returns_prearrival_tick() -> None:
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")

    class PrearrivalQuoteBook(TickBook):
        def execution_quote_event_at(
            self, timestamp: pd.Timestamp
        ) -> tuple[pd.Timestamp, float, float]:
            return pd.Timestamp(timestamp) - pd.Timedelta(nanoseconds=1), 100.0, 100.5

    book = PrearrivalQuoteBook(
        np.array([(start + pd.Timedelta(seconds=1)).value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    with pytest.raises(RuntimeError, match="pre-arrival quote"):
        resolve_tick_execution(
            book,
            start,
            np.random.default_rng(1729),
            max_latency_ns_exclusive=0,
        )


def test_scheduled_close_execution_uses_first_tick_after_arrival():
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")
    latency_ns = int(np.random.default_rng(1729).integers(0, 30_000_000))
    eligible_tick = deadline + pd.Timedelta(latency_ns + 1_000_000, unit="ns")
    next_session_tick = deadline + pd.Timedelta(hours=5)
    book = TickBook(
        np.array([eligible_tick.value, next_session_tick.value], dtype=np.int64),
        np.array([100.0, 101.0]),
        np.array([100.5, 101.5]),
    )

    fill = resolve_tick_execution(
        book,
        deadline,
        np.random.default_rng(1729),
        max_latency_ns_exclusive=30_000_000,
        max_quote_wait_ns=60_000_000_000,
    )

    assert fill is not None
    assert 0 <= fill.latency_ns < 30_000_000
    assert fill.arrival_time >= deadline
    assert fill.tick_time > fill.arrival_time
    assert fill.tick_time == eligible_tick
    assert (fill.bid, fill.ask) == pytest.approx((100.0, 100.5))


def test_scheduled_close_rejects_quotes_only_before_arrival():
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")
    prior_tick = deadline - pd.Timedelta(milliseconds=1)
    book = TickBook(
        np.array([prior_tick.value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    fill = resolve_tick_execution(
        book,
        deadline,
        np.random.default_rng(1729),
        max_latency_ns_exclusive=30_000_000,
        max_quote_wait_ns=60_000_000_000,
    )

    assert fill is None


def test_scheduled_close_uses_first_quote_after_arrival_before_deadline():
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")
    order_time = deadline - pd.Timedelta(minutes=1)
    latency_ns = int(np.random.default_rng(1729).integers(0, 30_000_000))
    arrival = order_time + pd.Timedelta(latency_ns, unit="ns")
    eligible_tick = arrival + pd.Timedelta(milliseconds=1)
    book = TickBook(
        np.array([eligible_tick.value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    fill = resolve_tick_execution_by_deadline(
        book,
        order_time,
        deadline,
        np.random.default_rng(1729),
        max_latency_ns_exclusive=30_000_000,
        max_quote_wait_ns=60_000_000_000,
    )

    assert fill is not None
    assert fill.order_time == order_time
    assert order_time <= fill.arrival_time < fill.tick_time <= deadline
    assert fill.tick_time == eligible_tick


def test_scheduled_close_validates_aware_order_times_and_deadline_order():
    book = _make_book()
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")

    with pytest.raises(ValueError, match="timezone-aware"):
        resolve_tick_execution_by_deadline(
            book,
            pd.Timestamp("2025-01-06 19:59:00"),
            deadline,
            np.random.default_rng(1),
        )

    with pytest.raises(ValueError, match="cannot be after deadline"):
        resolve_tick_execution_by_deadline(
            book,
            deadline + pd.Timedelta(nanoseconds=1),
            deadline,
            np.random.default_rng(1),
        )


def test_buy_limit_uses_first_executable_ask_at_or_below_limit():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    times = pd.to_datetime(
        [start, start + pd.Timedelta(seconds=5), start + pd.Timedelta(seconds=10)], utc=True
    )
    book = TickBook(
        times.values.astype("int64"),
        np.array([101.0, 100.5, 100.0]),
        np.array([101.6, 101.1, 100.6]),
    )

    fill = resolve_tick_limit_execution(
        book,
        direction=1,
        limit_price=101.1,
        order_time=start,
        expiry_time=start + pd.Timedelta(seconds=10),
        rng=np.random.default_rng(1),
    )

    assert fill is not None
    assert fill.tick_time == start + pd.Timedelta(seconds=5)
    assert (fill.bid, fill.ask) == pytest.approx((100.5, 101.1))
    assert fill.limit_price == pytest.approx(101.1)


def test_sell_limit_uses_first_executable_bid_at_or_above_limit():
    book = _make_book()
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")

    fill = resolve_tick_limit_execution(
        book,
        direction=-1,
        limit_price=100.5,
        order_time=start,
        expiry_time=start + pd.Timedelta(seconds=10),
        rng=np.random.default_rng(1),
    )

    assert fill is not None
    assert fill.tick_time == start + pd.Timedelta(seconds=5)
    assert (fill.bid, fill.ask) == pytest.approx((100.5, 101.1))


def test_limit_execution_can_require_trade_through_for_queue_sensitivity():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    times = pd.to_datetime(
        [start, start + pd.Timedelta(seconds=5), start + pd.Timedelta(seconds=10)], utc=True
    )
    book = TickBook(
        times.values.astype("int64"),
        np.array([101.0, 100.5, 100.0]),
        np.array([101.6, 101.1, 100.6]),
    )

    fill = resolve_tick_limit_execution(
        book,
        direction=1,
        limit_price=101.1,
        order_time=start,
        expiry_time=start + pd.Timedelta(seconds=10),
        rng=np.random.default_rng(1),
        require_trade_through=True,
    )

    assert fill is not None
    assert fill.tick_time == times[2]


def test_limit_execution_respects_inclusive_expiry():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    times = pd.to_datetime(
        [start + pd.Timedelta(milliseconds=1), start + pd.Timedelta(milliseconds=2)],
        utc=True,
    )
    book = TickBook(
        times.values.astype("int64"),
        np.array([100.0, 100.0]),
        np.array([101.0, 100.5]),
    )

    fill = resolve_tick_limit_execution(
        book,
        direction=1,
        limit_price=100.5,
        order_time=start,
        expiry_time=times[1],
        rng=np.random.default_rng(1),
    )

    assert fill is not None
    assert fill.tick_time == times[1]
    assert fill.tick_time <= times[1]


def test_limit_execution_rejects_order_arrival_after_expiry():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    seed = 1729
    latency_ns = int(np.random.default_rng(seed).integers(0, 30_000_000))
    assert latency_ns > 0
    expiry = start + pd.Timedelta(latency_ns - 1, unit="ns")
    book = TickBook(
        np.array([start.value, expiry.value], dtype=np.int64),
        np.array([100.0, 100.0]),
        np.array([101.0, 100.0]),
    )

    fill = resolve_tick_limit_execution(
        book,
        direction=1,
        limit_price=100.0,
        order_time=start,
        expiry_time=expiry,
        rng=np.random.default_rng(seed),
        max_latency_ns_exclusive=30_000_000,
    )

    assert fill is None


def test_limit_execution_rejects_invalid_side_price_and_timestamps():
    book = _make_book()
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    rng = np.random.default_rng(1)

    with pytest.raises(ValueError, match="direction"):
        resolve_tick_limit_execution(book, 0, 100.0, start, start, rng)
    with pytest.raises(ValueError, match="limit_price"):
        resolve_tick_limit_execution(book, 1, float("nan"), start, start, rng)
    with pytest.raises(ValueError, match="timezone-aware"):
        resolve_tick_limit_execution(
            book,
            1,
            100.0,
            pd.Timestamp("2025-01-06 16:30:00"),
            start,
            rng,
        )


def test_scheduled_close_rejects_quote_before_sampled_arrival():
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")
    order_time = deadline - pd.Timedelta(minutes=1)
    seed = 1729
    latency_ns = int(np.random.default_rng(seed).integers(0, 30_000_000))
    assert latency_ns > 0
    pre_arrival_tick = order_time + pd.Timedelta(latency_ns - 1, unit="ns")
    next_session_tick = deadline + pd.Timedelta(hours=5)
    book = TickBook(
        np.array([pre_arrival_tick.value, next_session_tick.value], dtype=np.int64),
        np.array([100.0, 101.0]),
        np.array([100.5, 101.5]),
    )

    fill = resolve_tick_execution_by_deadline(
        book,
        order_time,
        deadline,
        np.random.default_rng(seed),
        max_latency_ns_exclusive=30_000_000,
        max_quote_wait_ns=60_000_000_000,
    )

    assert fill is None


def test_scheduled_close_rejects_first_quote_after_wait_bound():
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")
    order_time = deadline - pd.Timedelta(minutes=1)
    seed = 1729
    latency_ns = int(np.random.default_rng(seed).integers(0, 30_000_000))
    arrival = order_time + pd.Timedelta(latency_ns, unit="ns")
    late_tick = arrival + pd.Timedelta(seconds=1)
    book = TickBook(
        np.array([late_tick.value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    assert (
        resolve_tick_execution_by_deadline(
            book,
            order_time,
            deadline,
            np.random.default_rng(seed),
            max_latency_ns_exclusive=30_000_000,
            max_quote_wait_ns=500_000_000,
        )
        is None
    )


def test_scheduled_close_rejects_last_quote_outside_age_limit():
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")
    order_time = deadline - pd.Timedelta(minutes=1)
    stale_tick = order_time - pd.Timedelta(seconds=1)
    book = TickBook(
        np.array([stale_tick.value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    assert (
        resolve_tick_execution_by_deadline(
            book,
            order_time,
            deadline,
            np.random.default_rng(1729),
            max_latency_ns_exclusive=30_000_000,
            max_quote_wait_ns=60_000_000_000,
        )
        is None
    )


def test_tick_execution_coverage_requires_quote_for_all_allowed_latencies():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    order_times = pd.date_range(start, periods=2, freq="1min")
    book = TickBook(
        np.array([(order_times[0] + pd.Timedelta(milliseconds=30)).value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    report = tick_execution_coverage(
        book,
        order_times,
        max_latency_ns_exclusive=30_000_000,
        max_quote_wait_ms=1_000,
    )

    assert report["order_count"] == 2
    assert report["covered_count"] == 1
    assert report["unavailable_count"] == 1
    assert report["coverage_fraction"] == 0.5
    assert report["first_unavailable_order_time"] == order_times[1].isoformat()


def test_tick_execution_coverage_accepts_quote_at_latest_arrival_edge():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    order_time = pd.DatetimeIndex([start])
    book = TickBook(
        np.array([(start + pd.Timedelta(nanoseconds=29_999_999)).value]),
        np.array([100.0]),
        np.array([100.5]),
    )

    report = tick_execution_coverage(
        book,
        order_time,
        max_latency_ns_exclusive=30_000_000,
        max_quote_wait_ms=30,
    )

    assert report["coverage_fraction"] == 1.0
    assert report["unavailable_count"] == 0


def test_randomized_tick_exit_records_trigger_arrival_and_executable_quote():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    trigger = start + pd.Timedelta(seconds=5)
    tick_times = pd.to_datetime(
        [trigger, trigger + pd.Timedelta(milliseconds=10), trigger + pd.Timedelta(milliseconds=40)],
        utc=True,
    )
    book = TickBook(
        tick_times.values.astype("int64"),
        np.array([94.0, 95.0, 96.0]),
        np.array([94.5, 95.5, 96.5]),
    )

    result = resolve_tick_exit(
        book,
        start,
        direction=1,
        sl=95.0,
        tp=None,
        rng=np.random.default_rng(1729),
    )

    assert result is not None
    assert result.kind == "sl"
    assert result.trigger_time == trigger
    assert 0 <= result.quote.latency_ns < 30_000_000
    assert result.quote.tick_time >= result.quote.arrival_time
    assert result.quote.bid in (94.0, 95.0, 96.0)


def test_tick_exit_rejects_invalid_direction() -> None:
    with pytest.raises(ValueError, match="direction"):
        resolve_tick_exit(
            _make_book(),
            pd.Timestamp("2025-01-06 16:30:00", tz="UTC"),
            direction=0,
            sl=95.0,
            tp=None,
            rng=np.random.default_rng(1),
        )


def test_tick_exit_treats_one_ulp_as_the_same_protective_price():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    level = 20670.15 + 1.2
    equal_decimal_quote = float(np.nextafter(level, -np.inf))
    book = TickBook(
        np.array([(start + pd.Timedelta(seconds=1)).value], dtype=np.int64),
        np.array([equal_decimal_quote - 0.2]),
        np.array([equal_decimal_quote]),
    )

    result = resolve_tick_exit(
        book,
        start,
        direction=-1,
        sl=level,
        tp=None,
        rng=np.random.default_rng(7),
        max_latency_ns_exclusive=0,
    )

    assert equal_decimal_quote == 20671.35
    assert result is not None
    assert result.kind == "sl"

    two_ulps_below_level = float(np.nextafter(equal_decimal_quote, -np.inf))
    untriggered_book = TickBook(
        np.array([(start + pd.Timedelta(seconds=1)).value], dtype=np.int64),
        np.array([two_ulps_below_level - 0.2]),
        np.array([two_ulps_below_level]),
    )
    assert (
        resolve_tick_exit(
            untriggered_book,
            start,
            direction=-1,
            sl=level,
            tp=None,
            rng=np.random.default_rng(7),
            max_latency_ns_exclusive=0,
        )
        is None
    )


def test_tick_exit_respects_multi_minute_bar_window():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    trigger = start + pd.Timedelta(minutes=3)
    book = TickBook(
        np.array([trigger.value], dtype=np.int64),
        np.array([94.0]),
        np.array([94.5]),
    )

    result = resolve_tick_exit(
        book,
        start,
        direction=1,
        sl=95.0,
        tp=None,
        rng=np.random.default_rng(7),
        bar_minutes=5,
        max_latency_ns_exclusive=0,
    )

    assert result is not None
    assert result.kind == "sl"
    assert result.trigger_time == trigger
    assert result.quote.tick_time == trigger
    assert result.quote.bid == 94.0


def test_randomized_tick_exit_fills_at_trigger_tick_when_no_later_quote():
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    trigger = start + pd.Timedelta(seconds=5)
    book = TickBook(
        np.array([trigger.value], dtype=np.int64),
        np.array([94.0]),
        np.array([94.5]),
    )

    result = resolve_tick_exit(
        book,
        start,
        direction=1,
        sl=95.0,
        tp=None,
        rng=np.random.default_rng(1729),
        max_quote_wait_ns=1,
    )

    assert result is not None
    assert result.kind == "sl"
    assert result.quote.tick_time == trigger
    assert result.quote.bid == 94.0


def test_ffill_inplace_fills_internal_nans():
    arr = np.array([1.0, np.nan, np.nan, 2.0, np.nan], dtype=np.float32)
    _ffill_inplace(arr)
    np.testing.assert_allclose(arr, [1.0, 1.0, 1.0, 2.0, 2.0])


def test_ffill_inplace_leading_nan_stays_nan():
    arr = np.array([np.nan, np.nan, 3.0], dtype=np.float32)
    _ffill_inplace(arr)
    assert np.isnan(arr[0]) and np.isnan(arr[1])
    assert arr[2] == pytest.approx(3.0)


def _write_tick_csv(path: Path, rows: list[tuple[str, str, float, float]]) -> None:
    """Write a synthetic MT5 tick CSV. ``time`` must include milliseconds
    (HH:MM:SS.fff), matching the real MT5 export format.
    """
    lines = ["<DATE>\t<TIME>\t<BID>\t<ASK>\t<LAST>\t<VOLUME>\t<FLAGS>"]
    for date, time, bid, ask in rows:
        lines.append(f"{date}\t{time}\t{bid}\t{ask}\t0\t0\t0")
    path.write_text("\n".join(lines) + "\n")


def test_build_tick_book_quantizes_executable_bid_ask(tmp_path: Path) -> None:
    csv_path = tmp_path / "grid_ticks.csv"
    _write_tick_csv(
        csv_path,
        [("2025.01.06", "16:30:00.000", 25633.68, 25633.99)],
    )

    book = build_tick_book(
        csv_path,
        session_start=None,
        session_end=None,
        chunksize=1,
        price_grid_increment=0.25,
    )

    quote = book.quote_at(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3"))
    assert quote == pytest.approx((25633.75, 25634.0))


def test_build_tick_book_preserves_price_grid_equality_for_protective_levels(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "protective_level_grid_ticks.csv"
    _write_tick_csv(
        csv_path,
        [("2025.01.06", "16:30:00.000", 21460.15, 21460.95)],
    )

    book = build_tick_book(
        csv_path,
        session_start=None,
        session_end=None,
        chunksize=1,
    )

    quote = book.quote_at(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3"))
    assert quote is not None
    assert quote[0] == 21460.15
    assert quote[0] <= 21460.15


def test_tick_cache_identity_prevents_grid_quotes_from_leaking_to_raw_mode(tmp_path: Path) -> None:
    csv_path = tmp_path / "grid_identity_ticks.csv"
    _write_tick_csv(
        csv_path,
        [("2025.01.06", "16:30:00.000", 25633.68, 25633.99)],
    )
    cache_path = tmp_path / "tick_cache.parquet"

    quantized = build_tick_book(
        csv_path,
        cache_path=cache_path,
        price_grid_increment=0.25,
    )
    raw = build_tick_book(csv_path, cache_path=cache_path)

    quantized_quote = quantized.quote_at(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3"))
    raw_quote = raw.quote_at(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3"))
    assert quantized_quote == pytest.approx((25633.75, 25634.0))
    assert raw_quote == pytest.approx((25633.68, 25633.99))


def test_tick_cache_identity_tracks_source_timezone_and_session_filter(tmp_path: Path) -> None:
    csv_path = tmp_path / "semantic_identity_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "16:00:00.000", 100.0, 100.6),
            ("2025.01.06", "17:00:00.000", 101.0, 101.6),
        ],
    )
    cache_path = tmp_path / "tick_cache.parquet"

    filtered_local = build_tick_book(
        csv_path,
        tz="Etc/GMT-3",
        session_start="16:30",
        session_end="23:00",
        cache_path=cache_path,
    )
    assert len(filtered_local) == 1

    filtered_utc = build_tick_book(
        csv_path,
        tz="UTC",
        session_start="16:30",
        session_end="23:00",
        cache_path=cache_path,
    )
    assert len(filtered_utc) == 1
    assert filtered_utc._ts[0] - filtered_local._ts[0] == 3 * 60 * 60 * 1_000_000_000

    unfiltered = build_tick_book(csv_path, tz="UTC", cache_path=cache_path)
    assert len(unfiltered) == 2

    with csv_path.open("a", encoding="utf-8") as stream:
        stream.write("2025.01.06\t18:00:00.000\t102\t102.6\t0\t0\t0\n")
    changed_source = build_tick_book(csv_path, tz="UTC", cache_path=cache_path)
    assert len(changed_source) == 3
    assert changed_source.quote_at(pd.Timestamp("2025-01-06 18:00:00", tz="UTC")) == pytest.approx(
        (102.0, 102.6)
    )


def test_tick_book_honors_helsinki_source_clock_and_cache_identity(tmp_path: Path) -> None:
    csv_path = tmp_path / "helsinki_clock_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "16:30:00.000", 100.0, 100.6),
            ("2025.01.06", "23:30:00.000", 100.5, 101.1),
            ("2025.07.07", "16:30:00.000", 101.0, 101.6),
        ],
    )
    cache_path = tmp_path / "tick_cache.parquet"

    helsinki = build_tick_book(
        csv_path,
        tz="Etc/GMT-3",
        source_clock_model="europe_helsinki",
        cache_path=cache_path,
    )
    fixed_carrier = build_tick_book(csv_path, tz="Etc/GMT-3", cache_path=cache_path)

    expected_helsinki = pd.DatetimeIndex(
        ["2025-01-06 16:30", "2025-01-06 23:30", "2025-07-07 16:30"],
        tz="Europe/Helsinki",
    ).tz_convert("UTC")
    expected_fixed = pd.DatetimeIndex(
        ["2025-01-06 16:30", "2025-01-06 23:30", "2025-07-07 16:30"],
        tz="Etc/GMT-3",
    ).tz_convert("UTC")
    expected_helsinki_ns = expected_helsinki.to_numpy(dtype="datetime64[ns]").view(np.int64)
    expected_fixed_ns = expected_fixed.to_numpy(dtype="datetime64[ns]").view(np.int64)
    assert np.array_equal(helsinki._ts, expected_helsinki_ns)
    assert np.array_equal(fixed_carrier._ts, expected_fixed_ns)

    aware_bounds = build_tick_book(
        csv_path,
        tz="Etc/GMT-3",
        source_clock_model="europe_helsinki",
        start_inclusive="2025-01-06",
        end_exclusive=pd.Timestamp("2025-01-06 21:30:00", tz="UTC"),
    )
    assert np.array_equal(aware_bounds._ts, expected_helsinki_ns[:1])

    winter_day = build_tick_book(
        csv_path,
        tz="Etc/GMT-3",
        source_clock_model="europe_helsinki",
        end_inclusive="2025-01-06",
    )
    assert np.array_equal(winter_day._ts, expected_helsinki_ns[:2])


def test_build_tick_books_uses_grid_specific_cache_and_quotes(tmp_path: Path) -> None:
    symbol = "US100.cash"
    csv_path = tmp_path / f"{symbol}.csv"
    _write_tick_csv(
        csv_path,
        [("2025.01.06", "16:30:00.000", 25633.68, 25633.99)],
    )
    cache_dir = tmp_path / "cache"
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(cache_dir),
                "tick_files": {symbol: csv_path.name},
                "symbols": [symbol],
                "tz": "Etc/GMT-3",
                "timestamp_clock": "europe_helsinki",
                "price_discretization": {
                    "enabled": True,
                    "increment": 0.25,
                    "rounding": "nearest_half_away_from_zero",
                },
            },
        }
    )

    books = build_tick_books(cfg)

    assert (cache_dir / tick_cache_filename(symbol, 0.25, TICK_CACHE_VERSION)).is_file()
    book = books[symbol]
    assert book is not None
    quote = book.quote_at(pd.Timestamp("2025-01-06T14:30:00Z"))
    assert quote == pytest.approx((25633.75, 25634.0))


def test_build_tick_books_selects_registered_windows_from_one_source(tmp_path: Path) -> None:
    symbol = "US100.cash"
    csv_path = tmp_path / f"{symbol}.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
            ("2026.01.01", "00:00:00.000", 200.0, 200.6),
            ("2026.01.02", "00:00:00.000", 300.0, 300.6),
        ],
    )
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "cache_dir": str(tmp_path / "cache"),
                "symbols": [symbol],
                "tz": "Etc/GMT-3",
                "timestamp_clock": "europe_helsinki",
                "datasets": {
                    "training": {
                        "raw_dir": str(tmp_path),
                        "tick_files": {symbol: csv_path.name},
                        "start_date": "2025-12-31",
                        "end_date": "2025-12-31",
                    },
                    "testing": {
                        "raw_dir": str(tmp_path),
                        "tick_files": {symbol: csv_path.name},
                        "start_date": "2026-01-01",
                        "end_date": "2026-01-01",
                    },
                },
            },
        }
    )

    books = build_tick_books(cfg)

    book = books[symbol]
    assert book is not None
    assert len(book) == 2
    assert book.quote_at(pd.Timestamp("2025-12-31T21:59:59Z")) == pytest.approx((100.0, 100.6))
    assert book.quote_at(pd.Timestamp("2025-12-31T22:00:00Z")) == pytest.approx((200.0, 200.6))
    assert book.quote_at(pd.Timestamp("2026-01-01T22:00:00Z")) is None
    for dataset, start, end in (
        ("training", "2025-12-31", "2025-12-31"),
        ("testing", "2026-01-01", "2026-01-01"),
    ):
        cache_path = (
            tmp_path / "cache" / dataset / tick_cache_filename(symbol, None, TICK_CACHE_VERSION)
        )
        identity = json.loads(Path(f"{cache_path}.manifest.json").read_text(encoding="utf-8"))[
            "identity"
        ]["inputs"]
        assert identity["start_inclusive"] == start
        assert identity["end_inclusive"] == end


def test_build_tick_books_skips_missing_partition_and_keeps_available_ticks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    symbol = "US100.cash"
    present_path = tmp_path / "testing_ticks.csv"
    _write_tick_csv(present_path, [("2026.01.01", "00:00:00.000", 200.0, 200.6)])
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "cache_dir": str(tmp_path / "cache"),
                "symbols": [symbol],
                "tz": "UTC",
                "datasets": {
                    "training": {
                        "raw_dir": str(tmp_path / "missing"),
                        "tick_files": {symbol: "training_ticks.csv"},
                    },
                    "testing": {
                        "raw_dir": str(tmp_path),
                        "tick_files": {symbol: present_path.name},
                    },
                },
            },
        }
    )

    book = build_tick_books(cfg)[symbol]

    assert book is not None
    assert len(book) == 1
    assert book.quote_at(pd.Timestamp("2026-01-01T00:00:00Z")) == pytest.approx((200.0, 200.6))
    assert "Tick file not found" in caplog.text


def test_build_tick_books_uses_bar_fallback_for_empty_tick_source(tmp_path: Path) -> None:
    symbol = "US100.cash"
    empty_source = tmp_path / "empty_ticks.csv"
    empty_source.write_text(
        "<DATE>\t<TIME>\t<BID>\t<ASK>\t<LAST>\t<VOLUME>\n",
        encoding="utf-8",
    )
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {symbol: empty_source.name},
                "symbols": [symbol],
                "tz": "UTC",
            },
        }
    )

    assert build_tick_books(config) == {symbol: None}


def test_build_tick_book_combines_date_and_session_filters(tmp_path: Path) -> None:
    csv_path = tmp_path / "session_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2026.01.01", "16:29:59.000", 99.0, 99.6),
            ("2026.01.01", "16:30:00.000", 100.0, 100.6),
            ("2026.01.01", "17:00:01.000", 101.0, 101.6),
        ],
    )

    book = build_tick_book(
        csv_path,
        tz="UTC",
        session_start="16:30",
        session_end="17:00",
        start_inclusive="2026-01-01",
        end_exclusive=pd.Timestamp("2026-01-02", tz="UTC"),
        chunksize=1,
    )

    assert len(book) == 1
    assert book.quote_at(pd.Timestamp("2026-01-01T16:30:00Z")) == pytest.approx((100.0, 100.6))


def test_build_tick_books_development_cutoff_excludes_later_quotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    symbol = "US100.cash"
    csv_path = tmp_path / f"{symbol}.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
            ("2025.12.31", "23:59:59.999", 100.5, 101.1),
            ("2026.01.01", "00:00:00.000", 900_001.0, 900_001.6),
        ],
    )
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {symbol: csv_path.name},
                "symbols": [symbol],
                "tz": "UTC",
            },
        }
    )

    def reject_full_source_hash(_path: Path) -> str:
        raise AssertionError("development-only tick loading must not hash report-only rows")

    monkeypatch.setattr("market_data.loading.ticks.file_sha256", reject_full_source_hash)
    monkeypatch.setattr(
        "market_data.loading.ticks.load_tick_cache",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("development-only loading must bypass full-span tick caches")
        ),
    )
    book = build_tick_books(cfg, end_inclusive="2025-12-31")[symbol]

    assert book is not None
    assert len(book) == 2
    assert book.quote_at(pd.Timestamp("2025-12-31T23:59:59.999Z")) == pytest.approx((100.5, 101.1))
    assert book.quote_at(pd.Timestamp("2026-01-01", tz="UTC")) is None
    assert not (tmp_path / "cache").exists()
    first_hash = book.content_sha256()

    _write_tick_csv(
        csv_path,
        [
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
            ("2025.12.31", "23:59:59.999", 100.5, 101.1),
            ("2026.01.01", "00:00:00.000", 900_999.0, 901_000.0),
        ],
    )
    changed_book = build_tick_books(cfg, end_inclusive="2025-12-31")[symbol]

    assert changed_book is not None
    assert changed_book.content_sha256() == first_hash


def test_tick_chunk_parser_yields_only_development_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "bounded_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
            ("2026.01.01", "00:00:00.000", 900_001.0, 900_001.6),
        ],
    )

    chunks = list(
        iter_ticks_chunks(csv_path, chunksize=1, end_exclusive=pd.Timestamp("2026-01-01", tz="UTC"))
    )

    assert len(chunks) == 1
    assert chunks[0]["bid"].tolist() == [100.0]


def test_build_tick_books_cutoff_skips_future_registered_window(tmp_path: Path) -> None:
    symbol = "US100.cash"
    csv_path = tmp_path / f"{symbol}.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
            ("2026.01.01", "00:00:00.000", 200.0, 200.6),
        ],
    )
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "cache_dir": str(tmp_path / "cache"),
                "symbols": [symbol],
                "tz": "UTC",
                "datasets": {
                    "training": {
                        "raw_dir": str(tmp_path),
                        "tick_files": {symbol: csv_path.name},
                        "start_date": "2025-12-31",
                        "end_date": "2025-12-31",
                    },
                    "testing": {
                        "raw_dir": str(tmp_path),
                        "tick_files": {symbol: csv_path.name},
                        "start_date": "2026-01-01",
                        "end_date": "2026-01-01",
                    },
                },
            },
        }
    )

    book = build_tick_books(cfg, end_inclusive="2025-12-31")[symbol]

    assert book is not None
    assert len(book) == 1
    assert book.quote_at(pd.Timestamp("2025-12-31T23:59:59Z")) == pytest.approx((100.0, 100.6))
    assert book.quote_at(pd.Timestamp("2026-01-01T00:00:00Z")) is None


def test_tick_chunk_parser_continues_until_start_date_across_chunks(tmp_path: Path) -> None:
    csv_path = tmp_path / "start_bounded_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
            ("2026.01.01", "00:00:00.000", 101.0, 101.6),
        ],
    )

    chunks = list(
        iter_ticks_chunks(
            csv_path,
            chunksize=1,
            start_inclusive=pd.Timestamp("2026-01-01"),
        )
    )

    assert [row for chunk in chunks for row in chunk["bid"].tolist()] == [101.0]


def test_tick_chunk_parser_normalizes_timezone_aware_half_open_bounds(tmp_path: Path) -> None:
    csv_path = tmp_path / "aware_bounds_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
            ("2026.01.01", "00:00:00.000", 101.0, 101.6),
            ("2026.01.01", "00:00:01.000", 102.0, 102.6),
        ],
    )

    chunks = list(
        iter_ticks_chunks(
            csv_path,
            chunksize=1,
            start_inclusive=pd.Timestamp("2026-01-01T00:00:00Z"),
            end_exclusive=pd.Timestamp("2026-01-01T00:00:01Z"),
        )
    )

    assert [value for chunk in chunks for value in chunk["bid"].tolist()] == [101.0]


def test_build_tick_books_development_cutoff_before_first_quote_is_empty(tmp_path: Path) -> None:
    symbol = "US100.cash"
    csv_path = tmp_path / f"{symbol}.csv"
    _write_tick_csv(csv_path, [("2026.01.01", "00:00:00.000", 100.0, 100.6)])
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {symbol: csv_path.name},
                "symbols": [symbol],
                "tz": "UTC",
            },
        }
    )

    book = build_tick_books(cfg, end_inclusive="2025-12-31")[symbol]

    assert book is not None
    assert len(book) == 0


def test_build_tick_book_development_cutoff_rejects_unordered_source(tmp_path: Path) -> None:
    csv_path = tmp_path / "unordered_ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2026.01.01", "00:00:00.000", 900_001.0, 900_001.6),
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
        ],
    )

    with pytest.raises(ValueError, match="chronologically ordered"):
        build_tick_book(csv_path, end_inclusive="2025-12-31")


def test_build_tick_books_development_cutoff_rejects_unordered_source(tmp_path: Path) -> None:
    symbol = "US100.cash"
    csv_path = tmp_path / f"{symbol}.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2026.01.01", "00:00:00.000", 900_001.0, 900_001.6),
            ("2025.12.31", "23:59:59.000", 100.0, 100.6),
        ],
    )
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {symbol: csv_path.name},
                "symbols": [symbol],
                "tz": "UTC",
            },
        }
    )

    with pytest.raises(ValueError, match="chronologically ordered"):
        build_tick_books(cfg, end_inclusive="2025-12-31")


def test_build_tick_books_development_cutoff_keeps_missing_optional_file_fallback(
    tmp_path: Path,
) -> None:
    symbol = "US100.cash"
    cfg = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {},
                "symbols": [symbol],
                "tz": "UTC",
            },
        }
    )

    assert build_tick_books(cfg, end_inclusive="2025-12-31")[symbol] is None


def test_build_tick_books_bypasses_legacy_tick_cache(tmp_path: Path):
    symbol = "US100.cash"
    csv_path = tmp_path / "ticks.csv"
    _write_tick_csv(csv_path, [("2025.01.06", "16:30:00.000", 100.0, 100.6)])
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    legacy_cache = cache_dir / f"{symbol}_ticks_v2-full-day.parquet"
    pd.DataFrame(
        {
            "ts_ns": [pd.Timestamp("2025-01-06 13:30:00", tz="UTC").value],
            "bid": [np.inf],
            "ask": [100.6],
        }
    ).to_parquet(legacy_cache, index=False)
    legacy_cache_contents = legacy_cache.read_bytes()
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(cache_dir),
                "tick_files": {symbol: csv_path.name},
                "symbols": [symbol],
                "tz": "Etc/GMT-3",
            },
        }
    )

    books = build_tick_books(config)

    book = books[symbol]
    assert book is not None
    quote = book.quote_at(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3"))
    assert quote is not None
    assert quote[0] == pytest.approx(100.0)
    assert quote[1] == pytest.approx(100.6)
    assert legacy_cache.is_file()
    assert legacy_cache.read_bytes() == legacy_cache_contents
    assert (cache_dir / f"{symbol}_ticks_{TICK_CACHE_VERSION}.parquet").is_file()


def test_build_tick_books_can_load_only_requested_symbols(tmp_path: Path) -> None:
    primary, secondary = "US100.cash", "US500.cash"
    primary_path = tmp_path / f"{primary}.csv"
    secondary_path = tmp_path / f"{secondary}.csv"
    _write_tick_csv(primary_path, [("2025.01.06", "16:30:00.000", 100.0, 100.6)])
    _write_tick_csv(secondary_path, [("2025.01.06", "16:30:00.000", 200.0, 200.6)])
    cache_dir = tmp_path / "cache"
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(cache_dir),
                "tick_files": {primary: primary_path.name, secondary: secondary_path.name},
                "symbols": [primary, secondary],
                "tz": "Etc/GMT-3",
            },
        }
    )

    books = build_tick_books(config, symbols=[primary])

    assert set(books) == {primary}
    assert books[primary] is not None
    assert (cache_dir / f"{primary}_ticks_{TICK_CACHE_VERSION}.parquet").is_file()
    assert not (cache_dir / f"{secondary}_ticks_{TICK_CACHE_VERSION}.parquet").exists()


def test_build_tick_books_rejects_unconfigured_symbol(tmp_path: Path) -> None:
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {},
                "symbols": ["US100.cash"],
                "tz": "Etc/GMT-3",
            },
        }
    )

    with pytest.raises(ValueError, match="not configured"):
        build_tick_books(config, symbols=["US500.cash"])


def test_build_tick_books_returns_none_when_tick_execution_is_disabled(tmp_path: Path) -> None:
    symbol = "US100.cash"
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": False},
            "data": {"symbols": [symbol], "cache_dir": str(tmp_path / "cache")},
        }
    )

    assert build_tick_books(config) == {symbol: None}
    assert not (tmp_path / "cache").exists()


def test_build_tick_books_rejects_overlapping_configured_partitions(tmp_path: Path) -> None:
    symbol = "US100.cash"
    csv_path = tmp_path / "ticks.csv"
    _write_tick_csv(csv_path, [("2025.01.06", "16:30:00.000", 100.0, 100.5)])
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "symbols": [symbol],
                "cache_dir": str(tmp_path / "cache"),
                "tz": "UTC",
                "datasets": {
                    "first": {"raw_dir": str(tmp_path), "tick_files": {symbol: csv_path.name}},
                    "second": {"raw_dir": str(tmp_path), "tick_files": {symbol: csv_path.name}},
                },
            },
        }
    )

    with pytest.raises(ValueError, match="partitions overlap or are out of order"):
        build_tick_books(config)


def test_build_tick_books_reports_missing_requested_dataset(tmp_path: Path) -> None:
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "symbols": ["US100.cash"],
                "cache_dir": str(tmp_path / "cache"),
                "tz": "UTC",
                "datasets": {"training": {"raw_dir": str(tmp_path), "tick_files": {}}},
            },
        }
    )

    with pytest.raises(ValueError, match="datasets are not configured"):
        build_tick_books(config, datasets=["testing"])


def test_build_tick_books_rejects_named_dataset_without_dataset_configuration(
    tmp_path: Path,
) -> None:
    config = OmegaConf.create(
        {
            "costs": {"use_tick_execution": True},
            "data": {
                "symbols": ["US100.cash"],
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {},
                "tz": "UTC",
            },
        }
    )

    with pytest.raises(ValueError, match="only the 'all' dataset is configured"):
        build_tick_books(config, datasets=["training"])


def test_build_tick_books_defaults_to_bar_fallback_when_optional_tick_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    symbol = "US100.cash"
    tick_path = tmp_path / "ticks.csv"
    tick_path.write_text("placeholder", encoding="utf-8")
    config = OmegaConf.create(
        {
            "data": {
                "raw_dir": str(tmp_path),
                "cache_dir": str(tmp_path / "cache"),
                "tick_files": {symbol: tick_path.name},
                "symbols": [symbol],
                "tz": "UTC",
            }
        }
    )

    def reject_corrupt_optional_source(**_kwargs: object) -> None:
        raise ValueError("corrupt optional tick source")

    monkeypatch.setattr(tick_book_pipeline, "build_tick_book", reject_corrupt_optional_source)

    assert build_tick_books(config) == {symbol: None}


def test_activity_prefers_nonzero_tick_count_and_skips_dead_volume_columns() -> None:
    frame = pd.DataFrame(
        {
            "tick_count": [1, 3, 4],
            "tickvol": [7, 8, 9],
            "volume": [0, 0, 0],
            "vol": [np.nan, "invalid", np.nan],
        }
    )

    activity = activity_series(frame)
    attached = attach_activity(frame)

    assert activity is not None
    assert activity.tolist() == [1.0, 3.0, 4.0]
    assert attached["activity"].tolist() == [1.0, 3.0, 4.0]
    assert frame.columns.tolist() == ["tick_count", "tickvol", "volume", "vol"]


def test_activity_is_absent_when_all_candidate_columns_are_dead() -> None:
    frame = pd.DataFrame({"tick_count": [0, 0], "tickvol": [np.nan, np.nan], "volume": [0, 0]})

    assert activity_series(frame) is None
    assert "activity" not in attach_activity(frame).columns


def test_load_tick_index_localizes_source_wall_clock_and_counts_bar_ticks(tmp_path: Path) -> None:
    path = tmp_path / "ticks.csv"
    _write_tick_csv(path, [("2025.01.06", "16:30:00.000", 100.0, 100.5)])

    tick_index = load_tick_index(path, tz="Etc/GMT-3")
    bars_index = pd.date_range("2025-01-06 16:30", periods=2, freq="min", tz="Etc/GMT-3")
    counts = tick_counts_from_index(bars_index, tick_index)

    assert tick_index[0] == pd.Timestamp("2025-01-06 16:30", tz="Etc/GMT-3")
    assert counts.tolist() == [1.0, 0.0]


def test_build_tick_book_chunked_matches_expected(tmp_path: Path):
    """Small synthetic CSV, forced to a 2-row chunksize to exercise the
    cross-chunk forward-fill / session-filter boundary logic.
    """
    csv_path = tmp_path / "ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "10:00:00.000", 1.0, 1.1),  # outside session -> dropped
            ("2025.01.06", "16:30:00.618", 100.0, 100.6),
            ("2025.01.06", "16:30:05.020", np.nan, 101.1),  # bid missing -> ffill from prev row
            ("2025.01.06", "16:30:10.500", 101.0, 101.6),
            ("2025.01.06", "23:30:00.000", 200.0, 200.6),  # outside session -> dropped
        ],
    )

    book = build_tick_book(
        csv_path,
        tz="Etc/GMT-3",
        session_start="16:30",
        session_end="23:00",
        cache_path=None,
        chunksize=2,  # forces multiple small chunks
    )

    assert len(book) == 3
    ts = pd.Timestamp("2025-01-06 16:30:05", tz="Etc/GMT-3")
    quote = book.quote_at(ts)
    assert quote is not None
    bid, ask = quote
    assert bid == pytest.approx(100.0)  # forward-filled across the chunk boundary
    assert ask == pytest.approx(101.1)


def test_build_tick_book_filters_nonfinite_nonpositive_and_crossed_quotes(tmp_path: Path):
    csv_path = tmp_path / "invalid_quotes.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "16:30:00.000", 100.0, 100.6),
            ("2025.01.06", "16:30:01.000", float("inf"), 101.2),
            ("2025.01.06", "16:30:02.000", 102.0, float("inf")),
            ("2025.01.06", "16:30:03.000", 102.0, 102.5),
            ("2025.01.06", "16:30:04.000", 0.0, 0.0),
            ("2025.01.06", "16:30:05.000", 104.0, 103.0),
            ("2025.01.06", "16:30:06.000", np.nan, 104.5),
        ],
    )

    book = build_tick_book(csv_path, tz="Etc/GMT-3", chunksize=3)
    quotes = list(book.bar_quotes(pd.Timestamp("2025-01-06 16:30:00", tz="Etc/GMT-3")))

    assert len(quotes) == 5
    assert all(np.isfinite(bid) and np.isfinite(ask) and 0 < bid <= ask for _, bid, ask in quotes)
    assert quotes[1][1:] == pytest.approx((100.0, 101.2))
    assert quotes[-1][1:] == pytest.approx((104.0, 104.5))


def test_build_tick_book_diagnostics_count_raw_carried_and_dropped_rows(tmp_path: Path):
    csv_path = tmp_path / "carry_diagnostics.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "16:30:00.000", 10.0, 10.5),
            ("2025.01.06", "16:30:01.000", np.nan, 10.6),
            ("2025.01.06", "16:30:02.000", 10.2, np.nan),
            ("2025.01.06", "16:30:03.000", np.nan, np.nan),
            ("2025.01.06", "16:30:04.000", 12.0, 11.0),
            ("2025.01.06", "16:30:05.000", np.nan, 12.5),
        ],
    )
    diagnostics = TickBookBuildDiagnostics()

    book = build_tick_book(
        csv_path,
        cache_path=None,
        chunksize=2,
        diagnostics=diagnostics,
    )

    assert len(book) == diagnostics.rows_retained_after_carry == 5
    assert diagnostics.source_rows_read == 6
    assert diagnostics.rows_after_session_filter == 6
    assert diagnostics.raw_valid_two_sided_quotes == 1
    assert diagnostics.raw_rows_with_missing_or_nonpositive_side == 4
    assert diagnostics.raw_rows_with_crossed_sides == 1
    assert diagnostics.rows_with_bid_carried_into_valid_quote == 3
    assert diagnostics.rows_with_ask_carried_into_valid_quote == 2
    assert diagnostics.rows_with_any_side_carried_into_valid_quote == 4
    assert diagnostics.rows_dropped_for_unavailable_side_after_carry == 0
    assert diagnostics.rows_dropped_for_crossed_pair_after_carry == 1


def test_ticks_available_outside_ny(tmp_path: Path):
    csv_path = tmp_path / "ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "10:00:00.000", 1.0, 1.1),
            ("2025.01.06", "16:30:00.000", 100.0, 100.6),
        ],
    )
    book = build_tick_book(
        csv_path,
        tz="Etc/GMT-3",
        session_start=None,
        session_end=None,
        cache_path=None,
        chunksize=10,
    )
    assert len(book) == 2
    q = book.quote_at(pd.Timestamp("2025-01-06 10:00:00", tz="Etc/GMT-3"))
    assert q is not None
    assert q[0] == pytest.approx(1.0)


def test_build_tick_book_uses_and_writes_cache(tmp_path: Path):
    csv_path = tmp_path / "ticks.csv"
    _write_tick_csv(
        csv_path,
        [
            ("2025.01.06", "16:30:00.000", 100.0, 100.6),
            ("2025.01.06", "16:30:05.000", 100.5, 101.1),
        ],
    )
    cache_path = tmp_path / "ticks.parquet"

    book1 = build_tick_book(csv_path, cache_path=cache_path, chunksize=1)
    assert cache_path.exists()
    assert len(book1) == 2

    book2 = build_tick_book(csv_path, cache_path=cache_path, chunksize=1)
    assert len(book2) == len(book1)


def test_tick_cache_writer_rejects_empty_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "empty_ticks.parquet"
    empty = pd.DataFrame(
        {
            "ts_ns": pd.Series(dtype="int64"),
            "bid": pd.Series(dtype="float64"),
            "ask": pd.Series(dtype="float64"),
        }
    )

    with pytest.raises(ValueError, match="empty tick cache"):
        write_tick_cache(cache_path, empty, {"cache_id": "empty"})

    assert not cache_path.exists()


def test_tick_cache_requires_complete_manifest_and_quote_columns(tmp_path: Path) -> None:
    cache_path = tmp_path / "ticks.parquet"

    assert not tick_cache_is_complete(cache_path)
    with pytest.raises(ValueError, match="missing columns"):
        write_tick_cache(cache_path, pd.DataFrame({"bid": [100.0]}), {"cache_id": "x"})


def test_nearest_exit_tick_quote_picks_window_tick_closest_to_level() -> None:
    start = pd.Timestamp("2026-01-05T10:00:00Z")
    times = np.array([(start + pd.Timedelta(seconds=s)).value for s in (5, 20, 40)], dtype=np.int64)
    book = TickBook(times, np.array([99.4, 99.8, 99.6]), np.array([99.5, 99.9, 99.7]))
    # Long exit uses bid; closest to 99.6 is the tick at 40s (bid 99.6).
    assert nearest_exit_tick_quote(book, start, 1, 99.6, bar_minutes=1) == (99.6, 99.7)


def test_nearest_exit_tick_quote_empty_window_uses_nearest_tick_in_time() -> None:
    start = pd.Timestamp("2026-01-05T10:00:00Z")
    before = (start - pd.Timedelta(seconds=30)).value
    after = (start + pd.Timedelta(minutes=2)).value
    book = TickBook(
        np.array([before, after], dtype=np.int64),
        np.array([100.0, 101.0]),
        np.array([100.1, 101.1]),
    )
    # Window [10:00, 10:01) is empty; the tick 30s before is nearer than the one 1m after the window.
    assert nearest_exit_tick_quote(book, start, 1, 99.0, bar_minutes=1) == (100.0, 100.1)
    # An entry time after the earlier tick excludes it, leaving the later tick.
    entry = start - pd.Timedelta(seconds=5)
    assert nearest_exit_tick_quote(book, start, 1, 99.0, bar_minutes=1, earliest_time=entry) == (
        101.0,
        101.1,
    )


def test_nearest_exit_tick_quote_empty_book_returns_none() -> None:
    book = TickBook(np.array([], dtype=np.int64), np.array([]), np.array([]))
    assert (
        nearest_exit_tick_quote(
            book, pd.Timestamp("2026-01-05T10:00:00Z"), -1, 100.0, bar_minutes=1
        )
        is None
    )


def test_nearest_exit_tick_quote_gap_cap_rejects_far_tick() -> None:
    start = pd.Timestamp("2026-01-05T10:00:00Z")
    far = (start + pd.Timedelta(minutes=5)).value
    book = TickBook(np.array([far], dtype=np.int64), np.array([101.0]), np.array([101.1]))
    # The only tick is 4 minutes after the window, beyond a 60 s cap.
    assert (
        nearest_exit_tick_quote(book, start, 1, 99.0, bar_minutes=1, max_gap_ns=60_000_000_000)
        is None
    )
    # Without a cap the same tick is used.
    assert nearest_exit_tick_quote(book, start, 1, 99.0, bar_minutes=1) == (101.0, 101.1)


def test_nearest_exit_tick_quote_rejects_invalid_direction() -> None:
    with pytest.raises(ValueError, match="direction"):
        nearest_exit_tick_quote(
            _make_book(),
            pd.Timestamp("2025-01-06 16:30:00", tz="UTC"),
            0,
            100.0,
            bar_minutes=1,
        )


def test_nearest_exit_tick_quote_with_time_uses_first_tick_after_trigger_window() -> None:
    start = pd.Timestamp("2026-01-05T10:00:00Z")
    after_ns = (start + pd.Timedelta(seconds=75)).value
    times = np.array(
        [(start + pd.Timedelta(seconds=s)).value for s in (5, 20, 40)] + [after_ns], dtype=np.int64
    )
    book = TickBook(
        times,
        np.array([99.4, 99.8, 99.6, 101.0]),
        np.array([99.5, 99.9, 99.7, 101.1]),
    )
    assert nearest_exit_tick_quote_with_time(book, start, 1, 99.6, bar_minutes=1) == (
        101.0,
        101.1,
        pd.Timestamp(after_ns, unit="ns", tz="UTC"),
    )


def test_nearest_exit_tick_quote_with_time_empty_window_and_cap() -> None:
    start = pd.Timestamp("2026-01-05T10:00:00Z")
    before = (start - pd.Timedelta(seconds=30)).value
    after = (start + pd.Timedelta(minutes=2)).value
    book = TickBook(
        np.array([before, after], dtype=np.int64),
        np.array([100.0, 101.0]),
        np.array([100.1, 101.1]),
    )
    assert nearest_exit_tick_quote_with_time(book, start, 1, 99.0, bar_minutes=1) == (
        101.0,
        101.1,
        pd.Timestamp(after, unit="ns", tz="UTC"),
    )
    assert (
        nearest_exit_tick_quote_with_time(
            book, start, 1, 99.0, bar_minutes=1, max_gap_ns=30_000_000_000
        )
        is None
    )
    assert (
        nearest_exit_tick_quote_with_time(
            TickBook(np.array([before], dtype=np.int64), np.array([100.0]), np.array([100.1])),
            start,
            1,
            99.0,
            bar_minutes=1,
        )
        is None
    )


def test_nearest_tick_execution_is_first_tick_after_order_within_cap() -> None:
    order = pd.Timestamp("2026-01-05T10:00:00Z")
    before = (order - pd.Timedelta(seconds=20)).value
    after = (order + pd.Timedelta(seconds=40)).value
    book = TickBook(
        np.array([before, after], dtype=np.int64),
        np.array([100.0, 101.0]),
        np.array([100.1, 101.1]),
    )
    quote = nearest_tick_execution(book, order, max_gap_ns=60_000_000_000)
    assert quote is not None
    # The tick before submission is never eligible for an order.
    assert quote.tick_time == pd.Timestamp(after, unit="ns", tz="UTC")
    assert (quote.bid, quote.ask) == (101.0, 101.1)
    assert quote.latency_ns == 0
    # Beyond the cap there is no fill.
    assert nearest_tick_execution(book, order, max_gap_ns=10_000_000_000) is None


def test_tick_level_crossing_has_one_ulp_tolerance_and_validates_direction() -> None:
    level = 100.0
    one_ulp_below = float(np.nextafter(level, -np.inf))
    one_ulp_above = float(np.nextafter(level, np.inf))

    assert tick_price_reaches_level(one_ulp_below, level, direction=1)
    assert tick_price_reaches_level(one_ulp_above, level, direction=-1)
    assert not tick_price_reaches_level(
        float(np.nextafter(one_ulp_below, -np.inf)), level, direction=1
    )
    with pytest.raises(ValueError, match="direction"):
        tick_price_reaches_level(level, level, direction=0)


def test_tick_execution_rejects_negative_latency_bound() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        resolve_tick_execution(
            _make_book(),
            pd.Timestamp("2025-01-06 16:30:00", tz="UTC"),
            np.random.default_rng(1),
            max_latency_ns_exclusive=-1,
        )


def test_deadline_execution_rejects_negative_latency_bound() -> None:
    deadline = pd.Timestamp("2025-01-06 20:00:00", tz="UTC")
    with pytest.raises(ValueError, match="cannot be negative"):
        resolve_tick_execution_by_deadline(
            _make_book(),
            deadline - pd.Timedelta(minutes=1),
            deadline,
            np.random.default_rng(1),
            max_latency_ns_exclusive=-1,
        )


def test_limit_execution_rejects_negative_latency_and_reversed_expiry() -> None:
    book = _make_book()
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    rng = np.random.default_rng(1)

    with pytest.raises(ValueError, match="cannot be negative"):
        resolve_tick_limit_execution(book, 1, 100.0, start, start, rng, max_latency_ns_exclusive=-1)
    with pytest.raises(ValueError, match="cannot precede"):
        resolve_tick_limit_execution(
            book, 1, 100.0, start, start - pd.Timedelta(nanoseconds=1), rng
        )


def test_tickbook_interval_helpers_use_half_open_bar_windows() -> None:
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    inside = start + pd.Timedelta(seconds=30)
    end = start + pd.Timedelta(minutes=1)
    book = TickBook(
        np.array([inside.value, end.value], dtype=np.int64),
        np.array([100.0, 101.0]),
        np.array([100.5, 101.5]),
    )

    assert book.has_ticks_between(start, end)
    boundary_only = TickBook(
        np.asarray([end.value], dtype=np.int64), np.asarray([101.0]), np.asarray([101.5])
    )
    assert not boundary_only.has_ticks_between(start, end)
    assert boundary_only.has_ticks_between(end, end + pd.Timedelta(minutes=1))
    assert list(book.bar_quote_ns(start)) == [(inside.value, 100.0, 100.5)]
    timestamps, bid, ask = book.bar_arrays(start)
    np.testing.assert_array_equal(timestamps, [inside.value])
    np.testing.assert_array_equal(bid, [100.0])
    np.testing.assert_array_equal(ask, [100.5])
    empty = TickBook(np.array([], dtype=np.int64), np.array([]), np.array([]))
    assert not empty.has_ticks_between(start, end)
    assert list(empty.bar_quote_ns(start)) == []


def test_tickbook_arrays_exposes_owned_source_order_buffers() -> None:
    timestamps = np.array([10, 20], dtype=np.int64)
    bid = np.array([100.0, 101.0])
    ask = np.array([100.5, 101.5])
    book = TickBook(timestamps, bid, ask)

    actual_timestamps, actual_bid, actual_ask = book.arrays()

    np.testing.assert_array_equal(actual_timestamps, timestamps)
    np.testing.assert_array_equal(actual_bid, bid)
    np.testing.assert_array_equal(actual_ask, ask)
    assert np.shares_memory(actual_timestamps, timestamps)
    assert np.shares_memory(actual_bid, bid)
    assert np.shares_memory(actual_ask, ask)


def test_delayed_exit_uses_trigger_then_delayed_observed_quote() -> None:
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    trigger = start + pd.Timedelta(seconds=1)
    fill_quote = trigger + pd.Timedelta(seconds=2)
    book = TickBook(
        np.array([trigger.value, fill_quote.value], dtype=np.int64),
        np.array([94.0, 93.5]),
        np.array([94.5, 94.0]),
    )

    event = book.delayed_exit_event(
        start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(seconds=2)
    )

    assert event == ("sl", fill_quote, 93.5, 94.0)
    assert book.delayed_exit_quote(
        start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(seconds=2)
    ) == ("sl", 93.5, 94.0)
    assert (
        book.delayed_exit_event(start, direction=1, sl=None, tp=None, delay=pd.Timedelta(seconds=2))
        is None
    )
    assert book.execution_quote_event_at(fill_quote + pd.Timedelta(seconds=1)) is None
    assert (
        book.delayed_exit_event(start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(hours=1))
        is None
    )
    assert (
        book.delayed_exit_quote(start, direction=1, sl=95.0, tp=None, delay=pd.Timedelta(hours=1))
        is None
    )
    assert (
        book.delayed_exit_event(start, direction=0, sl=95.0, tp=None, delay=pd.Timedelta(seconds=2))
        is None
    )


def test_delayed_exit_selects_take_profit_trigger_when_no_stop_precedes_it() -> None:
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")
    trigger = start + pd.Timedelta(seconds=2)
    book = TickBook(
        np.array([(start + pd.Timedelta(seconds=1)).value, trigger.value], dtype=np.int64),
        np.array([100.0, 106.0]),
        np.array([100.5, 106.5]),
    )

    event = book.delayed_exit_event(
        start,
        direction=1,
        sl=95.0,
        tp=105.0,
        delay=pd.Timedelta(0),
    )

    assert event == ("tp", trigger, 106.0, 106.5)


def test_tick_execution_coverage_handles_empty_orders_and_rejects_bad_inputs() -> None:
    report = tick_execution_coverage(
        None,
        pd.DatetimeIndex([], tz="UTC"),
        max_latency_ns_exclusive=0,
        max_quote_wait_ms=1,
    )
    assert report == {
        "order_count": 0,
        "covered_count": 0,
        "unavailable_count": 0,
        "coverage_fraction": 1.0,
        "first_unavailable_order_time": None,
        "unavailable_order_times_utc": [],
    }

    with pytest.raises(ValueError, match="max_latency_ns_exclusive"):
        tick_execution_coverage(
            None,
            pd.DatetimeIndex([pd.Timestamp("2025-01-06", tz="UTC")]),
            max_latency_ns_exclusive=30_000_001,
            max_quote_wait_ms=1,
        )
    with pytest.raises(ValueError, match="max_quote_wait_ms"):
        tick_execution_coverage(
            None,
            pd.DatetimeIndex([pd.Timestamp("2025-01-06", tz="UTC")]),
            max_latency_ns_exclusive=0,
            max_quote_wait_ms=0,
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        tick_execution_coverage(
            None,
            pd.DatetimeIndex([pd.Timestamp("2025-01-06")]),
            max_latency_ns_exclusive=0,
            max_quote_wait_ms=1,
        )


def test_ticks_covering_returns_none_for_empty_or_uncovered_inputs() -> None:
    index = pd.DatetimeIndex([pd.Timestamp("2025-01-06", tz="UTC")])
    bars = pd.DataFrame({"close": [100.0]}, index=index)
    outside_book = TickBook(
        np.array([pd.Timestamp("2025-01-07", tz="UTC").value], dtype=np.int64),
        np.array([100.0]),
        np.array([100.5]),
    )

    assert ticks_covering(None, bars) is None
    assert (
        ticks_covering(TickBook(np.array([], dtype=np.int64), np.array([]), np.array([])), bars)
        is None
    )
    assert ticks_covering(_make_book(), bars.iloc[:0]) is None
    assert ticks_covering(outside_book, bars) is None


def test_tick_book_build_diagnostics_require_uncached_source_scan(tmp_path: Path) -> None:
    source = tmp_path / "ticks.csv"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="cache_path=None"):
        build_tick_book(
            source,
            cache_path=tmp_path / "ticks.parquet",
            diagnostics=TickBookBuildDiagnostics(),
        )


def test_first_limit_execution_event_rejects_invalid_side_price_and_time_order() -> None:
    book = _make_book()
    start = pd.Timestamp("2025-01-06 16:30:00", tz="UTC")

    with pytest.raises(ValueError, match=r"direction must be -1 or \+1"):
        book.first_limit_execution_event(0, 100.0, start, start)
    with pytest.raises(ValueError, match="finite and positive"):
        book.first_limit_execution_event(1, float("inf"), start, start)
    with pytest.raises(ValueError, match="timezone-aware"):
        book.first_limit_execution_event(1, 100.0, pd.Timestamp("2025-01-06 16:30:00"), start)
    with pytest.raises(ValueError, match="cannot precede"):
        book.first_limit_execution_event(1, 100.0, start, start - pd.Timedelta(seconds=1))


def test_first_limit_execution_event_uses_inclusive_expiry_and_trade_through() -> None:
    book = _make_book()
    start = pd.Timestamp("2025-01-06 16:30:10", tz="UTC")
    expiry = start

    assert book.first_limit_execution_event(1, 101.6, start, expiry) == (
        expiry,
        101.0,
        101.6,
    )
    assert (
        book.first_limit_execution_event(1, 101.6, start, expiry, require_trade_through=True)
        is None
    )
    assert book.first_limit_execution_event(
        1, 101.7, start, expiry, require_trade_through=True
    ) == (expiry, 101.0, 101.6)


def test_build_tick_book_preserves_timezone_aware_source_start_bound(tmp_path: Path) -> None:
    source = tmp_path / "ticks.csv"
    _write_tick_csv(source, [("2025.01.06", "16:30:00.000", 100.0, 100.5)])
    timezone = "Etc/GMT-3"
    start = pd.Timestamp("2025-01-06 16:30:00", tz=timezone)

    book = build_tick_book(
        source,
        tz=timezone,
        session_start=None,
        session_end=None,
        start_inclusive=start.isoformat(),
        end_exclusive=start + pd.Timedelta(minutes=1),
    )

    assert len(book) == 1
    assert book.quote_at(start) == pytest.approx((100.0, 100.5))


def test_load_bars_accepts_daily_rows_and_applies_timezone_aware_half_open_bounds(
    tmp_path: Path,
) -> None:
    source = tmp_path / "daily.tsv"
    source.write_text(
        "<DATE>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2025.01.01\t100\t102\t99\t101\t10\t0\t0.2\n"
        "2025.01.02\t101\t103\t100\t102\t11\t0\t0.2\n"
        "2025.01.03\t102\t104\t101\t103\t12\t0\t0.2\n",
        encoding="utf-8",
    )

    bars = load_bars(
        source,
        start_inclusive=pd.Timestamp("2025-01-02", tz="UTC"),
        end_exclusive=pd.Timestamp("2025-01-03", tz="UTC"),
    )

    assert bars.index.tolist() == [pd.Timestamp("2025-01-02")]
    assert bars.index.name == "datetime"
    assert bars["close"].tolist() == [102.0]
    assert bars.attrs["source_diagnostics"] == {
        "out_of_order_rows": 0,
        "duplicate_rows": 0,
        "conflicting_duplicate_timestamps": 0,
    }


def test_load_bars_sorts_source_rows_and_reports_conflicting_duplicates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "intraday.tsv"
    source.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2025.01.01\t00:02:00\t101\t102\t100\t101\t10\t0\t0.2\n"
        "2025.01.01\t00:01:00\t100\t101\t99\t100\t11\t0\t0.2\n"
        "2025.01.01\t00:01:00\t100\t101\t99\t100.5\t12\t0\t0.2\n",
        encoding="utf-8",
    )

    bars = load_bars(source)

    assert bars.index.is_monotonic_increasing
    assert bars.attrs["source_diagnostics"] == {
        "out_of_order_rows": 1,
        "duplicate_rows": 1,
        "conflicting_duplicate_timestamps": 1,
    }
    assert "bar source order/duplicate diagnostics" in caplog.text


@pytest.mark.parametrize(
    ("header", "row", "message"),
    [
        (
            "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>",
            "2025.01.01\t\t100\t101\t99\t100\t10\t0\t0.2",
            "invalid bar timestamps",
        ),
        (
            "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>",
            "2025.01.01\t00:00:00\t100\t101\t99\t100\t10\t0\t-0.1",
            "invalid spread values",
        ),
        (
            "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>",
            "2025.01.01\t00:00:00\t100\t99\t101\t100\t10\t0\t0.2",
            "invalid OHLC rows",
        ),
    ],
)
def test_load_bars_rejects_invalid_timestamp_spread_and_ohlc(
    tmp_path: Path, header: str, row: str, message: str
) -> None:
    source = tmp_path / "invalid.tsv"
    source.write_text(f"{header}\n{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_bars(source)


def test_load_bars_rejects_unknown_header_before_parsing(tmp_path: Path) -> None:
    source = tmp_path / "unknown.tsv"
    source.write_text("date\tvalue\n2025.01.01\t1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported bar CSV header"):
        load_bars(source)


def test_load_ticks_parses_and_sorts_raw_tick_rows(tmp_path: Path) -> None:
    source = tmp_path / "ticks.tsv"
    source.write_text(
        "<DATE>\t<TIME>\t<BID>\t<ASK>\t<LAST>\t<VOLUME>\t<FLAGS>\n"
        "2025.01.01\t00:00:02.000\t100.2\t100.4\t0\t1\t0\n"
        "2025.01.01\t00:00:01.000\t100.1\t100.3\t0\t2\t0\n",
        encoding="utf-8",
    )

    ticks = load_ticks(source)

    assert ticks.index.is_monotonic_increasing
    assert ticks.index.name == "datetime"
    assert ticks["bid"].tolist() == [100.1, 100.2]
    assert ticks["volume"].tolist() == [2.0, 1.0]
