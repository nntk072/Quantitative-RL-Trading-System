from __future__ import annotations

from typing import cast

import pandas as pd
import pyarrow as pa
import pytest

from market_data.event_schemas import FUTURES_TRADE_SCHEMA, FUTURES_TRADE_SCHEMA_ID
from market_data.futures.specs import InstrumentSpec
from market_data.transforms import (
    build_adaptive_futures_dollar_bars,
    build_adaptive_futures_volume_bars,
    build_futures_dollar_bars,
    build_futures_volume_bars,
)


def _trades(rows: list[tuple[int, int, int]]) -> pa.Table:
    base = pd.Timestamp("2025-01-06T10:00:00Z")
    records = [
        {
            "event_time": base + pd.Timedelta(minutes=event_minute),
            "received_at": base + pd.Timedelta(minutes=event_minute, seconds=1),
            "available_at": base + pd.Timedelta(minutes=event_minute, seconds=2),
            "source_sequence": sequence,
            "event_index": 0,
            "instrument_id": "ES.c.0",
            "venue": "CME",
            "source_id": "fixture",
            "channel_id": "trades",
            "schema_id": FUTURES_TRADE_SCHEMA_ID,
            "price_ticks": price_ticks,
            "quantity": quantity,
            "source_flags": 0,
        }
        for sequence, (event_minute, price_ticks, quantity) in enumerate(rows, start=1)
    ]
    return pa.Table.from_pylist(records, schema=FUTURES_TRADE_SCHEMA)


def _instrument_spec(
    *,
    currency: str = "USD",
    tick_size_num: int = 1,
    tick_size_den: int = 4,
    multiplier_num: int = 50,
    multiplier_den: int = 1,
    effective_from_ns: int = 0,
    effective_to_ns: int | None = None,
) -> InstrumentSpec:
    return InstrumentSpec(
        instrument_id="ES.c.0",
        venue="CME",
        root="ES",
        contract_code="ESZ6",
        currency=currency,
        tick_size_num=tick_size_num,
        tick_size_den=tick_size_den,
        multiplier_num=multiplier_num,
        multiplier_den=multiplier_den,
        expiry_ns=None,
        first_notice_ns=None,
        last_trade_ns=None,
        session_calendar_id="CME.US_INDEX.v1",
        effective_from_ns=effective_from_ns,
        effective_to_ns=effective_to_ns,
        source_ref="exchange:fixture:instrument-v1",
    )


def test_futures_volume_bars_preserve_exact_volume_and_whole_trade_overshoot() -> None:
    trades = _trades([(0, 100, 3), (1, 101, 4), (2, 99, 2)])

    bars = build_futures_volume_bars(trades, volume_threshold=5, overflow_policy="whole_trade")

    assert bars["quantity"].tolist() == [7, 2]
    assert bars["complete"].tolist() == [True, False]
    assert int(bars["quantity"].sum()) == sum(trades.column("quantity").to_pylist())
    assert bars.iloc[0][["open_ticks", "high_ticks", "low_ticks", "close_ticks"]].tolist() == [
        100,
        101,
        100,
        101,
    ]
    assert bars.iloc[0]["available_at"] == trades.column("available_at")[1].as_py()
    assert bars.iloc[1]["available_at"] == trades.column("available_at")[2].as_py()


def test_futures_volume_bars_are_prefix_stable_after_a_completed_bar() -> None:
    prefix = _trades([(0, 100, 3), (1, 101, 3), (2, 99, 1)])
    extended = _trades([(0, 100, 3), (1, 101, 3), (2, 99, 1), (3, 102, 4)])

    first = build_futures_volume_bars(prefix, volume_threshold=5, overflow_policy="whole_trade")
    later = build_futures_volume_bars(extended, volume_threshold=5, overflow_policy="whole_trade")

    assert first.iloc[0].to_dict() == later.iloc[0].to_dict()
    assert bool(first.iloc[0]["complete"])


def test_adaptive_volume_bars_use_prior_completed_quantities_and_round_half_up() -> None:
    trades = _trades([(0, 100, 2), (1, 101, 3), (2, 102, 2), (3, 103, 2)])

    bars = build_adaptive_futures_volume_bars(
        trades,
        initial_volume_threshold=2,
        lookback_bars=3,
        overflow_policy="whole_trade",
    )

    # First bar=2; second threshold is 2 and overshoots to 3; the next
    # threshold is mean(2, 3)=2.5, rounded to 3, so both 2-lot trades are
    # required and remain whole.
    assert bars["quantity"].tolist() == [2, 3, 4]
    assert bars["complete"].tolist() == [True, True, True]
    assert bars["trade_count"].tolist() == [1, 1, 2]


def test_adaptive_volume_bars_keep_incomplete_tail_and_are_prefix_stable() -> None:
    prefix = _trades([(0, 100, 2), (1, 101, 3), (2, 102, 1)])
    extended = _trades([(0, 100, 2), (1, 101, 3), (2, 102, 1), (3, 103, 2)])

    first = build_adaptive_futures_volume_bars(
        prefix,
        initial_volume_threshold=2,
        lookback_bars=2,
        overflow_policy="whole_trade",
    )
    later = build_adaptive_futures_volume_bars(
        extended,
        initial_volume_threshold=2,
        lookback_bars=2,
        overflow_policy="whole_trade",
    )

    assert first.iloc[0].to_dict() == later.iloc[0].to_dict()
    assert first["complete"].tolist() == [True, True, False]
    assert later["complete"].tolist() == [True, True, True]
    assert int(later["quantity"].sum()) == sum(extended.column("quantity").to_pylist())


@pytest.mark.parametrize(
    ("initial_volume_threshold", "lookback_bars"),
    [(0, 1), (1, 0), (-1, 2), (2, -1), (1.5, 1), (1, True)],
)
def test_adaptive_volume_bars_reject_invalid_threshold_configuration(
    initial_volume_threshold: object, lookback_bars: object
) -> None:
    with pytest.raises(ValueError):
        build_adaptive_futures_volume_bars(
            _trades([(0, 100, 1)]),
            initial_volume_threshold=cast(int, initial_volume_threshold),
            lookback_bars=cast(int, lookback_bars),
            overflow_policy="whole_trade",
        )


def test_adaptive_dollar_bars_use_exact_prior_notional_mean_and_preserve_prefix() -> None:
    trades = _trades([(0, 1, 1), (1, 1, 4), (2, 1, 2), (3, 1, 1), (4, 1, 1)])
    instrument_spec = _instrument_spec(
        tick_size_num=1,
        tick_size_den=10,
        multiplier_num=1,
        multiplier_den=3,
    )

    bars = build_adaptive_futures_dollar_bars(
        trades,
        instrument_spec=instrument_spec,
        initial_dollar_threshold_cents=3,
        lookback_bars=2,
        overflow_policy="whole_trade",
    )

    assert list(
        zip(
            bars["notional_cents_numerator"],
            bars["notional_cents_denominator"],
            strict=True,
        )
    ) == [(10, 3), (40, 3), (10, 1), (10, 3)]
    assert bars["quantity"].tolist() == [1, 4, 3, 1]
    assert bars["complete"].tolist() == [True, True, True, False]
    assert bars["trade_count"].tolist() == [1, 1, 2, 1]
    assert bars["instrument_spec_identity_sha256"].nunique() == 1

    prefix = build_adaptive_futures_dollar_bars(
        trades.slice(0, 4),
        instrument_spec=instrument_spec,
        initial_dollar_threshold_cents=3,
        lookback_bars=2,
        overflow_policy="whole_trade",
    )
    pd.testing.assert_frame_equal(prefix.iloc[:3], bars.iloc[:3])


@pytest.mark.parametrize(
    ("initial_dollar_threshold_cents", "lookback_bars"),
    [(0, 1), (1, 0), (-1, 2), (2, -1), (1.5, 1), (1, True)],
)
def test_adaptive_dollar_bars_reject_invalid_threshold_configuration(
    initial_dollar_threshold_cents: object, lookback_bars: object
) -> None:
    with pytest.raises(ValueError):
        build_adaptive_futures_dollar_bars(
            _trades([(0, 100, 1)]),
            instrument_spec=_instrument_spec(),
            initial_dollar_threshold_cents=cast(int, initial_dollar_threshold_cents),
            lookback_bars=cast(int, lookback_bars),
            overflow_policy="whole_trade",
        )


def test_futures_volume_bars_preserve_nanosecond_event_and_availability_times() -> None:
    base = pd.Timestamp("2025-01-06T10:00:00Z")
    records = _trades([(0, 100, 1)]).to_pylist()
    records[0]["event_time"] = base + pd.Timedelta(123, unit="ns")
    records[0]["received_at"] = base + pd.Timedelta(456, unit="ns")
    records[0]["available_at"] = base + pd.Timedelta(789, unit="ns")
    trades = pa.Table.from_pylist(records, schema=FUTURES_TRADE_SCHEMA)

    bars = build_futures_volume_bars(trades, volume_threshold=1, overflow_policy="whole_trade")

    assert bars.iloc[0]["event_time"] == base + pd.Timedelta(123, unit="ns")
    assert bars.iloc[0]["available_at"] == base + pd.Timedelta(789, unit="ns")


@pytest.mark.parametrize("threshold", [0, -1, 1.5, True])
def test_futures_volume_bars_reject_invalid_threshold(threshold: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        build_futures_volume_bars(
            _trades([(0, 100, 1)]),
            volume_threshold=cast(int, threshold),
            overflow_policy="whole_trade",
        )


def test_futures_volume_bars_reject_unknown_overflow_policy() -> None:
    with pytest.raises(ValueError, match="overflow_policy"):
        build_futures_volume_bars(
            _trades([(0, 100, 1)]),
            volume_threshold=1,
            overflow_policy="split",  # type: ignore[arg-type]
        )


def test_futures_dollar_bars_use_exact_notional_and_keep_whole_trade_overshoot() -> None:
    trades = _trades([(0, 100, 3), (1, 101, 4), (2, 99, 2)])

    bars = build_futures_dollar_bars(
        trades,
        instrument_spec=_instrument_spec(),
        dollar_threshold_cents=600_000,
        overflow_policy="whole_trade",
    )

    assert bars["quantity"].tolist() == [7, 2]
    assert bars["complete"].tolist() == [True, False]
    assert list(
        zip(
            bars["notional_cents_numerator"],
            bars["notional_cents_denominator"],
            strict=True,
        )
    ) == [(880_000, 1), (247_500, 1)]
    assert bars["instrument_spec_identity_sha256"].nunique() == 1
    assert bars.iloc[0][["open_ticks", "high_ticks", "low_ticks", "close_ticks"]].tolist() == [
        100,
        101,
        100,
        101,
    ]
    assert bars.iloc[0]["available_at"] == trades.column("available_at")[1].as_py()


def test_futures_dollar_bars_are_prefix_stable_after_a_completed_bar() -> None:
    prefix = _trades([(0, 100, 3), (1, 101, 4), (2, 99, 2)])
    extended = _trades([(0, 100, 3), (1, 101, 4), (2, 99, 2), (3, 102, 2)])

    first = build_futures_dollar_bars(
        prefix,
        instrument_spec=_instrument_spec(),
        dollar_threshold_cents=600_000,
        overflow_policy="whole_trade",
    )
    later = build_futures_dollar_bars(
        extended,
        instrument_spec=_instrument_spec(),
        dollar_threshold_cents=600_000,
        overflow_policy="whole_trade",
    )

    assert first.iloc[0].to_dict() == later.iloc[0].to_dict()
    assert bool(first.iloc[0]["complete"])


def test_futures_dollar_bars_keep_fractional_cent_notional_exact() -> None:
    trades = _trades([(0, 1, 1)])

    bars = build_futures_dollar_bars(
        trades,
        instrument_spec=_instrument_spec(
            tick_size_num=1,
            tick_size_den=10,
            multiplier_num=1,
            multiplier_den=3,
        ),
        dollar_threshold_cents=3,
        overflow_policy="whole_trade",
    )

    assert (
        bars.iloc[0]["notional_cents_numerator"],
        bars.iloc[0]["notional_cents_denominator"],
    ) == (
        10,
        3,
    )
    assert bool(bars.iloc[0]["complete"])


def test_futures_dollar_bars_measure_negative_prices_by_absolute_notional() -> None:
    trades = _trades([(0, -100, 2)])

    bars = build_futures_dollar_bars(
        trades,
        instrument_spec=_instrument_spec(),
        dollar_threshold_cents=250_000,
        overflow_policy="whole_trade",
    )

    assert (
        bars.iloc[0]["notional_cents_numerator"],
        bars.iloc[0]["notional_cents_denominator"],
    ) == (
        250_000,
        1,
    )
    assert bool(bars.iloc[0]["complete"])


def test_futures_dollar_bars_reject_incompatible_currency_and_effective_range() -> None:
    trades = _trades([(0, 100, 1)])

    with pytest.raises(ValueError, match="USD"):
        build_futures_dollar_bars(
            trades,
            instrument_spec=_instrument_spec(currency="EUR"),
            dollar_threshold_cents=100,
            overflow_policy="whole_trade",
        )
    with pytest.raises(ValueError, match="effective interval"):
        build_futures_dollar_bars(
            trades,
            instrument_spec=_instrument_spec(effective_from_ns=2**63 - 1),
            dollar_threshold_cents=100,
            overflow_policy="whole_trade",
        )
    first_event_ns = pd.Timestamp("2025-01-06T10:00:00Z").value
    with pytest.raises(ValueError, match="effective interval"):
        build_futures_dollar_bars(
            trades,
            instrument_spec=_instrument_spec(effective_to_ns=first_event_ns),
            dollar_threshold_cents=100,
            overflow_policy="whole_trade",
        )


@pytest.mark.parametrize("threshold", [0, -1, 1.5, True])
def test_futures_dollar_bars_reject_invalid_threshold(threshold: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        build_futures_dollar_bars(
            _trades([(0, 100, 1)]),
            instrument_spec=_instrument_spec(),
            dollar_threshold_cents=cast(int, threshold),
            overflow_policy="whole_trade",
        )
