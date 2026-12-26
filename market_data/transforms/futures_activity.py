"""Causal activity bars over validated exact futures trade events."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any, Literal, cast

import pandas as pd
import pyarrow as pa

from market_data.event_schemas import validate_futures_trades
from market_data.futures.specs import InstrumentMaster, InstrumentSpec

OverflowPolicy = Literal["whole_trade"]
_SCOPE_COLUMNS = ("instrument_id", "venue", "source_id", "channel_id", "schema_id")
_BASE_COLUMNS = (
    *_SCOPE_COLUMNS,
    "open_ticks",
    "high_ticks",
    "low_ticks",
    "close_ticks",
    "quantity",
    "trade_count",
    "complete",
    "start_event_time",
    "event_time",
    "available_at",
    "start_source_sequence",
    "start_event_index",
    "end_source_sequence",
    "end_event_index",
)
_TradeRow = dict[str, Any]
_TradeValue = Callable[[_TradeRow], Fraction]


def build_futures_volume_bars(
    trades: pa.Table,
    *,
    volume_threshold: int,
    overflow_policy: OverflowPolicy,
) -> pd.DataFrame:
    """Build completed volume bars from one source-scoped futures trade stream.

    Each trade remains whole. A bar closes on the first trade that brings its
    accumulated contract quantity to or above the threshold, so the final trade
    may cause a bounded overshoot. An unfinished trailing bar is returned with
    ``complete=False``. Price aggregation stays in integer ticks and availability
    is the latest included trade's ``available_at`` timestamp.

    Args:
        trades: A validated futures-trade Arrow table.
        volume_threshold: Positive contract quantity that closes a bar.
        overflow_policy: Must be ``"whole_trade"``; trades are never split.

    Returns:
        Bars indexed by their final exchange event time, with exact tick OHLC,
        quantity, source identity, causal availability, and a completion flag.

    Raises:
        ValueError: If the threshold/policy is invalid, trade events fail schema
            validation, or the input mixes source scopes.
    """
    if type(volume_threshold) is not int or volume_threshold <= 0:
        raise ValueError("volume_threshold must be a positive integer")
    _validate_overflow_policy(overflow_policy)
    rows = _validated_trade_rows(trades)
    return _build_activity_bars(
        rows,
        threshold=Fraction(volume_threshold),
        trade_value=lambda row: Fraction(int(row["quantity"])),
    )


def build_adaptive_futures_volume_bars(
    trades: pa.Table,
    *,
    initial_volume_threshold: int,
    lookback_bars: int,
    overflow_policy: OverflowPolicy,
) -> pd.DataFrame:
    """Build causal whole-trade volume bars with a rolling adaptive threshold.

    The first bar uses ``initial_volume_threshold``. Each later threshold is
    the arithmetic mean of the quantities of the most recent ``lookback_bars``
    completed bars, rounded to the nearest integer with exact half ties rounded
    upward. During warm-up, all available completed bars are used. Thus the
    in-progress bar never influences its own threshold, and appending future
    events cannot change already completed bars. Trades remain whole, so a
    closing trade may overshoot; any trailing unfinished bucket is retained.

    Args:
        trades: A validated futures-trade Arrow table for one source scope.
        initial_volume_threshold: Positive integer quantity for the first bar.
        lookback_bars: Positive number of completed bars in the rolling mean.
        overflow_policy: Must be ``"whole_trade"``.

    Returns:
        Bars with integer-tick OHLC, exact source and availability fields, and
        an explicit completion flag.

    Raises:
        ValueError: If arguments, events, or source scope are invalid.
    """
    if type(initial_volume_threshold) is not int or initial_volume_threshold <= 0:
        raise ValueError("initial_volume_threshold must be a positive integer")
    if type(lookback_bars) is not int or lookback_bars <= 0:
        raise ValueError("lookback_bars must be a positive integer")
    _validate_overflow_policy(overflow_policy)
    rows = _validated_trade_rows(trades)
    return _build_adaptive_activity_bars(
        rows,
        initial_threshold=Fraction(initial_volume_threshold),
        lookback_bars=lookback_bars,
        trade_value=lambda row: Fraction(int(row["quantity"])),
        round_threshold_half_up=True,
    )


def build_futures_dollar_bars(
    trades: pa.Table,
    *,
    instrument_spec: InstrumentSpec,
    dollar_threshold_cents: int,
    overflow_policy: OverflowPolicy,
) -> pd.DataFrame:
    """Build causal USD-notional bars with exact contract economics and tick prices.

    Each trade remains whole. A bar closes on the first trade that brings exact
    accumulated notional to or above the threshold. Incomplete trailing bars are
    retained. Bar notional is stored as a reduced integer numerator and denominator
    in cents so no floating-point rounding is introduced.

    Args:
        trades: A validated futures-trade Arrow table for one source scope.
        instrument_spec: One effective-dated USD contract definition for the input.
        dollar_threshold_cents: Positive whole-cent threshold for cumulative notional.
        overflow_policy: Must be ``"whole_trade"``; trades are never split.

    Returns:
        Bars indexed by their final exchange event time, with exact tick OHLC,
        quantity, source identity, availability, completion, notional and the
        content identity of the instrument spec used.

    Raises:
        TypeError: If ``instrument_spec`` is not an :class:`InstrumentSpec`.
        ValueError: If the threshold/policy, source scope, currency, instrument,
            effective interval, or trade events are invalid.
    """
    if type(dollar_threshold_cents) is not int or dollar_threshold_cents <= 0:
        raise ValueError("dollar_threshold_cents must be a positive integer")
    _validate_overflow_policy(overflow_policy)
    if not isinstance(instrument_spec, InstrumentSpec):
        raise TypeError("instrument_spec must be an InstrumentSpec")
    if instrument_spec.currency != "USD":
        raise ValueError("dollar bars require a USD instrument spec")
    rows = _validated_trade_rows(trades)
    _validate_spec_for_rows(instrument_spec, rows)
    spec_identity = InstrumentMaster((instrument_spec,)).content_sha256
    return _build_activity_bars(
        rows,
        threshold=Fraction(dollar_threshold_cents),
        trade_value=lambda row: _usd_notional_cents(row, instrument_spec),
        instrument_spec_identity_sha256=spec_identity,
    )


def build_adaptive_futures_dollar_bars(
    trades: pa.Table,
    *,
    instrument_spec: InstrumentSpec,
    initial_dollar_threshold_cents: int,
    lookback_bars: int,
    overflow_policy: OverflowPolicy,
) -> pd.DataFrame:
    """Build whole-trade USD-notional bars with exact prior-bar adaptation.

    The first bar uses ``initial_dollar_threshold_cents``. Later thresholds are
    the exact arithmetic mean of the most recent completed bars' exact notional
    in cents. No rounding is applied, so fractional-cent contract economics stay
    rational. The in-progress bar never influences its threshold, and an
    unfinished trailing bar is retained.

    Args:
        trades: A validated futures-trade Arrow table for one source scope.
        instrument_spec: One effective-dated USD contract definition for the input.
        initial_dollar_threshold_cents: Positive whole-cent threshold for the first bar.
        lookback_bars: Positive number of completed bars in the rolling mean.
        overflow_policy: Must be ``"whole_trade"``; trades are never split.

    Returns:
        Bars with exact integer-tick OHLC, causal source and availability fields,
        rational-cent notional, instrument-spec identity, and a completion flag.

    Raises:
        TypeError: If ``instrument_spec`` is not an :class:`InstrumentSpec`.
        ValueError: If arguments, events, source scope, currency, instrument, or
            effective interval are invalid.
    """
    if type(initial_dollar_threshold_cents) is not int or initial_dollar_threshold_cents <= 0:
        raise ValueError("initial_dollar_threshold_cents must be a positive integer")
    if type(lookback_bars) is not int or lookback_bars <= 0:
        raise ValueError("lookback_bars must be a positive integer")
    _validate_overflow_policy(overflow_policy)
    if not isinstance(instrument_spec, InstrumentSpec):
        raise TypeError("instrument_spec must be an InstrumentSpec")
    if instrument_spec.currency != "USD":
        raise ValueError("dollar bars require a USD instrument spec")
    rows = _validated_trade_rows(trades)
    _validate_spec_for_rows(instrument_spec, rows)
    spec_identity = InstrumentMaster((instrument_spec,)).content_sha256
    return _build_adaptive_activity_bars(
        rows,
        initial_threshold=Fraction(initial_dollar_threshold_cents),
        lookback_bars=lookback_bars,
        trade_value=lambda row: _usd_notional_cents(row, instrument_spec),
        round_threshold_half_up=False,
        instrument_spec_identity_sha256=spec_identity,
    )


def _validate_overflow_policy(overflow_policy: OverflowPolicy) -> None:
    """Reject bar overflow policies that split or otherwise alter a source trade.

    Args:
        overflow_policy: Requested policy for trades crossing an activity threshold.
    """
    if overflow_policy != "whole_trade":
        raise ValueError("overflow_policy must be 'whole_trade'")


def _validated_trade_rows(trades: pa.Table) -> list[_TradeRow]:
    """Validate and deterministically order one source-scoped exact-trade table.

    Args:
        trades: Arrow table containing futures trade events.

    Returns:
        Validated trade rows with integer event and availability timestamps.
    """
    if validate_futures_trades(trades):
        raise ValueError("trades contain invalid futures trade events")
    rows = cast(list[_TradeRow], trades.to_pylist())
    event_time_ns = cast(list[int], trades.column("event_time").cast(pa.int64()).to_pylist())
    available_at_ns = cast(list[int], trades.column("available_at").cast(pa.int64()).to_pylist())
    for row, event_ns, available_ns in zip(rows, event_time_ns, available_at_ns, strict=True):
        row["_event_time_ns"] = event_ns
        row["_available_at_ns"] = available_ns
    scopes = {tuple(row[name] for name in _SCOPE_COLUMNS) for row in rows}
    if len(scopes) > 1:
        raise ValueError("activity bars require one instrument and source scope")
    rows.sort(key=lambda row: (row["_event_time_ns"], row["source_sequence"], row["event_index"]))
    return rows


def _validate_spec_for_rows(instrument_spec: InstrumentSpec, rows: list[_TradeRow]) -> None:
    """Require every trade to match the supplied contract and effective interval.

    Args:
        instrument_spec: Effective-dated contract definition used for the bars.
        rows: Validated source-scoped trades to compare with the contract.
    """
    for row in rows:
        event_ns = int(row["_event_time_ns"])
        if (
            row["instrument_id"] != instrument_spec.instrument_id
            or row["venue"] != instrument_spec.venue
        ):
            raise ValueError("trade scope does not match the instrument spec")
        if event_ns < instrument_spec.effective_from_ns or (
            instrument_spec.effective_to_ns is not None
            and event_ns >= instrument_spec.effective_to_ns
        ):
            raise ValueError("trade event lies outside the instrument spec effective interval")


def _usd_notional_cents(row: _TradeRow, instrument_spec: InstrumentSpec) -> Fraction:
    """Return exact absolute USD notional in cents for one executed contract trade.

    Args:
        row: Validated trade with integer price ticks and contract quantity.
        instrument_spec: Effective-dated tick size and multiplier.

    Returns:
        Exact notional in cents as a reduced rational number.
    """
    return (
        abs(int(row["price_ticks"]))
        * instrument_spec.tick_size
        * instrument_spec.multiplier
        * int(row["quantity"])
        * 100
    )


def _build_activity_bars(
    rows: list[_TradeRow],
    *,
    threshold: Fraction,
    trade_value: _TradeValue,
    instrument_spec_identity_sha256: str | None = None,
) -> pd.DataFrame:
    """Apply a whole-trade activity threshold and preserve exact bar timing.

    Args:
        rows: Validated rows in deterministic event order.
        threshold: Positive cumulative volume or notional threshold.
        trade_value: Exact per-trade quantity or notional function.
        instrument_spec_identity_sha256: Optional identity for the contract economics.

    Returns:
        Completed bars and any incomplete trailing bucket.
    """
    output: list[dict[str, object]] = []
    bucket: list[_TradeRow] = []
    bucket_quantity = 0
    bucket_value = Fraction(0)
    for row in rows:
        bucket.append(row)
        bucket_quantity += int(row["quantity"])
        bucket_value += trade_value(row)
        if bucket_value >= threshold:
            output.append(
                _finish_activity_bucket(
                    bucket,
                    bucket_quantity=bucket_quantity,
                    bucket_value=bucket_value,
                    complete=True,
                    instrument_spec_identity_sha256=instrument_spec_identity_sha256,
                )
            )
            bucket = []
            bucket_quantity = 0
            bucket_value = Fraction(0)
    if bucket:
        output.append(
            _finish_activity_bucket(
                bucket,
                bucket_quantity=bucket_quantity,
                bucket_value=bucket_value,
                complete=False,
                instrument_spec_identity_sha256=instrument_spec_identity_sha256,
            )
        )
    return _activity_frame(output, instrument_spec_identity_sha256 is not None)


def _build_adaptive_activity_bars(
    rows: list[_TradeRow],
    *,
    initial_threshold: Fraction,
    lookback_bars: int,
    trade_value: _TradeValue,
    round_threshold_half_up: bool,
    instrument_spec_identity_sha256: str | None = None,
) -> pd.DataFrame:
    """Build adaptive bars using only completed prior buckets for each threshold.

    Args:
        rows: Validated rows in deterministic event order.
        initial_threshold: Positive exact threshold for the first bucket.
        lookback_bars: Number of most recent completed buckets used for adaptation.
        trade_value: Exact per-trade quantity or notional function.
        round_threshold_half_up: Whether a mean threshold is rounded to an integer.
        instrument_spec_identity_sha256: Optional identity for the contract economics.

    Returns:
        Completed bars and any incomplete trailing bucket with exact provenance.
    """
    output: list[dict[str, object]] = []
    prior_values: list[Fraction] = []
    bucket: list[_TradeRow] = []
    bucket_quantity = 0
    bucket_value = Fraction(0)
    threshold = initial_threshold
    for row in rows:
        bucket.append(row)
        bucket_quantity += int(row["quantity"])
        bucket_value += trade_value(row)
        if bucket_value >= threshold:
            output.append(
                _finish_activity_bucket(
                    bucket,
                    bucket_quantity=bucket_quantity,
                    bucket_value=bucket_value,
                    complete=True,
                    instrument_spec_identity_sha256=instrument_spec_identity_sha256,
                )
            )
            prior_values.append(bucket_value)
            window = prior_values[-lookback_bars:]
            threshold = sum(window, Fraction(0)) / len(window)
            if round_threshold_half_up:
                threshold = Fraction(
                    (2 * threshold.numerator + threshold.denominator) // (2 * threshold.denominator)
                )
            bucket = []
            bucket_quantity = 0
            bucket_value = Fraction(0)
    if bucket:
        output.append(
            _finish_activity_bucket(
                bucket,
                bucket_quantity=bucket_quantity,
                bucket_value=bucket_value,
                complete=False,
                instrument_spec_identity_sha256=instrument_spec_identity_sha256,
            )
        )
    return _activity_frame(output, instrument_spec_identity_sha256 is not None)


def _finish_activity_bucket(
    bucket: list[_TradeRow],
    *,
    bucket_quantity: int,
    bucket_value: Fraction,
    complete: bool,
    instrument_spec_identity_sha256: str | None,
) -> dict[str, object]:
    """Create one bar row with exact OHLC ticks and causal source availability.

    Args:
        bucket: Whole trades included in the bar.
        bucket_quantity: Total executed contract quantity.
        bucket_value: Exact cumulative volume or notional used for closure.
        complete: Whether the activity threshold closed this bucket.
        instrument_spec_identity_sha256: Optional contract-economics identity.

    Returns:
        A record containing OHLC ticks, quantities, event times, and provenance.
    """
    first = bucket[0]
    last = bucket[-1]
    prices = [int(item["price_ticks"]) for item in bucket]
    record: dict[str, object] = {
        **{name: first[name] for name in _SCOPE_COLUMNS},
        "open_ticks": prices[0],
        "high_ticks": max(prices),
        "low_ticks": min(prices),
        "close_ticks": prices[-1],
        "quantity": bucket_quantity,
        "trade_count": len(bucket),
        "complete": complete,
        "start_event_time": _utc_timestamp(int(first["_event_time_ns"])),
        "event_time": _utc_timestamp(int(last["_event_time_ns"])),
        "available_at": _utc_timestamp(max(int(item["_available_at_ns"]) for item in bucket)),
        "start_source_sequence": first["source_sequence"],
        "start_event_index": first["event_index"],
        "end_source_sequence": last["source_sequence"],
        "end_event_index": last["event_index"],
    }
    if instrument_spec_identity_sha256 is not None:
        record.update(
            {
                "notional_cents_numerator": bucket_value.numerator,
                "notional_cents_denominator": bucket_value.denominator,
                "instrument_spec_identity_sha256": instrument_spec_identity_sha256,
            }
        )
    return record


def _utc_timestamp(timestamp_ns: int) -> pd.Timestamp:
    """Preserve nanosecond precision in the public pandas timestamp output.

    Args:
        timestamp_ns: UTC timestamp represented as nanoseconds since epoch.

    Returns:
        Timezone-aware UTC pandas timestamp with nanosecond precision.
    """
    return pd.Timestamp(timestamp_ns, unit="ns", tz="UTC")


def _activity_frame(output: list[dict[str, object]], include_notional: bool) -> pd.DataFrame:
    """Build a stable frame schema for populated and empty activity outputs.

    Args:
        output: Activity-bar records to convert into a frame.
        include_notional: Whether contract notional columns belong in the schema.

    Returns:
        DataFrame with the event-time index and a stable empty-frame schema.
    """
    columns = list(_BASE_COLUMNS)
    if include_notional:
        columns.extend(
            [
                "notional_cents_numerator",
                "notional_cents_denominator",
                "instrument_spec_identity_sha256",
            ]
        )
    frame = pd.DataFrame.from_records(output) if output else pd.DataFrame(columns=columns)
    if frame.empty:
        frame.index = pd.DatetimeIndex([], name="event_time", tz="UTC")
        return frame
    return frame.set_index("event_time", drop=False)


__all__ = [
    "OverflowPolicy",
    "build_adaptive_futures_dollar_bars",
    "build_adaptive_futures_volume_bars",
    "build_futures_dollar_bars",
    "build_futures_volume_bars",
]
