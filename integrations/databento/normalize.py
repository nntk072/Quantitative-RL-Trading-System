"""Convert SDK-decoded GLBX.MDP3 records into exact local market data rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from enum import StrEnum
from typing import Final, TypedDict

from market_data.event_schemas import DEPTH_EVENT_SCHEMA_ID, FUTURES_TRADE_SCHEMA_ID
from market_data.futures.specs import InstrumentSpec

DATASET: Final = "GLBX.MDP3"
OHLCV_SCHEMA_ID: Final = "databento-ohlcv-1m-v1"
MINUTE_NS: Final = 60_000_000_000
_I64_MAX = (1 << 63) - 1
_UNDEF_PRICE = _I64_MAX
_UNDEF_ORDER_SIZE = (1 << 32) - 1
_SNAPSHOT_FLAG = 32
_MBP_FLAG = 16
_TOB_FLAG = 64
_SIDES = {"A": "ask", "B": "bid"}
_MBO_ACTIONS = {"A": "add", "M": "update", "C": "cancel", "F": "fill"}
_BOOK_FIELDS = ("side", "level", "order_id", "price_ticks", "quantity")

NormalizedRow = Mapping[str, object]


class NormalizedBar(TypedDict):
    """Exact OHLCV with the vendor's start stamp and causal close availability.

    Attributes:
        schema_id: Versioned local OHLCV schema identifier.
        event_time: UTC nanosecond timestamp at the start of the vendor minute bar.
        received_at: Always ``None`` because this feed supplies no receive timestamp.
        available_at: UTC nanosecond timestamp when the completed minute bar can be used.
        source_sequence: Always ``None`` because this feed supplies no sequence number.
        source_flags: Always ``None`` because this feed supplies no record flags.
        instrument_id: Canonical instrument identifier from the effective instrument spec.
        venue: Canonical venue from the effective instrument spec.
        source_id: Provider, dataset, schema, and publisher identity for this record.
        channel_id: Provider dataset and schema channel identity.
        event_index: Base local event ordinal assigned to the source record. This bar has no
            expanded book rows, while depth rows can use following index slots.
        open_ticks: Opening price expressed in exact instrument ticks.
        high_ticks: High price expressed in exact instrument ticks.
        low_ticks: Low price expressed in exact instrument ticks.
        close_ticks: Closing price expressed in exact instrument ticks.
        volume: Non-negative volume value supplied by the DBN record.
    """

    schema_id: str
    event_time: int
    received_at: None
    available_at: int
    source_sequence: None
    source_flags: None
    instrument_id: str
    venue: str
    source_id: str
    channel_id: str | None
    event_index: int
    open_ticks: int
    high_ticks: int
    low_ticks: int
    close_ticks: int
    volume: int


class DatabentoSchema(StrEnum):
    """Individually requested historical GLBX.MDP3 feed capabilities."""

    OHLCV_1M = "ohlcv-1m"
    TBBO = "tbbo"
    MBP_10 = "mbp-10"
    MBO = "mbo"


def _int_field(record: object, field: str, *, minimum: int, maximum: int) -> int:
    """Read an integer DBN field within its declared inclusive bounds.

    Args:
        record: SDK-decoded record containing the field.
        field: Attribute name to read from the record.
        minimum: Inclusive lower bound for the value.
        maximum: Inclusive upper bound for the value.

    Returns:
        The validated field value as an integer.

    Raises:
        ValueError: If the field is missing, not an integer, is boolean, or is out of bounds.
    """
    value: object = getattr(record, field, None)
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
        raise ValueError(f"{field} must be an integer in [{minimum}, {maximum}]")
    return int(value)


def event_time_ns(record: object) -> int:
    """Return the raw 64-bit UTC nanosecond event time of a decoded DBN record.

    Args:
        record: SDK-decoded DBN market record with a ``ts_event`` field.

    Returns:
        ``ts_event`` as an integer in the inclusive range ``[0, 2**63 - 1]`` nanoseconds.

    Raises:
        ValueError: If ``ts_event`` is missing, is not an integer, is a boolean, or is outside
            the supported range.
    """
    return _int_field(record, "ts_event", minimum=0, maximum=_I64_MAX)


def receive_time_ns(record: object, schema: DatabentoSchema) -> int | None:
    """Return DBN receive time when the selected feed provides it.

    Args:
        record: SDK-decoded DBN market record.
        schema: Requested feed schema, which determines whether DBN supplies receive time.

    Returns:
        ``None`` for ``OHLCV_1M``; otherwise ``ts_recv`` as an integer UTC nanosecond timestamp.

    Raises:
        ValueError: If a feed with receive timestamps has a missing, non-integer, boolean, or
            out-of-range ``ts_recv`` field.
    """
    if schema is DatabentoSchema.OHLCV_1M:
        return None
    return _int_field(record, "ts_recv", minimum=0, maximum=_I64_MAX)


def _price_ticks(price: int, instrument: InstrumentSpec) -> int:
    """Convert a DBN fixed-point price into instrument ticks.

    Args:
        price: DBN price encoded as a signed fixed-point integer with nine decimal places.
        instrument: Instrument definition whose tick size determines the conversion.

    Returns:
        The exact price in integer instrument ticks.

    Raises:
        ValueError: If the DBN price is undefined or does not align to an instrument tick.
    """
    if price == _UNDEF_PRICE:
        raise ValueError("DBN price is undefined")
    return instrument.price_to_ticks(Decimal(price).scaleb(-9))


def _fixed_price(record: object, field: str, instrument: InstrumentSpec) -> int:
    """Read and convert one fixed-point price field to ticks.

    Args:
        record: SDK-decoded record containing the fixed-point price.
        field: Attribute name of the price field.
        instrument: Instrument definition used for exact tick conversion.

    Returns:
        The field value converted to integer instrument ticks.

    Raises:
        ValueError: If the field is invalid, undefined, or does not align to an instrument tick.
    """
    price = _int_field(record, field, minimum=-_I64_MAX - 1, maximum=_I64_MAX)
    return _price_ticks(price, instrument)


def _bar(
    record: object,
    instrument: InstrumentSpec,
    event: int,
    available: int,
    source_id: str,
    channel: str | None,
    event_index: int,
) -> NormalizedBar:
    """Build a validated OHLCV row with causal availability time.

    Args:
        record: SDK-decoded OHLCV record.
        instrument: Effective instrument definition for the record.
        event: UTC nanosecond timestamp at the start of the minute.
        available: UTC nanosecond timestamp when the completed bar is usable.
        source_id: Provider, dataset, schema, and publisher identity.
        channel: Provider source channel when present.
        event_index: Local ordinal assigned to this source record.

    Returns:
        A validated normalized bar with exact integer prices and volume.

    Raises:
        ValueError: If a price, volume, or OHLC bound is invalid.
    """
    open_ = _fixed_price(record, "open", instrument)
    high = _fixed_price(record, "high", instrument)
    low = _fixed_price(record, "low", instrument)
    close = _fixed_price(record, "close", instrument)
    if high < max(open_, low, close) or low > min(open_, high, close):
        raise ValueError("DBN OHLC bounds are invalid")
    return {
        "schema_id": OHLCV_SCHEMA_ID,
        "event_time": event,
        "received_at": None,
        "available_at": available,
        "source_sequence": None,
        "source_flags": None,
        "instrument_id": instrument.instrument_id,
        "venue": instrument.venue,
        "source_id": source_id,
        "channel_id": channel,
        "event_index": event_index,
        "open_ticks": open_,
        "high_ticks": high,
        "low_ticks": low,
        "close_ticks": close,
        "volume": _int_field(record, "volume", minimum=0, maximum=_I64_MAX),
    }


def _trade(record: object, instrument: InstrumentSpec, common: dict[str, object]) -> NormalizedRow:
    """Build a normalized futures trade row.

    Args:
        record: SDK-decoded trade record.
        instrument: Instrument definition used to convert price to ticks.
        common: Shared event metadata for the normalized row.

    Returns:
        A normalized futures trade row.

    Raises:
        ValueError: If the trade price or quantity is invalid.
    """
    return {
        **common,
        "schema_id": FUTURES_TRADE_SCHEMA_ID,
        "price_ticks": _fixed_price(record, "price", instrument),
        "quantity": _int_field(record, "size", minimum=1, maximum=_UNDEF_ORDER_SIZE - 1),
    }


def _reset(common: dict[str, object]) -> NormalizedRow:
    """Build a depth-book reset row.

    Args:
        common: Shared event metadata for the normalized row.

    Returns:
        A normalized row that clears the observable depth book.
    """
    return {
        **common,
        **dict.fromkeys(_BOOK_FIELDS),
        "schema_id": DEPTH_EVENT_SCHEMA_ID,
        "record_type": "reset",
        "action": "reset",
    }


def _mbo(
    record: object,
    instrument: InstrumentSpec,
    common: dict[str, object],
    flags: int,
    allow_order_ids: bool,
) -> tuple[NormalizedRow, ...]:
    """Normalize an MBO record into trade, reset, or order rows.

    Args:
        record: SDK-decoded MBO record.
        instrument: Instrument definition used for exact price conversion.
        common: Shared event metadata for normalized rows.
        flags: DBN record flags used to identify snapshot and aggregation modes.
        allow_order_ids: Whether retaining supplied order identifiers is permitted.

    Returns:
        Zero or more normalized trade, reset, or individual-order rows.

    Raises:
        ValueError: If the action, side, aggregation mode, order ID, price, or size is invalid.
    """
    action = str(getattr(record, "action", ""))
    if action == "T":
        return (_trade(record, instrument, common),)
    if action == "R":
        return (_reset(common),)
    if action == "N":
        return ()
    if action not in _MBO_ACTIONS:
        raise ValueError(f"unsupported DBN MBO action {action!r}")
    if flags & (_MBP_FLAG | _TOB_FLAG):
        raise ValueError("aggregated MBO records cannot be represented as individual orders")
    side = _SIDES.get(str(getattr(record, "side", "")))
    if side is None:
        raise ValueError("DBN order action requires a bid or ask side")
    if not allow_order_ids:
        raise ValueError("MBO requires explicit rights for order IDs")
    order_id = _int_field(record, "order_id", minimum=1, maximum=(1 << 64) - 1)
    snapshot = bool(flags & _SNAPSHOT_FLAG and action == "A")
    return (
        {
            **common,
            "schema_id": DEPTH_EVENT_SCHEMA_ID,
            "record_type": "snapshot" if snapshot else "delta",
            "action": "snapshot" if snapshot else _MBO_ACTIONS[action],
            "side": side,
            "level": None,
            "order_id": str(order_id),
            "price_ticks": _fixed_price(record, "price", instrument),
            "quantity": _int_field(record, "size", minimum=1, maximum=_UNDEF_ORDER_SIZE - 1),
        },
    )


def _level(level: object, side: str, instrument: InstrumentSpec) -> tuple[int, int] | None:
    """Read one populated book level, returning None for an empty level.

    Args:
        level: SDK-decoded bid/ask level pair.
        side: Book side prefix, either ``bid`` or ``ask``.
        instrument: Instrument definition used to convert price to ticks.

    Returns:
        A pair of integer price ticks and quantity, or ``None`` for an empty level.

    Raises:
        ValueError: If the level fields are invalid or a populated level has no valid size.
    """
    price = _int_field(level, f"{side}_px", minimum=-_I64_MAX - 1, maximum=_I64_MAX)
    quantity = _int_field(level, f"{side}_sz", minimum=0, maximum=_UNDEF_ORDER_SIZE)
    if price == _UNDEF_PRICE and quantity in (0, _UNDEF_ORDER_SIZE):
        return None
    if quantity in (0, _UNDEF_ORDER_SIZE):
        raise ValueError("populated DBN book level requires a positive defined size")
    return _price_ticks(price, instrument), quantity


def _mbp(
    record: object,
    schema: DatabentoSchema,
    instrument: InstrumentSpec,
    common: dict[str, object],
    event_index: int,
) -> tuple[NormalizedRow, ...]:
    """Normalize a TBBO or MBP-10 record into trade and book rows.

    Args:
        record: SDK-decoded TBBO or MBP-10 record.
        schema: Requested feed schema determining the expected depth.
        instrument: Instrument definition used for exact price conversion.
        common: Shared event metadata for normalized rows.
        event_index: Base local event ordinal; book levels use following slots.

    Returns:
        Normalized trade, snapshot, and, when needed, reset rows.

    Raises:
        ValueError: If depth, action, prices, sizes, or book ordering are invalid.
    """
    levels: object = getattr(record, "levels", None)
    depth = 1 if schema is DatabentoSchema.TBBO else 10
    if not isinstance(levels, Sequence) or len(levels) != depth:
        raise ValueError(f"DBN {schema} record must supply {depth} bid/ask level pairs")
    action = str(getattr(record, "action", ""))
    if schema is DatabentoSchema.TBBO and action != "T":
        raise ValueError("DBN TBBO record must report a trade with its pre-trade BBO")
    rows = [_trade(record, instrument, common)] if action == "T" else []
    if action == "R":
        return (_reset(common),)
    for position, pair in enumerate(levels):
        bid = _level(pair, "bid", instrument)
        ask = _level(pair, "ask", instrument)
        if bid is not None and ask is not None and bid[0] > ask[0]:
            raise ValueError("DBN book is crossed")
        for slot, (side, level) in enumerate((("bid", bid), ("ask", ask))):
            if level is not None:
                rows.append(
                    {
                        **common,
                        "event_index": event_index + 1 + position * 2 + slot,
                        "schema_id": DEPTH_EVENT_SCHEMA_ID,
                        "record_type": "snapshot",
                        "action": "snapshot",
                        "side": side,
                        "level": position,
                        "order_id": None,
                        "price_ticks": level[0],
                        "quantity": level[1],
                    }
                )
    # Empty observable state still clears the aggregate book.
    if not rows or (len(rows) == 1 and action == "T"):
        rows.append(_reset({**common, "event_index": event_index + 1}))
    return tuple(rows)


def normalize_record(
    record: object,
    schema: DatabentoSchema,
    instrument: InstrumentSpec,
    *,
    record_index: int,
    observed_at_ns: int | None = None,
    allow_order_ids: bool = False,
) -> tuple[NormalizedRow, ...]:
    """Normalize one SDK record without floating-point timestamps, prices, or quantities.

    Args:
        record: Market-data record decoded by the SDK for the selected schema.
        schema: Requested provider schema. TBBO snapshots describe the book before the trade.
        instrument: Canonical instrument definition effective at the event time.
        record_index: Zero-based distinct market record ordinal in the source archive. It must
            fit the local event-index range, which reserves 32 index slots per source record.
        observed_at_ns: Optional actual observation time. Without it, OHLCV is available one
            minute after its start stamp, while other feeds use the later of event and receive
            time. When supplied, it becomes the availability time and must be no earlier than
            that feed-specific minimum. Use it for captured data and publication-latency studies.
        allow_order_ids: Whether the MBO entitlement permits retaining supplied order IDs.

    Returns:
        A tuple of zero or more exact normalized rows. OHLCV produces one bar; trade and depth
        feeds may produce multiple rows, and an ignored MBO ``N`` action produces no rows.
        Aggregate snapshots sharing a record ordinal replace the book as a group. OHLCV has no
        supplied receive time, sequence, channel, or flags.

    Raises:
        ValueError: If the schema, source ordinal, timestamps, or market fields are invalid; if
            receive time precedes event time; if observation is earlier than the record's
            earliest availability or outside the supported timestamp range; if OHLCV is not
            minute-aligned; if the MBO action, aggregation mode, side, or order-ID rights are
            unsupported; or if a price, quantity, or book violates its exact instrument units.
    """
    schema = DatabentoSchema(schema)
    if type(record_index) is not int or not 0 <= record_index <= (_I64_MAX - 31) // 32:
        raise ValueError("record_index is outside the supported range")
    event = event_time_ns(record)
    receive = receive_time_ns(record, schema)
    earliest = event + MINUTE_NS if receive is None else max(event, receive)
    available = earliest if observed_at_ns is None else observed_at_ns
    if type(available) is not int or not earliest <= available <= _I64_MAX:
        raise ValueError("available_at must be at or after event, receipt, and bar close")
    if receive is not None and receive < event:
        raise ValueError("DBN event time follows receive time")
    event_index = record_index * 32
    publisher = _int_field(record, "publisher_id", minimum=1, maximum=(1 << 16) - 1)
    source_id = f"databento:{DATASET}:{schema}:{publisher}"
    channel: str | None = None
    if schema is DatabentoSchema.OHLCV_1M:
        if event % MINUTE_NS:
            raise ValueError("DBN OHLCV event time must align to the start of a minute")
        return (_bar(record, instrument, event, available, source_id, None, event_index),)
    if schema is DatabentoSchema.MBO:
        channel = str(_int_field(record, "channel_id", minimum=0, maximum=255))
    common: dict[str, object] = {
        "event_time": event,
        "received_at": receive,
        "available_at": available,
        "instrument_id": instrument.instrument_id,
        "venue": instrument.venue,
        "source_id": source_id,
        "channel_id": channel,
        "event_index": event_index,
    }
    flags = _int_field(record, "flags", minimum=0, maximum=255)
    common["source_flags"] = flags
    common["source_sequence"] = _int_field(record, "sequence", minimum=0, maximum=(1 << 32) - 1)
    if schema is DatabentoSchema.MBO:
        return _mbo(record, instrument, common, flags, allow_order_ids)
    return _mbp(record, schema, instrument, common, event_index)
