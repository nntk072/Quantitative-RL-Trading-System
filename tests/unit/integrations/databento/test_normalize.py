"""Check exact timestamp, volume, and book normalization with offline SDK-like records."""

from types import SimpleNamespace

import pytest

from integrations.databento import DatabentoSchema, normalize_record
from integrations.databento.normalize import MINUTE_NS, OHLCV_SCHEMA_ID
from market_data.event_schemas import DEPTH_EVENT_SCHEMA_ID, FUTURES_TRADE_SCHEMA_ID
from market_data.futures.specs import InstrumentSpec

_EVENT = 1_704_067_200_000_000_000


@pytest.fixture
def instrument() -> InstrumentSpec:
    """Return a synthetic futures contract whose tick size is 0.25."""
    return InstrumentSpec(
        instrument_id="XCME:NQH4",
        venue="XCME",
        root="NQ",
        contract_code="NQH4",
        currency="USD",
        tick_size_num=1,
        tick_size_den=4,
        multiplier_num=20,
        multiplier_den=1,
        expiry_ns=None,
        first_notice_ns=None,
        last_trade_ns=None,
        session_calendar_id="fixture",
        effective_from_ns=0,
        effective_to_ns=None,
        source_ref="synthetic fixture",
    )


def _level() -> SimpleNamespace:
    return SimpleNamespace(bid_px=500_000_000, bid_sz=5, ask_px=1_000_000_000, ask_sz=6)


def _depth_record() -> SimpleNamespace:
    return SimpleNamespace(
        publisher_id=1,
        ts_event=_EVENT + 13,
        ts_recv=_EVENT + 22,
        flags=128,
        sequence=1166,
        action="T",
        side="B",
        price=750_000_000,
        size=2,
        levels=[_level()],
    )


def test_tbbo_trade_volume_is_separate_from_pretrade_book(instrument: InstrumentSpec) -> None:
    """Preserve the exact trade and two pre-trade levels as separate rows."""
    trade, bid, ask = normalize_record(
        _depth_record(), DatabentoSchema.TBBO, instrument, record_index=1
    )
    assert trade["schema_id"] == FUTURES_TRADE_SCHEMA_ID
    assert trade["quantity"] == 2
    assert trade["price_ticks"] == 3
    assert trade["event_time"] == _EVENT + 13
    assert trade["received_at"] == trade["available_at"] == _EVENT + 22
    assert trade["channel_id"] is None
    assert all(row["channel_id"] is None for row in (bid, ask))
    assert [row["event_index"] for row in (trade, bid, ask)] == [32, 33, 34]
    assert bid["quantity"] == 5 and ask["quantity"] == 6
    assert bid["price_ticks"] == 2 and ask["price_ticks"] == 4
    assert bid["order_id"] is None and ask["order_id"] is None


def test_mbp_depth_never_creates_trade_volume_or_order_ids(instrument: InstrumentSpec) -> None:
    """Ignore only empty slots and retain the actual aggregate level ordinals."""
    record = _depth_record()
    record.action = "A"
    empty = SimpleNamespace(bid_px=(1 << 63) - 1, bid_sz=0, ask_px=(1 << 63) - 1, ask_sz=0)
    record.levels = [_level(), _level(), *([empty] * 8)]
    rows = normalize_record(record, DatabentoSchema.MBP_10, instrument, record_index=0)
    assert [row["level"] for row in rows] == [0, 0, 1, 1]
    assert {row["schema_id"] for row in rows} == {DEPTH_EVENT_SCHEMA_ID}
    assert all(row["order_id"] is None for row in rows)


def test_mbo_preserves_partial_cancel_fill_and_reset(instrument: InstrumentSpec) -> None:
    """Keep native order IDs and sizes and exclude fill rows from traded volume."""
    record = _depth_record()
    record.channel_id = 3
    record.order_id = (1 << 63) + 77
    actions = []
    for action in ("C", "F", "R"):
        record.action = action
        (row,) = normalize_record(
            record, DatabentoSchema.MBO, instrument, record_index=0, allow_order_ids=True
        )
        actions.append(row["action"])
        assert row["schema_id"] == DEPTH_EVENT_SCHEMA_ID
        assert row["channel_id"] == "3"
        assert row["level"] is None
        if action == "R":
            assert row["order_id"] is row["price_ticks"] is row["quantity"] is None
        else:
            assert row["order_id"] == str(record.order_id)
            assert row["quantity"] == 2
    assert actions == ["cancel", "fill", "reset"]


def test_ohlcv_availability_waits_for_minute_close_and_volume_zero_is_valid(
    instrument: InstrumentSpec,
) -> None:
    """Preserve OHLCV event semantics and missing provider metadata."""
    bar = SimpleNamespace(
        ts_event=_EVENT,
        publisher_id=1,
        open=500_000_000,
        high=750_000_000,
        low=250_000_000,
        close=750_000_000,
        volume=0,
    )
    (row,) = normalize_record(bar, DatabentoSchema.OHLCV_1M, instrument, record_index=0)
    assert row["schema_id"] == OHLCV_SCHEMA_ID
    assert row["channel_id"] is None
    assert row["received_at"] is row["source_sequence"] is row["source_flags"] is None
    assert row["available_at"] == _EVENT + MINUTE_NS
    assert row["open_ticks"] == 2 and row["close_ticks"] == 3 and row["volume"] == 0
    with pytest.raises(ValueError, match="available_at"):
        normalize_record(
            bar, DatabentoSchema.OHLCV_1M, instrument, record_index=0, observed_at_ns=_EVENT
        )
    del bar.volume
    with pytest.raises(ValueError, match="volume"):
        normalize_record(bar, DatabentoSchema.OHLCV_1M, instrument, record_index=0)


def test_normalization_refuses_future_events_crossed_books_and_off_grid_prices(
    instrument: InstrumentSpec,
) -> None:
    """Refuse invalid timing and market data without altering the underlying fields."""
    record = _depth_record()
    record.ts_recv = _EVENT + 1
    with pytest.raises(ValueError, match="follows receive time"):
        normalize_record(record, DatabentoSchema.TBBO, instrument, record_index=0)
    record.ts_recv = _EVENT + 22
    record.levels[0].bid_px = 2_000_000_000
    with pytest.raises(ValueError, match="crossed"):
        normalize_record(record, DatabentoSchema.TBBO, instrument, record_index=0)
    record.levels = [_level()]
    record.price = 750_000_001
    with pytest.raises(ValueError, match="whole number of ticks"):
        normalize_record(record, DatabentoSchema.TBBO, instrument, record_index=0)
