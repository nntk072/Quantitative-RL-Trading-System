"""Contracts for the opt-in MBP-10 snapshot microstructure transform."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import cast

import pandas as pd
import pyarrow as pa
import pytest

from features.input_view import FuturesFeatureIdentity
from features.microstructure.book import (
    MBP10_FEATURE_VERSION,
    Mbp10FeatureStream,
    build_mbp10_features,
)
from market_data.event_schemas import DEPTH_EVENT_SCHEMA, DEPTH_EVENT_SCHEMA_ID


def _snapshot(
    *,
    record_index: int,
    sequence: int,
    available_at: int,
    bids: tuple[tuple[int, int] | None, ...],
    asks: tuple[tuple[int, int] | None, ...],
    instrument_id: str = "ES.front",
    source_id: str = "databento:GLBX.MDP3:mbp-10:1",
    channel_id: str = "GLBX.MDP3:mbp-10",
) -> list[dict[str, object]]:
    """Make schema-valid MBP snapshot rows with the normalizer's event-index slots."""
    event_time = datetime.fromtimestamp(available_at / 1_000_000_000, tz=UTC)
    rows: list[dict[str, object]] = []
    for level, (bid, ask) in enumerate(zip(bids, asks, strict=True)):
        for side, value, slot in (("bid", bid, 0), ("ask", ask, 1)):
            if value is None:
                continue
            price_ticks, quantity = value
            rows.append(
                {
                    "event_time": event_time,
                    "received_at": event_time,
                    "available_at": event_time,
                    "source_sequence": sequence,
                    "event_index": record_index * 32 + 1 + level * 2 + slot,
                    "instrument_id": instrument_id,
                    "venue": "CME",
                    "source_id": source_id,
                    "channel_id": channel_id,
                    "schema_id": DEPTH_EVENT_SCHEMA_ID,
                    "record_type": "snapshot",
                    "side": side,
                    "level": level,
                    "order_id": None,
                    "action": "snapshot",
                    "price_ticks": price_ticks,
                    "quantity": quantity,
                    "source_flags": 0,
                }
            )
    return rows


def _events(*groups: list[dict[str, object]]) -> pa.Table:
    """Build a depth-event table in the declared Arrow layout."""
    return pa.Table.from_pylist(
        [row for group in groups for row in group], schema=DEPTH_EVENT_SCHEMA
    )


def _identity() -> FuturesFeatureIdentity:
    """Return a stable synthetic futures transformation identity."""
    return FuturesFeatureIdentity(
        contract_mapping_sha256="a" * 64,
        calendar_revision_sha256="b" * 64,
        roll_rule_id="fixture:calendar-roll.v1",
        roll_rule_sha256="c" * 64,
        roll_ledger_sha256="d" * 64,
    )


def _two_level_snapshot(
    record_index: int,
    sequence: int,
    available_at: int,
    *,
    bid0: tuple[int, int],
    ask0: tuple[int, int],
    bid1: tuple[int, int] | None = (99, 5),
    ask1: tuple[int, int] | None = (103, 6),
    **identity: str,
) -> list[dict[str, object]]:
    """Make a top-of-book fixture with optional second levels."""
    return _snapshot(
        record_index=record_index,
        sequence=sequence,
        available_at=available_at,
        bids=(bid0, bid1, *((None,) * 8)),
        asks=(ask0, ask1, *((None,) * 8)),
        **identity,
    )


def test_mbp10_snapshot_rows_publish_one_atomic_feature_state() -> None:
    """A complete source record creates one feature row, not one row per level event."""
    first = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8), bid1=None, ask1=None)
    result = build_mbp10_features(_events(first), futures_identity=_identity())
    assert len(result) == 1
    assert result.iloc[0]["available_at_ns"] == 1_000
    assert result.iloc[0]["bid_price_ticks_0"] == 100
    assert result.iloc[0]["ask_price_ticks_0"] == 102


def test_mbp10_ofi_mlofi_and_microprice_match_hand_computation() -> None:
    """Rank-aligned OFI uses the specified signs and microprice keeps tick precision."""
    previous = _two_level_snapshot(
        0, 100, 1_000, bid0=(100, 10), ask0=(102, 8), bid1=(99, 5), ask1=(103, 6)
    )
    current = _two_level_snapshot(
        1, 101, 2_000, bid0=(101, 12), ask0=(102, 10), bid1=(99, 5), ask1=(103, 6)
    )
    result = build_mbp10_features(_events(previous, current), futures_identity=_identity())
    row = result.iloc[1]
    assert row["ofi_bid"] == 12
    assert row["ofi_ask"] == -2
    assert row["mlofi_bid_0"] == pytest.approx(12 / (12 + 5))
    assert row["mlofi_bid_1"] == pytest.approx(0 / (12 + 5))
    assert row["mlofi_ask_0"] == pytest.approx(-2 / (10 + 6))
    assert row["mlofi_ask_1"] == pytest.approx(0 / (10 + 6))
    assert row["microprice_ticks"] == pytest.approx((102 * 12 + 101 * 10) / 22)
    assert not bool(row["microprice_missing"])


def test_mbp10_feature_state_isolated_by_instrument_source_and_channel() -> None:
    """A new identity stream has no previous snapshot from another stream."""
    first = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    isolated = _two_level_snapshot(
        1,
        101,
        2_000,
        bid0=(100, 10),
        ask0=(102, 8),
        source_id="databento:GLBX.MDP3:mbp-10:2",
    )
    result = build_mbp10_features(_events(first, isolated), futures_identity=_identity())
    assert pd.isna(result.iloc[1]["ofi_bid"])
    assert pd.isna(result.iloc[1]["ofi_ask"])


def test_mbp10_reset_and_missing_levels_emit_explicit_masks() -> None:
    """A reset clears prior state and omitted ranks are missing rather than zero-filled."""
    populated = _two_level_snapshot(
        0, 100, 1_000, bid0=(100, 10), ask0=(102, 8), bid1=(99, 5), ask1=None
    )
    reset_time = datetime.fromtimestamp(2_000 / 1_000_000_000, tz=UTC)
    reset = {
        **populated[0],
        "event_time": reset_time,
        "received_at": reset_time,
        "available_at": reset_time,
        "source_sequence": 101,
        "event_index": 1 * 32 + 1,
        "record_type": "reset",
        "side": None,
        "level": None,
        "action": "reset",
        "price_ticks": None,
        "quantity": None,
    }
    after_reset = _two_level_snapshot(
        2, 102, 3_000, bid0=(100, 10), ask0=(102, 8), bid1=None, ask1=None
    )
    result = build_mbp10_features(
        _events(populated, [reset], after_reset), futures_identity=_identity()
    )
    reset_row = result.iloc[1]
    assert bool(reset_row["microprice_missing"])
    assert pd.isna(reset_row["microprice_ticks"])
    assert bool(result.iloc[0]["mlofi_ask_missing_1"])
    assert pd.isna(result.iloc[2]["ofi_bid"])


def test_mbp10_transform_respects_available_at_prefix_cutoff() -> None:
    """Appending a later snapshot cannot change features published before its availability."""
    first = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    future = _two_level_snapshot(1, 101, 2_000, bid0=(101, 12), ask0=(102, 10))
    prefix = build_mbp10_features(_events(first), futures_identity=_identity())
    complete = build_mbp10_features(_events(first, future), futures_identity=_identity())
    pd.testing.assert_frame_equal(prefix, complete.iloc[:1].reset_index(drop=True))
    assert complete.iloc[1]["available_at_ns"] == 2_000


def test_mbp10_batch_and_stream_updates_produce_identical_features() -> None:
    """Applying complete source-record groups incrementally matches batch transformation."""
    groups = [
        _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8)),
        _two_level_snapshot(1, 101, 2_000, bid0=(101, 12), ask0=(102, 10)),
    ]
    expected = build_mbp10_features(_events(*groups), futures_identity=_identity())
    stream = Mbp10FeatureStream(futures_identity=_identity())
    actual = pd.concat([stream.update(_events(group)) for group in groups], ignore_index=True)
    pd.testing.assert_frame_equal(expected, actual)


def test_mbp10_record_group_rejects_split_source_sequence() -> None:
    """Rows sharing a record index must carry one source sequence."""
    rows = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    rows[-1] = {**rows[-1], "source_sequence": 101}
    with pytest.raises(ValueError, match="source sequence"):
        build_mbp10_features(_events(rows), futures_identity=_identity())


def test_mbp10_record_group_rejects_side_slot_mismatch() -> None:
    """Each snapshot row's event-index slot matches its side and rank."""
    rows = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    rows[0] = {**rows[0], "event_index": cast(int, rows[0]["event_index"]) + 5}
    with pytest.raises(ValueError, match="slot"):
        build_mbp10_features(_events(rows), futures_identity=_identity())


def test_mbp10_failed_batch_does_not_mutate_stream_state() -> None:
    """A later malformed group leaves state unchanged for the next valid update."""
    stream = Mbp10FeatureStream(futures_identity=_identity())
    baseline = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    stream.update(_events(baseline))
    valid = _two_level_snapshot(1, 101, 1_200, bid0=(101, 11), ask0=(102, 8))
    invalid = _two_level_snapshot(2, 102, 1_300, bid0=(102, 12), ask0=(103, 8))
    invalid[0] = {
        **invalid[0],
        "event_index": cast(int, invalid[0]["event_index"]) + 5,
    }
    with pytest.raises(ValueError, match="slot"):
        stream.update(_events(valid, invalid))
    recovery = _two_level_snapshot(3, 103, 1_500, bid0=(100, 10), ask0=(102, 8))
    recovered = stream.update(_events(recovery))
    assert recovered.iloc[0]["ofi_bid"] == 0


def test_mbp10_out_of_order_batch_does_not_advance_stream_state() -> None:
    """An out-of-order group rejects the whole update before later state can leak."""
    stream = Mbp10FeatureStream(futures_identity=_identity())
    baseline = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    stream.update(_events(baseline))
    future = _two_level_snapshot(1, 101, 3_000, bid0=(101, 11), ask0=(102, 8))
    stale = _two_level_snapshot(2, 102, 500, bid0=(102, 12), ask0=(103, 8))
    with pytest.raises(ValueError, match="availability"):
        stream.update(_events(future, stale))
    recovery = _two_level_snapshot(3, 103, 1_500, bid0=(100, 10), ask0=(102, 8))
    recovered = stream.update(_events(recovery))
    assert recovered.iloc[0]["ofi_bid"] == 0


def test_mbp10_build_and_stream_require_futures_identity() -> None:
    """Futures microstructure features fail closed without transformation identity."""
    rows = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    events = _events(rows)
    with pytest.raises(ValueError, match="requires futures_identity"):
        build_mbp10_features(events)
    with pytest.raises(ValueError, match="requires futures_identity"):
        Mbp10FeatureStream()
    invalid_identity = cast(FuturesFeatureIdentity, object())
    with pytest.raises(ValueError, match="FuturesFeatureIdentity"):
        build_mbp10_features(events, futures_identity=invalid_identity)
    with pytest.raises(ValueError, match="FuturesFeatureIdentity"):
        Mbp10FeatureStream(futures_identity=invalid_identity)


def test_mbp10_output_persists_identity_components_digest_and_version() -> None:
    """Each output row preserves the full futures identity and feature version."""
    rows = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    identity = _identity()
    result = build_mbp10_features(_events(rows), futures_identity=identity)
    repeated = build_mbp10_features(_events(rows), futures_identity=identity)
    assert result.iloc[0]["futures_identity"] == identity.to_metadata()
    assert repeated.iloc[0]["futures_identity"] == result.iloc[0]["futures_identity"]
    assert result.iloc[0]["feature_version"] == MBP10_FEATURE_VERSION


def test_mbp10_output_identity_digest_changes_with_each_component() -> None:
    """Changing any mapping, calendar, rule, or ledger component changes output identity."""
    rows = _two_level_snapshot(0, 100, 1_000, bid0=(100, 10), ask0=(102, 8))
    events = _events(rows)
    identity = _identity()
    baseline = build_mbp10_features(events, futures_identity=identity).iloc[0]
    baseline_digest = baseline["futures_identity"]["content_sha256"]
    variants = (
        replace(identity, contract_mapping_sha256="e" * 64),
        replace(identity, calendar_revision_sha256="e" * 64),
        replace(identity, roll_rule_id="fixture:calendar-roll.v2"),
        replace(identity, roll_rule_sha256="e" * 64),
        replace(identity, roll_ledger_sha256="e" * 64),
    )
    for changed in variants:
        changed_row = build_mbp10_features(events, futures_identity=changed).iloc[0]
        assert changed_row["futures_identity"] == changed.to_metadata()
        assert changed_row["futures_identity"]["content_sha256"] != baseline_digest
        assert changed_row["feature_version"] == baseline["feature_version"]
