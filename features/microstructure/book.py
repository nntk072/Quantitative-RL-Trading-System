"""Opt-in causal microstructure features from complete Databento MBP-10 snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pyarrow as pa

from features.input_view import FuturesFeatureIdentity
from market_data.event_schemas import (
    DEPTH_EVENT_SCHEMA,
    DEPTH_EVENT_SCHEMA_ID,
    validate_depth_events,
)

MBP10_FEATURE_VERSION = "mbp10_microstructure_v1"
MBP10_LEVELS = 10
_IDENTITY_FIELDS = ("instrument_id", "source_id", "channel_id")
_FEATURE_COLUMNS = (
    "feature_version",
    "futures_identity",
    *_IDENTITY_FIELDS,
    "source_sequence",
    "event_index",
    "event_time_ns",
    "available_at_ns",
    "ofi_bid",
    "ofi_ask",
    "microprice_ticks",
    "microprice_missing",
    *(
        column
        for level in range(MBP10_LEVELS)
        for column in (
            f"bid_price_ticks_{level}",
            f"bid_quantity_{level}",
            f"ask_price_ticks_{level}",
            f"ask_quantity_{level}",
            f"mlofi_bid_{level}",
            f"mlofi_bid_missing_{level}",
            f"mlofi_ask_{level}",
            f"mlofi_ask_missing_{level}",
        )
    ),
)


@dataclass
class _StreamState:
    """Last complete snapshot for one instrument/source/channel stream."""

    previous: dict[str, dict[int, tuple[int, int]]] | None = None
    last_order: tuple[int, int, int] | None = None


def _record_group_key(row: dict[str, Any]) -> tuple[str, str, str, int]:
    """Identify a normalized source record within its isolated stream.

    Args:
        row: One normalized MBP-10 depth event containing instrument, source, channel, and index.

    Returns:
        Instrument, source, channel, and 32-event source-record index tuple.
    """
    record_index = int(row["event_index"]) // 32
    return (
        str(row["instrument_id"]),
        str(row["source_id"]),
        str(row["channel_id"]),
        record_index,
    )


def _validate_snapshot_group(group: list[dict[str, Any]]) -> None:
    """Require one MBP snapshot or reset record with shared source metadata.

    Args:
        group: Rows sharing one instrument, source, channel, and 32-event record index.

    Returns:
        ``None`` after validating row clocks, source sequence, record type, slots, and book shape.

    Raises:
        ValueError: If rows do not form one complete snapshot or one valid reset record.
    """
    first = group[0]
    for field_name in (
        "_event_time_ns",
        "_received_at_ns",
        "_available_at_ns",
        "source_flags",
    ):
        if any(row[field_name] != first[field_name] for row in group):
            raise ValueError("MBP-10 source-record rows must share clocks and source flags")
    if any(row["source_sequence"] != first["source_sequence"] for row in group):
        raise ValueError("MBP-10 source-record rows must share a source sequence")
    record_types = {row["record_type"] for row in group}
    if record_types == {"reset"}:
        if len(group) != 1:
            raise ValueError("an MBP-10 reset record must contain exactly one reset row")
        if int(first["event_index"]) % 32 not in {0, 1}:
            raise ValueError("MBP-10 reset event index is outside the source-record slot")
        return
    if record_types != {"snapshot"}:
        raise ValueError("MBP-10 features accept only complete snapshot or reset records")
    sides: dict[str, dict[int, tuple[int, int]]] = {"bid": {}, "ask": {}}
    group_base = int(first["event_index"]) // 32 * 32
    for row in group:
        event_offset = int(row["event_index"]) - group_base
        if row["order_id"] is not None:
            raise ValueError("MBP-10 aggregate snapshots must not carry order IDs")
        level = row["level"]
        if type(level) is not int or not 0 <= level < MBP10_LEVELS:
            raise ValueError("MBP-10 snapshot level must be in [0, 9]")
        side = str(row["side"])
        expected_offset = 1 + 2 * level + (0 if side == "bid" else 1)
        if event_offset != expected_offset:
            raise ValueError("MBP-10 snapshot event index does not match its level and side slot")
        if level in sides[side]:
            raise ValueError("MBP-10 snapshot repeats a side and level")
        sides[side][level] = (int(row["price_ticks"]), int(row["quantity"]))
    if sides["bid"] and sides["ask"] and sides["bid"][0][0] > sides["ask"][0][0]:
        raise ValueError("MBP-10 snapshot is crossed at the best level")


def _ordered_groups(events: pa.Table) -> list[list[dict[str, Any]]]:
    """Validate depth events and order complete MBP source records by availability.

    Args:
        events: Arrow table using the registered depth-event schema.

    Returns:
        Validated source-record groups ordered by availability, source, channel, sequence,
        record index, and instrument.

    Raises:
        ValueError: If the table schema, rows, channel, or grouped source-record contract is invalid.
    """
    if events.schema != DEPTH_EVENT_SCHEMA:
        raise ValueError(f"depth events must use {DEPTH_EVENT_SCHEMA_ID}")
    problems = validate_depth_events(events)
    if problems:
        problem = problems[0]
        raise ValueError(f"invalid depth event at row {problem.row}: {problem.reason}")
    rows = events.to_pylist()
    if any("mbp-10" not in str(row["channel_id"]).lower() for row in rows):
        raise ValueError("MBP-10 features require the mbp-10 channel")
    available_values = [
        int(value) for value in events.column("available_at").cast(pa.int64()).to_pylist()
    ]
    event_values = [
        int(value) for value in events.column("event_time").cast(pa.int64()).to_pylist()
    ]
    received_values = [
        int(value) for value in events.column("received_at").cast(pa.int64()).to_pylist()
    ]
    for row, available_ns, event_ns, received_ns in zip(
        rows, available_values, event_values, received_values, strict=True
    ):
        row["_available_at_ns"] = available_ns
        row["_event_time_ns"] = event_ns
        row["_received_at_ns"] = received_ns
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_record_group_key(row), []).append(row)
    groups = list(grouped.values())
    for group in groups:
        _validate_snapshot_group(group)
    groups.sort(
        key=lambda group: (
            int(group[0]["_available_at_ns"]),
            str(group[0]["source_id"]),
            str(group[0]["channel_id"]),
            int(group[0]["source_sequence"]),
            int(group[0]["event_index"]) // 32,
            str(group[0]["instrument_id"]),
        )
    )
    return groups


def _snapshot(group: list[dict[str, Any]]) -> dict[str, dict[int, tuple[int, int]]]:
    """Return each side's level-indexed integer-tick book.

    Args:
        group: Validated snapshot rows for one MBP-10 source record.

    Returns:
        Mapping from bid/ask side to populated levels and their integer tick-price and quantity.
    """
    book: dict[str, dict[int, tuple[int, int]]] = {"bid": {}, "ask": {}}
    for row in group:
        book[str(row["side"])][int(row["level"])] = (
            int(row["price_ticks"]),
            int(row["quantity"]),
        )
    return book


def _ofi_contribution(
    current: tuple[int, int] | None,
    previous: tuple[int, int] | None,
    *,
    bid: bool,
) -> int | None:
    """Compute one plan-defined rank-aligned OFI contribution.

    Args:
        current: Current level's integer tick price and displayed quantity, if populated.
        previous: Prior snapshot's same-rank price and quantity, if populated.
        bid: Whether to apply the bid-side sign rule; ``False`` applies the ask-side rule.

    Returns:
        Signed displayed-quantity contribution, or ``None`` when either snapshot lacks the level.
    """
    if current is None or previous is None:
        return None
    price, quantity = current
    previous_price, previous_quantity = previous
    if bid:
        return (quantity if price >= previous_price else 0) - (
            previous_quantity if price <= previous_price else 0
        )
    return -(quantity if price <= previous_price else 0) + (
        previous_quantity if price >= previous_price else 0
    )


def _base_row(
    group: list[dict[str, Any]], futures_identity: FuturesFeatureIdentity
) -> dict[str, Any]:
    """Create common identity, version, clock, and missing-value fields.

    Args:
        group: Validated snapshot or reset group used for source identity and clocks.
        futures_identity: Resolved contract, calendar, roll-rule, and ledger identity for this build.

    Returns:
        Base output row with identity metadata and unset book-derived values marked missing.
    """
    first = group[0]
    output: dict[str, Any] = {
        "feature_version": MBP10_FEATURE_VERSION,
        "futures_identity": futures_identity.to_metadata(),
        **{name: first[name] for name in _IDENTITY_FIELDS},
        "source_sequence": int(first["source_sequence"]),
        "event_index": int(first["event_index"]) // 32 * 32,
        "event_time_ns": int(first["_event_time_ns"]),
        "available_at_ns": int(first["_available_at_ns"]),
        "ofi_bid": float("nan"),
        "ofi_ask": float("nan"),
        "microprice_ticks": float("nan"),
        "microprice_missing": True,
    }
    return output


def _reset_row(
    group: list[dict[str, Any]], futures_identity: FuturesFeatureIdentity
) -> dict[str, Any]:
    """Return an all-missing feature row for a reset event.

    Args:
        group: Validated reset record that invalidates the prior book state.
        futures_identity: Resolved futures identity to persist with the output row.

    Returns:
        Versioned reset row with all book values missing and all level masks set.
    """
    output = _base_row(group, futures_identity)
    for level in range(MBP10_LEVELS):
        output[f"bid_price_ticks_{level}"] = float("nan")
        output[f"bid_quantity_{level}"] = float("nan")
        output[f"ask_price_ticks_{level}"] = float("nan")
        output[f"ask_quantity_{level}"] = float("nan")
        output[f"mlofi_bid_{level}"] = float("nan")
        output[f"mlofi_ask_{level}"] = float("nan")
        output[f"mlofi_bid_missing_{level}"] = True
        output[f"mlofi_ask_missing_{level}"] = True
    return output


def _snapshot_row(
    group: list[dict[str, Any]],
    previous: dict[str, dict[int, tuple[int, int]]] | None,
    futures_identity: FuturesFeatureIdentity,
) -> tuple[dict[str, Any], dict[str, dict[int, tuple[int, int]]]]:
    """Build one feature row from a complete snapshot and previous snapshot state.

    Args:
        group: Validated snapshot group with up to ten displayed levels per side.
        previous: Prior complete book state for this instrument/source/channel, or ``None``.
        futures_identity: Resolved futures identity to persist with the output row.

    Returns:
        Feature row with OFI, normalized per-level MLOFI, microprice, and masks, together with the
        current integer-tick book for the next snapshot.
    """
    current = _snapshot(group)
    output = _base_row(group, futures_identity)
    bid_deltas: list[int] = []
    ask_deltas: list[int] = []
    bid_depth = sum(quantity for _, quantity in current["bid"].values())
    ask_depth = sum(quantity for _, quantity in current["ask"].values())
    for level in range(MBP10_LEVELS):
        bid = current["bid"].get(level)
        ask = current["ask"].get(level)
        previous_bid = previous["bid"].get(level) if previous is not None else None
        previous_ask = previous["ask"].get(level) if previous is not None else None
        output[f"bid_price_ticks_{level}"] = bid[0] if bid is not None else float("nan")
        output[f"bid_quantity_{level}"] = bid[1] if bid is not None else float("nan")
        output[f"ask_price_ticks_{level}"] = ask[0] if ask is not None else float("nan")
        output[f"ask_quantity_{level}"] = ask[1] if ask is not None else float("nan")
        bid_delta = _ofi_contribution(bid, previous_bid, bid=True)
        ask_delta = _ofi_contribution(ask, previous_ask, bid=False)
        if bid_delta is not None:
            bid_deltas.append(bid_delta)
        if ask_delta is not None:
            ask_deltas.append(ask_delta)
        bid_missing = bid is None or bid_delta is None or bid_depth <= 0
        ask_missing = ask is None or ask_delta is None or ask_depth <= 0
        output[f"mlofi_bid_missing_{level}"] = bid_missing
        output[f"mlofi_ask_missing_{level}"] = ask_missing
        output[f"mlofi_bid_{level}"] = (
            bid_delta / bid_depth if not bid_missing and bid_delta is not None else float("nan")
        )
        output[f"mlofi_ask_{level}"] = (
            ask_delta / ask_depth if not ask_missing and ask_delta is not None else float("nan")
        )
    if bid_deltas:
        output["ofi_bid"] = float(sum(bid_deltas))
    if ask_deltas:
        output["ofi_ask"] = float(sum(ask_deltas))
    best_bid = current["bid"].get(0)
    best_ask = current["ask"].get(0)
    if best_bid is not None and best_ask is not None:
        total_size = best_bid[1] + best_ask[1]
        if total_size > 0:
            numerator = best_ask[0] * best_bid[1] + best_bid[0] * best_ask[1]
            output["microprice_ticks"] = numerator / total_size
            output["microprice_missing"] = False
    return output, current


@dataclass
class Mbp10FeatureStream:
    """Incremental state for complete, ordered MBP-10 source-record groups.

    Each update call must contain complete source-record groups. Results are published only after
    every row in each group has been validated and applied atomically.
    """

    futures_identity: FuturesFeatureIdentity | None = None
    _states: dict[tuple[str, str, str, str], _StreamState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Require the verified futures identity used by all output rows."""
        if not isinstance(self.futures_identity, FuturesFeatureIdentity):
            raise ValueError(
                "The MBP-10 transformation requires futures_identity of type FuturesFeatureIdentity"
            )

    def update(self, events: pa.Table) -> pd.DataFrame:
        """Apply complete snapshot/reset groups and return one feature row per group.

        Args:
            events: Depth events containing only complete MBP-10 source-record groups.

        Returns:
            Versioned feature rows ordered by availability.

        Raises:
            ValueError: If rows are malformed, deltas, MBO rows, or non-MBP-10 channels.
        """
        groups = _ordered_groups(events)
        identity = self.futures_identity
        if not isinstance(identity, FuturesFeatureIdentity):
            raise ValueError(
                "The MBP-10 transformation requires futures_identity of type FuturesFeatureIdentity"
            )
        identity_digest = identity.content_sha256
        candidate_orders: dict[tuple[str, str, str, str], tuple[int, int, int]] = {}
        for group in groups:
            first = group[0]
            stream_identity = (
                str(first["instrument_id"]),
                str(first["source_id"]),
                str(first["channel_id"]),
                identity_digest,
            )
            state = self._states.get(stream_identity)
            previous_order = candidate_orders.get(
                stream_identity, state.last_order if state is not None else None
            )
            order = (
                int(first["_available_at_ns"]),
                int(first["source_sequence"]),
                int(first["event_index"]) // 32,
            )
            if previous_order is not None and order <= previous_order:
                raise ValueError("MBP-10 stream updates must be strictly ordered by availability")
            candidate_orders[stream_identity] = order
        results: list[dict[str, Any]] = []
        for group in groups:
            first = group[0]
            stream_identity = (
                str(first["instrument_id"]),
                str(first["source_id"]),
                str(first["channel_id"]),
                identity_digest,
            )
            state = self._states.setdefault(stream_identity, _StreamState())
            order = (
                int(first["_available_at_ns"]),
                int(first["source_sequence"]),
                int(first["event_index"]) // 32,
            )
            state.last_order = order
            if first["record_type"] == "reset":
                state.previous = None
                results.append(_reset_row(group, identity))
            else:
                row, state.previous = _snapshot_row(group, state.previous, identity)
                results.append(row)
        frame = pd.DataFrame(results, columns=_FEATURE_COLUMNS)
        for side in ("bid", "ask"):
            for level in range(MBP10_LEVELS):
                for suffix in ("price_ticks", "quantity"):
                    column = f"{side}_{suffix}_{level}"
                    frame[column] = pd.Series(frame[column], dtype=object)
        return frame


def build_mbp10_features(
    events: pa.Table,
    *,
    futures_identity: FuturesFeatureIdentity | None = None,
) -> pd.DataFrame:
    """Build an opt-in feature frame from complete MBP-10 snapshot and reset events.

    This transform does not infer MBO state, traded volume, or bar activity. Callers must supply
    complete normalized source-record rows and propagate these opt-in features only through a
    separately identity-validated futures feature build.

    Args:
        events: Arrow depth-event table grouped by the Databento MBP-10 record index.
        futures_identity: Contract mapping, selected calendar revision, roll rule, and ledger digest.

    Returns:
        Versioned DataFrame with one row per atomic snapshot/reset and explicit missing masks.

    Raises:
        ValueError: If the table is malformed or contains deltas, MBO rows, or other channels.
    """
    if not isinstance(futures_identity, FuturesFeatureIdentity):
        raise ValueError(
            "The MBP-10 transformation requires futures_identity of type FuturesFeatureIdentity"
        )
    return Mbp10FeatureStream(futures_identity=futures_identity).update(events)


__all__ = ["MBP10_FEATURE_VERSION", "Mbp10FeatureStream", "build_mbp10_features"]
