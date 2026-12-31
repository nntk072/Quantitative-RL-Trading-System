"""Source-record validation for complete MBP snapshot groups."""

from __future__ import annotations

from typing import Any

import pytest

from features.microstructure.book import _validate_snapshot_group


def _snapshot() -> list[dict[str, Any]]:
    base = {
        "_event_time_ns": 10,
        "_received_at_ns": 11,
        "_available_at_ns": 12,
        "source_flags": 0,
        "source_sequence": 1,
        "record_type": "snapshot",
        "order_id": None,
        "level": 0,
        "quantity": 3,
    }
    return [
        {**base, "event_index": 1, "side": "bid", "price_ticks": 100},
        {**base, "event_index": 2, "side": "ask", "price_ticks": 101},
    ]


def test_snapshot_group_requires_shared_clocks_and_sequence() -> None:
    group = _snapshot()
    _validate_snapshot_group(group)
    group[1]["_available_at_ns"] = 13
    with pytest.raises(ValueError, match="share clocks"):
        _validate_snapshot_group(group)
    group = _snapshot()
    group[1]["source_sequence"] = 2
    with pytest.raises(ValueError, match="share a source sequence"):
        _validate_snapshot_group(group)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"order_id": "order"}, "order IDs"),
        ({"level": 10}, "level must be"),
        ({"event_index": 4}, "index does not match"),
        ({"price_ticks": 99}, "crossed"),
        ({"record_type": "delta"}, "complete snapshot"),
    ],
)
def test_snapshot_group_refuses_invalid_book_records(changes: dict[str, Any], message: str) -> None:
    group = _snapshot()
    group[1].update(changes)
    with pytest.raises(ValueError, match=message):
        _validate_snapshot_group(group)


def test_reset_group_has_exactly_one_row_in_a_valid_slot() -> None:
    reset = {**_snapshot()[0], "record_type": "reset", "event_index": 0}
    _validate_snapshot_group([reset])
    with pytest.raises(ValueError, match="exactly one"):
        _validate_snapshot_group([reset, reset])
    with pytest.raises(ValueError, match="outside"):
        _validate_snapshot_group([{**reset, "event_index": 4}])
