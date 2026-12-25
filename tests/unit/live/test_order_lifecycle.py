"""Scoped broker lifecycle and reconciliation contracts."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest

from live.contract.orders import OcoChildLifecycle, OrderError, OrderRecord, OrderState
from live.contract.reconcile import BrokerSnapshot, SnapshotPart, reconcile_snapshot
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    Execution,
    OrderIntent,
    OrderKind,
    PositionSnapshot,
    Side,
)

SCOPE = BrokerScope("venue", "account")
NOW = 10


def _protective_order(child_id: str, parent_id: str, lots: int) -> OrderRecord:
    intent = OrderIntent(
        child_id,
        "MES",
        Side.SELL,
        OrderKind.LIMIT,
        lots,
        100,
        NOW,
        scope=SCOPE,
        parent_order_id=parent_id,
        protective=True,
    )
    return OrderRecord(intent, OrderState.ACKED, broker_order_id=f"broker-{child_id}")


def _protective_fill(child: OrderRecord, execution_id: str, lots: int, sequence: int) -> Execution:
    return Execution(
        execution_id,
        f"broker-{child.intent.client_order_id}",
        child.intent.client_order_id,
        Side.SELL,
        lots,
        99,
        NOW + sequence,
        NOW + sequence,
        sequence,
        scope=SCOPE,
        symbol="MES",
    )


@pytest.mark.parametrize("filled_role", ["target", "stop"])
def test_oco_partial_child_fill_requests_sibling_resize_from_actual_fill(
    filled_role: str,
) -> None:
    target = _protective_order("position-1:target:1", "position-1", 2)
    stop = _protective_order("position-1:stop:1", "position-1", 2)
    group = OcoChildLifecycle.from_filled_position("position-1", 2, target, stop)
    filled_child = target if filled_role == "target" else stop
    sibling = stop if filled_role == "target" else target

    assert group.record_fill(_protective_fill(filled_child, "execution-1", 1, 1))

    assert group.filled_position_lots == 2
    assert group.remaining_position_lots == 1
    assert filled_child.remaining_lots == 1
    assert sibling.state is OrderState.PENDING_CANCEL
    assert group.desired_lots_by_child[sibling.intent.client_order_id] == 1
    assert group.pending_cancel_child_ids == (sibling.intent.client_order_id,)


def test_oco_fill_after_cancel_ack_resizes_replacement_in_stable_event_order() -> None:
    target = _protective_order("position-2:target:1", "position-2", 3)
    stop = _protective_order("position-2:stop:1", "position-2", 3)
    group = OcoChildLifecycle.from_filled_position("position-2", 3, target, stop)

    assert group.record_fill(_protective_fill(target, "target-fill-1", 1, 1))
    assert group.acknowledge_cancel(stop.intent.client_order_id, epoch=0, sequence=2)
    assert stop.state is OrderState.CANCELED
    assert group.replacement_lots_by_role["stop"] == 2

    replacement = _protective_order("position-2:stop:2", "position-2", 2)
    group.register_replacement("stop", replacement)
    assert group.active_child_ids["stop"] == replacement.intent.client_order_id

    late_fill = _protective_fill(stop, "stop-late-fill", 1, 3)
    assert group.record_fill(late_fill)
    assert stop.state is OrderState.CANCELED
    assert stop.filled_lots == 1
    assert group.remaining_position_lots == 1
    assert replacement.state is OrderState.PENDING_CANCEL
    assert target.state is OrderState.PENDING_CANCEL
    assert group.desired_lots_by_child[replacement.intent.client_order_id] == 1
    assert group.desired_lots_by_child[target.intent.client_order_id] == 1

    assert not group.record_fill(late_fill)
    assert not group.record_fill(_protective_fill(target, "stale-target-fill", 1, 2))
    with pytest.raises(OrderError, match="remaining position quantity"):
        group.record_fill(_protective_fill(stop, "over-close", 2, 4))
    assert group.remaining_position_lots == 1
    assert group.acknowledge_cancel(replacement.intent.client_order_id, epoch=0, sequence=4)
    assert group.acknowledge_cancel(target.intent.client_order_id, epoch=0, sequence=5)
    assert group.replacement_lots_by_role == {"stop": 1, "target": 1}


def test_oco_rejects_children_not_sized_to_the_actual_position_fill() -> None:
    target = _protective_order("position-3:target:1", "position-3", 3)
    stop = _protective_order("position-3:stop:1", "position-3", 2)

    with pytest.raises(OrderError, match="actual fill"):
        OcoChildLifecycle.from_filled_position("position-3", 3, target, stop)


def test_fill_with_wrong_account_or_instrument_leaves_order_unchanged() -> None:
    intent = OrderIntent("i", "MES", Side.BUY, OrderKind.MARKET, 2, None, NOW, scope=SCOPE)
    order = OrderRecord(intent, OrderState.SENT)
    fill = Execution("e", "b", "i", Side.BUY, 1, 100, NOW, NOW, 1, scope=SCOPE, symbol="MES")
    with pytest.raises(OrderError, match="account or venue"):
        order.apply_execution(replace(fill, scope=BrokerScope("venue", "other")))
    with pytest.raises(OrderError, match="instrument"):
        order.apply_execution(replace(fill, symbol="ES"))
    with pytest.raises(OrderError, match="quantity"):
        order.apply_execution(replace(fill, lots=-1))
    assert order.remaining_lots == intent.lots
    assert order.executions == set()


def test_empty_snapshot_requires_every_completion_account_and_verified_protection() -> None:
    complete = BrokerSnapshot(
        "request",
        SCOPE,
        NOW,
        NOW,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, NOW, NOW, scope=SCOPE),
        protection_verified=True,
    )
    assert reconcile_snapshot(complete, SCOPE, {}, {}, set()).clean
    truncated = replace(complete, complete=complete.complete - {SnapshotPart.COMPLETED_ORDERS})
    assert reconcile_snapshot(truncated, SCOPE, {}, {}, set()).incomplete == ["completed_orders"]
    assert reconcile_snapshot(replace(complete, account=None), SCOPE, {}, {}, set()).incomplete == [
        "account_scope"
    ]
    assert not reconcile_snapshot(
        replace(complete, protection_verified=False), SCOPE, {}, {}, set()
    ).clean


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"request_id": " "}, "request_scope"),
        ({"history_from_ns": True}, "history_window"),
        ({"as_of_ns": True}, "history_window"),
        ({"execution_final_through_ns": True}, "execution_finality_watermark"),
        ({"protection_verified": 1}, "protection_status"),
        ({"complete": {SnapshotPart.ACCOUNT}}, "complete_malformed"),
        (
            {"account": AccountSnapshot(10_000, 10_000, True, NOW, scope=SCOPE)},
            "account_source_time",
        ),
        (
            {"account": AccountSnapshot(10_000, 10_000, cast(int, "10"), NOW, scope=SCOPE)},
            "account_source_time",
        ),
    ],
)
def test_snapshot_contract_fails_closed_on_malformed_types(changes, expected) -> None:
    snapshot = BrokerSnapshot(
        "request",
        SCOPE,
        NOW,
        NOW,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, NOW, NOW, scope=SCOPE),
        protection_verified=True,
    )
    malformed = replace(snapshot, **changes)
    errors = malformed.coverage_errors(SCOPE, NOW)
    assert expected in errors
    assert reconcile_snapshot(malformed, SCOPE, {}, {}, set()).incomplete


def test_snapshot_contract_rejects_bool_row_source_timestamp() -> None:
    snapshot = BrokerSnapshot(
        "request",
        SCOPE,
        0,
        1,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, True, 1, scope=SCOPE),
        protection_verified=True,
    )

    assert "account_source_time" in snapshot.coverage_errors(SCOPE, 0)
    assert reconcile_snapshot(snapshot, SCOPE, {}, {}, set()).incomplete


def test_snapshot_rejects_account_source_time_after_snapshot_as_of() -> None:
    snapshot = BrokerSnapshot(
        "request",
        SCOPE,
        NOW,
        NOW,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, NOW + 1, NOW + 1, scope=SCOPE),
        protection_verified=True,
    )

    assert snapshot.coverage_errors(SCOPE, NOW) == ["account_source_time"]


@pytest.mark.parametrize(
    ("position", "open_order", "completed_order", "expected_error"),
    [
        (
            PositionSnapshot("MES", 1, NOW + 1, NOW + 1, SCOPE),
            None,
            None,
            "position_source_time",
        ),
        (
            None,
            BrokerOrderReport("b", "i", "accepted", "", NOW + 1, NOW + 1, 1, SCOPE),
            None,
            "order_source_time",
        ),
        (
            None,
            None,
            BrokerOrderReport("b", "i", "canceled", "", NOW + 1, NOW + 1, 1, SCOPE),
            "order_source_time",
        ),
    ],
)
def test_snapshot_rejects_position_and_order_source_times_after_as_of(
    position: PositionSnapshot | None,
    open_order: BrokerOrderReport | None,
    completed_order: BrokerOrderReport | None,
    expected_error: str,
) -> None:
    snapshot = BrokerSnapshot(
        "request",
        SCOPE,
        NOW,
        NOW,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, NOW, NOW, scope=SCOPE),
        positions=(position,) if position is not None else (),
        open_orders=(open_order,) if open_order is not None else (),
        completed_orders=(completed_order,) if completed_order is not None else (),
        protection_verified=True,
    )

    assert expected_error in snapshot.coverage_errors(SCOPE, NOW)


def test_complete_absence_does_not_resolve_unknown_order_or_adopt_external_order() -> None:
    intent = OrderIntent("i", "MES", Side.BUY, OrderKind.MARKET, 1, None, NOW, scope=SCOPE)
    order = OrderRecord(intent, OrderState.UNKNOWN)
    external = BrokerOrderReport(
        "b", "external", "accepted", "", NOW, NOW, 1, scope=SCOPE, filled_lots=0
    )
    snapshot = BrokerSnapshot(
        "request",
        SCOPE,
        NOW,
        NOW,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, NOW, NOW, scope=SCOPE),
        open_orders=(external,),
        protection_verified=True,
    )
    result = reconcile_snapshot(snapshot, SCOPE, {"i": order}, {}, set())
    assert result.order_issues == ["external_order:external", "missing_order:i"]
    assert not result.clean
    assert order.state is OrderState.UNKNOWN


@pytest.mark.parametrize(
    ("final_through_ns", "clean"),
    [(None, False), (NOW - 1, False), (NOW, True)],
)
def test_canceled_order_requires_execution_finality_through_snapshot_as_of(
    final_through_ns: int | None, clean: bool
) -> None:
    intent = OrderIntent("i", "MES", Side.BUY, OrderKind.MARKET, 1, None, NOW, scope=SCOPE)
    order = OrderRecord(intent, OrderState.CANCELED, broker_order_id="b")
    report = BrokerOrderReport("b", "i", "canceled", "", NOW, NOW, 1, SCOPE, filled_lots=0)
    snapshot = BrokerSnapshot(
        "request",
        SCOPE,
        NOW,
        NOW,
        frozenset(SnapshotPart),
        account=AccountSnapshot(10_000, 10_000, NOW, NOW, scope=SCOPE),
        completed_orders=(report,),
        protection_verified=True,
        execution_final_through_ns=final_through_ns,
    )

    result = reconcile_snapshot(snapshot, SCOPE, {"i": order}, {}, set())

    assert result.clean is clean
    assert ("execution_finality" in result.incomplete) is (not clean)
