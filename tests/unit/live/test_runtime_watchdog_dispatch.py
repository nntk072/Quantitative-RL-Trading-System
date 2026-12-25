"""Runtime boundary checks for typed entry health admission."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from live.contract.value_objects import DispatchAction, Side
from live.operability.watchdog import (
    DriftStatus,
    HealthSnapshot,
    TimedEvidence,
    WatchdogPolicy,
)
from tests.unit.live.test_contract_coverage import (
    NOW,
    _broker,
    _market_intent,
    _quote_at,
    _runtime,
)


def _submit_time(now_ns: int = NOW) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=now_ns // 1_000)


def _health(
    *,
    now_ns: int = NOW,
    observed_at: datetime | None = None,
    evaluated_at: datetime | None = None,
) -> HealthSnapshot:
    now = evaluated_at or _submit_time(now_ns)
    observed = observed_at or now
    return HealthSnapshot(
        now,
        TimedEvidence("broker/test", True, observed),
        TimedEvidence("feed/test", True, observed),
        TimedEvidence("oms/test", True, observed),
        False,
        DriftStatus.HEALTHY,
    )


POLICY = WatchdogPolicy(2, 2, 2)


@pytest.mark.parametrize(
    ("snapshot", "policy", "reason"),
    [
        (None, POLICY, "watchdog_evidence_missing"),
        (
            _health(observed_at=_submit_time() - timedelta(seconds=20)),
            POLICY,
            "watchdog_blocked_entry",
        ),
    ],
)
def test_entry_health_failure_refuses_before_broker_submit(
    tmp_path, snapshot, policy, reason
) -> None:
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)

    result = runtime.submit(
        _market_intent(),
        NOW,
        dispatch_action=DispatchAction.ENTRY,
        health_snapshot=snapshot,
        watchdog_policy=policy,
    )

    assert result.outcome == "refused"
    assert result.reason.startswith(reason)
    assert not broker._orders
    assert runtime.log.records[-1].kind == "refused"
    assert runtime.log.records[-1].payload["reason"] == result.reason


@pytest.mark.parametrize(
    ("snapshot", "reason"),
    [
        (_health(evaluated_at=_submit_time() + timedelta(seconds=1)), "watchdog_snapshot_future"),
        (_health(evaluated_at=_submit_time() - timedelta(seconds=3)), "watchdog_snapshot_stale"),
        (
            _health(observed_at=_submit_time() - timedelta(seconds=3)),
            "watchdog_blocked_entry",
        ),
    ],
)
def test_entry_snapshot_and_evidence_are_fresh_at_submit_time(tmp_path, snapshot, reason) -> None:
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)

    result = runtime.submit(
        _market_intent(),
        NOW,
        dispatch_action=DispatchAction.ENTRY,
        health_snapshot=snapshot,
        watchdog_policy=POLICY,
    )

    assert result.outcome == "refused"
    assert result.reason.startswith(reason)
    assert not broker._orders


def test_missing_action_classification_fails_closed(tmp_path) -> None:
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    result = runtime.submit(_market_intent(), NOW)
    assert result.reason == "dispatch_action_unclassified"
    assert not broker._orders
    refused = [record for record in runtime.log.records if record.kind == "refused"]
    assert len(refused) == 1
    assert refused[0].payload["reason"] == "dispatch_action_unclassified"


def test_ordinary_entry_cannot_claim_exit_to_bypass_watchdog(tmp_path) -> None:
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)

    result = runtime.submit(_market_intent(), NOW, dispatch_action=DispatchAction.EXIT)

    assert result.outcome == "refused"
    assert result.reason == "dispatch_position_not_open"
    assert not broker._orders
    assert runtime.log.records[-1].kind == "refused"


@pytest.mark.parametrize(
    ("action", "lots", "protective"),
    [
        (DispatchAction.EXIT, 2, False),
        (DispatchAction.REDUCE_ONLY, 1, False),
        (DispatchAction.PROTECTION, 1, True),
    ],
)
def test_reconciled_reducing_orders_keep_non_entry_admission(
    tmp_path, action, lots, protective
) -> None:
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.state.local_net_lots["US100"] = 2
    broker._positions["US100"] = 2
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)

    intent = _market_intent("reduce", Side.SELL)
    intent = replace(intent, lots=lots, protective=protective)
    result = runtime.submit(intent, NOW, dispatch_action=action)

    assert result.outcome == "sent"
    assert broker._orders


@pytest.mark.parametrize(
    ("action", "lots", "protective", "reason"),
    [
        (DispatchAction.PROTECTION, 1, False, "protective_intent_required"),
        (DispatchAction.PROTECTION, 3, True, "protective_quantity_exceeds_position"),
        (DispatchAction.REDUCE_ONLY, 2, False, "reduce_only_quantity_must_be_partial"),
        (DispatchAction.EXIT, 1, False, "exit_quantity_must_flatten_position"),
        (DispatchAction.CANCEL, 1, False, "cancel_requires_cancel_api"),
    ],
)
def test_non_entry_action_requires_matching_order_semantics(
    tmp_path, action, lots, protective, reason
) -> None:
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.state.local_net_lots["US100"] = 2
    broker._positions["US100"] = 2
    runtime.process(NOW)
    intent = _market_intent("invalid", Side.SELL)
    intent = replace(intent, lots=lots, protective=protective)

    result = runtime.submit(intent, NOW, dispatch_action=action)

    assert result.outcome == "refused"
    assert result.reason == reason
    assert not broker._orders
    assert runtime.log.records[-1].kind == "refused"
