"""Unit tests for the live execution contract: value objects, orders, log, gate, broker, runtime.

Every test runs against the real contract classes. The only stand-in is the scripted mock broker,
which the contract itself ships for paper operation; ``_InjectingBroker`` adds injected reports and
fills to it so the runtime's defensive branches can be reached without a live connection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest

from configuration import load_config, merge_config_overlay
from live.contract.broker import BrokerAdapter, BrokerError
from live.contract.event_log import EventLog, EventLogError
from live.contract.mock_broker import MockBroker
from live.contract.orders import TERMINAL, OrderError, OrderRecord, OrderState
from live.contract.reconcile import (
    BrokerSnapshot,
    PositionMismatch,
    ReconciliationReport,
    SnapshotPart,
    reconcile,
)
from live.contract.risk_gate import ADMITTED, GateDecision, RiskGate, RiskLimits
from live.contract.runtime import LiveExecutionRuntime, OwnershipError
from live.contract.value_objects import (
    AccountSnapshot,
    BrokerOrderReport,
    BrokerScope,
    DispatchAction,
    Execution,
    FuturesAdmissionBinding,
    MarketQuote,
    OrderIntent,
    OrderKind,
    PositionSnapshot,
    Side,
)
from live.control_plane.oms import DispatchResult
from live.operability.halt import EmergencyHalt
from live.operability.watchdog import (
    DriftStatus,
    HealthSnapshot,
    TimedEvidence,
    WatchdogPolicy,
)
from trading.account.limits import FuturesAccountPolicy, FuturesAccountView
from trading.risk.contracts import FuturesOrderRisk, decide_futures_entry

NOW = 1_000_000_000_000_000
FAR_NS = 10**18


def _intent_fields(**overrides: Any) -> OrderIntent:
    """Build a market buy intent with overrides applied."""
    base = OrderIntent("c1", "US100", Side.BUY, OrderKind.MARKET, 1, None, NOW)
    return replace(base, **overrides)


# --- value objects and protocol surface -------------------------------------------------------


def _order_state(runtime: LiveExecutionRuntime, client_order_id: str) -> OrderState:
    """Read one order state through a call, so type narrowing from earlier asserts does not apply.

    Args:
        runtime: Runtime that owns the order.
        client_order_id: Client identifier of the order.

    Returns:
        The current state of the order.
    """
    return runtime.state.orders[client_order_id].state


def test_value_objects_hold_fields_and_are_frozen() -> None:
    """Value objects keep their fields and refuse assignment."""
    intent = OrderIntent("c9", "US100", Side.SELL, OrderKind.LIMIT, 2, 105, NOW, expires_ns=7)
    assert (intent.side, intent.kind, intent.limit_ticks, intent.expires_ns) == (
        Side.SELL,
        OrderKind.LIMIT,
        105,
        7,
    )
    with pytest.raises(FrozenInstanceError):
        intent.lots = 3  # type: ignore[misc]
    quote = MarketQuote("US100", 100, 101, NOW, NOW + 1, 4)
    assert quote.receive_ns - quote.source_ns == 1
    fill = Execution("E1", "B1", None, Side.BUY, 1, 100, NOW, NOW, 2)
    assert fill.client_order_id is None
    report = BrokerOrderReport("B1", "c1", "accepted", "", NOW, NOW, 1)
    assert report.status == "accepted"
    assert PositionSnapshot("US100", -2, NOW, NOW).net_lots == -2
    assert AccountSnapshot(10, 9, NOW, NOW).equity_cents == 9


def test_enum_values_match_wire_strings() -> None:
    """Side and order kind use the lowercase wire strings the log stores."""
    assert Side("buy") is Side.BUY
    assert Side.SELL.value == "sell"
    assert OrderKind("limit") is OrderKind.LIMIT
    assert OrderKind.MARKET.value == "market"


def test_broker_error_is_a_runtime_error() -> None:
    """BrokerError is a RuntimeError and the mock satisfies the adapter protocol."""
    assert issubclass(BrokerError, RuntimeError)
    adapter: BrokerAdapter = MockBroker()
    assert adapter.heartbeat_ns() == 0


# --- reconciliation --------------------------------------------------------------------------


def test_reconcile_clean_when_positions_match() -> None:
    """Matching local and broker positions give a clean report."""
    report = reconcile({"US100": 2}, [PositionSnapshot("US100", 2, 0, 0)], [])
    assert report.clean
    assert report.mismatches == []


def test_reconcile_reports_each_mismatch_sorted_by_symbol() -> None:
    """Every differing symbol is reported, including one-sided symbols, in symbol order."""
    broker = [PositionSnapshot("US100", 1, 0, 0), PositionSnapshot("GER40", 3, 0, 0)]
    report = reconcile({"NQ": 1, "US100": 2}, broker, [])
    assert report.mismatches == [
        PositionMismatch("GER40", 0, 3),
        PositionMismatch("NQ", 1, 0),
        PositionMismatch("US100", 2, 1),
    ]
    assert not report.clean


def test_reconcile_orphans_are_sorted_and_make_report_unclean() -> None:
    """Orphan execution ids are sorted and any orphan makes the report unclean."""
    report = reconcile({}, [], ["E2", "E1"])
    assert report.orphan_execution_ids == ["E1", "E2"]
    assert not report.clean
    assert ReconciliationReport().clean


# --- order state machine ---------------------------------------------------------------------


def _order_intent(lots: int = 2, side: Side = Side.BUY) -> OrderIntent:
    """Build a limit intent for the order state tests."""
    return OrderIntent("c1", "US100", side, OrderKind.LIMIT, lots, 101, created_ns=1)


def _execution(
    execution_id: str, lots: int = 1, side: Side = Side.BUY, sequence: int = 5
) -> Execution:
    """Build a fill for the order state tests."""
    return Execution(execution_id, "B1", "c1", side, lots, 101, 1, 1, sequence)


def _sent_order(lots: int = 2) -> OrderRecord:
    """Return an order record already moved to ``sent``."""
    record = OrderRecord(intent=_order_intent(lots))
    record.transition(OrderState.SENT)
    return record


def test_transition_refuses_move_not_allowed_from_intent() -> None:
    """An intent order cannot jump straight to filled."""
    record = OrderRecord(intent=_order_intent())
    with pytest.raises(OrderError, match="c1: intent -> filled refused"):
        record.transition(OrderState.FILLED)


def test_transition_follows_allowed_path() -> None:
    """Intent to sent to acked is accepted in order."""
    record = OrderRecord(intent=_order_intent())
    record.transition(OrderState.SENT)
    record.transition(OrderState.ACKED)
    assert record.state is OrderState.ACKED


def test_duplicate_execution_id_is_applied_once() -> None:
    """A repeated execution id is a duplicate and changes nothing."""
    record = _sent_order()
    assert record.apply_execution(_execution("E1")) is True
    assert record.apply_execution(_execution("E1")) is False
    assert record.filled_lots == 1


def test_partial_fills_keep_partially_filled_state() -> None:
    """Two partial fills keep the order partially filled and track the highest sequence."""
    record = _sent_order(lots=3)
    record.apply_execution(_execution("E1"))
    record.apply_execution(_execution("E2", sequence=9))
    assert record.state is OrderState.PARTIALLY_FILLED
    assert record.filled_lots == 2
    assert record.last_sequence == 9


def test_full_fill_moves_to_filled() -> None:
    """Filling every lot moves the order to filled."""
    record = _sent_order(lots=2)
    record.apply_execution(_execution("E1"))
    assert record.apply_execution(_execution("E2")) is True
    assert record.state is OrderState.FILLED


def test_fill_after_cancel_updates_quantity_without_reopening_order() -> None:
    record = _sent_order()
    record.transition(OrderState.PENDING_CANCEL)
    assert record.apply_status(OrderState.CANCELED, 3)
    assert record.apply_execution(_execution("E1", sequence=2))
    assert record.state is OrderState.CANCELED
    assert record.filled_lots == 1
    assert record.remaining_lots == 1


def test_pending_cancel_survives_partial_fill_and_acknowledgement() -> None:
    record = _sent_order()
    record.transition(OrderState.PENDING_CANCEL)
    assert record.apply_execution(_execution("E1", sequence=99))
    assert record.state is OrderState.PENDING_CANCEL
    assert record.apply_status(OrderState.ACKED, 1)
    assert record.state is OrderState.PENDING_CANCEL
    assert record.apply_status(OrderState.CANCELED, 2)
    assert record.state.value == "canceled"


def test_new_report_epoch_accepts_reset_sequence() -> None:
    record = _sent_order()
    assert record.apply_status(OrderState.ACKED, 99, epoch=1)
    assert record.apply_status(OrderState.CANCELED, 1, epoch=2)
    assert not record.apply_status(OrderState.REJECTED, 100, epoch=1)


def test_fill_on_filled_order_is_an_overfill() -> None:
    """A new fill on an already filled order would overfill and is refused."""
    record = _sent_order(lots=1)
    record.apply_execution(_execution("E1"))
    with pytest.raises(OrderError, match="overfill"):
        record.apply_execution(_execution("E2"))


def test_fill_side_mismatch_is_refused() -> None:
    """A fill on the opposite side from the order is refused."""
    with pytest.raises(OrderError, match="side differs"):
        _sent_order().apply_execution(_execution("E1", side=Side.SELL))


def test_overfill_is_refused() -> None:
    """A fill larger than the remaining lots is refused."""
    with pytest.raises(OrderError, match="overfill"):
        _sent_order(lots=2).apply_execution(_execution("E1", lots=3))


def test_stale_or_duplicate_status_sequence_is_ignored() -> None:
    """A status whose sequence is not above the last applied one changes nothing."""
    record = _sent_order()
    assert record.apply_status(OrderState.ACKED, 3) is True
    assert record.apply_status(OrderState.ACKED, 3) is False
    assert record.apply_status(OrderState.PARTIALLY_FILLED, 2) is False
    assert record.state is OrderState.ACKED


def test_newer_contradictory_status_after_terminal_is_refused() -> None:
    """A newer broker fact cannot silently contradict terminal order state."""
    record = _sent_order()
    assert record.apply_status(OrderState.CANCELED, 1, "by client") is True
    with pytest.raises(OrderError, match="contradicts terminal"):
        record.apply_status(OrderState.ACKED, 5)
    assert record.apply_status(OrderState.CANCELED, 5) is False
    assert record.state is OrderState.CANCELED


def test_status_that_moves_backwards_is_refused() -> None:
    """An acknowledgement after an acknowledged order cannot move it back to sent."""
    record = _sent_order()
    assert record.apply_status(OrderState.ACKED, 1) is True
    with pytest.raises(OrderError, match="acked -> sent refused"):
        record.apply_status(OrderState.SENT, 2)


def test_status_records_reason_text() -> None:
    """A rejection stores the broker's reason text."""
    record = _sent_order()
    assert record.apply_status(OrderState.REJECTED, 1, "bad tick") is True
    assert record.reason == "bad tick"
    assert record.state is OrderState.REJECTED


def test_terminal_set_matches_state_machine() -> None:
    """The terminal set holds exactly the four end states."""
    assert (
        frozenset({OrderState.FILLED, OrderState.REJECTED, OrderState.CANCELED, OrderState.EXPIRED})
        == TERMINAL
    )


# --- event log -------------------------------------------------------------------------------


def test_append_creates_parent_and_reload_round_trips(tmp_path: Path) -> None:
    """Appends create the parent directory, survive a reload, and continue the sequence."""
    path = tmp_path / "nested" / "events.jsonl"
    log = EventLog(path)
    assert log.records == []
    first = log.append("intent", {"a": 1})
    second = log.append("fill", {"lots": 2})
    assert (first.seq, second.seq) == (0, 1)
    reloaded = EventLog(path)
    assert [(r.seq, r.kind, r.payload) for r in reloaded.records] == [
        (0, "intent", {"a": 1}),
        (1, "fill", {"lots": 2}),
    ]
    assert reloaded.append("status", {}).seq == 2


def test_empty_existing_file_loads_no_records(tmp_path: Path) -> None:
    """An existing empty file is a valid empty log."""
    path = tmp_path / "events.jsonl"
    path.write_text("", encoding="utf-8")
    assert EventLog(path).records == []


def test_truncated_tail_is_refused(tmp_path: Path) -> None:
    """A last record without its newline is treated as truncated and refused."""
    path = tmp_path / "events.jsonl"
    EventLog(path).append("intent", {"a": 1})
    path.write_text(path.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
    with pytest.raises(EventLogError, match="truncated"):
        EventLog(path)


def test_non_json_record_is_refused(tmp_path: Path) -> None:
    """A line that is not JSON refuses the load."""
    path = tmp_path / "events.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(EventLogError, match="record 0 is not JSON"):
        EventLog(path)


def test_record_with_unexpected_fields_is_refused(tmp_path: Path) -> None:
    """A record missing the checksum field is refused."""
    path = tmp_path / "events.jsonl"
    path.write_text('{"seq":0,"kind":"k","payload":{}}\n', encoding="utf-8")
    with pytest.raises(EventLogError, match="unexpected fields"):
        EventLog(path)


def test_out_of_sequence_record_is_refused(tmp_path: Path) -> None:
    """Records out of sequence order refuse the load."""
    path = tmp_path / "events.jsonl"
    log = EventLog(path)
    log.append("intent", {"a": 1})
    log.append("fill", {"b": 2})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    with pytest.raises(EventLogError, match="record 0 has sequence 1"):
        EventLog(path)


def test_checksum_mismatch_is_refused(tmp_path: Path) -> None:
    """A payload edited after writing fails its checksum."""
    path = tmp_path / "events.jsonl"
    EventLog(path).append("intent", {"a": 1})
    path.write_text(path.read_text(encoding="utf-8").replace('"a":1', '"a":2'), encoding="utf-8")
    with pytest.raises(EventLogError, match="fails its checksum"):
        EventLog(path)


# --- pre-send risk gate ----------------------------------------------------------------------


def _limits(**changes: int) -> RiskLimits:
    """Return the risk limits used by the gate tests, with overrides."""
    base = RiskLimits(
        max_lots=10,
        min_lots=1,
        max_quote_age_ns=1_000,
        max_clock_skew_ns=100,
        tick_size_ticks=5,
        max_orders_per_minute=2,
    )
    return replace(base, **changes)


def _quote(**changes: Any) -> MarketQuote:
    """Return a fresh US100 quote at NOW, with overrides."""
    base = MarketQuote("US100", 100, 105, NOW, NOW, 1)
    return replace(base, **changes)


def _futures_order_risk(
    policy: FuturesAccountPolicy,
    intent: OrderIntent | None = None,
    quote: MarketQuote | None = None,
    stop_risk_cents: int = 800,
) -> FuturesOrderRisk:
    """Bind the futures estimate to the exact intent and quote under test."""
    intent = intent or _intent_fields(symbol="SYN")
    quote = quote or MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    return FuturesOrderRisk(
        intent.client_order_id,
        intent.symbol,
        intent.lots,
        stop_risk_cents,
        side=intent.side.value,
        kind=intent.kind.value,
        limit_ticks=intent.limit_ticks,
        protective=intent.protective,
        quote_source_ns=quote.source_ns,
        quote_receive_ns=quote.receive_ns,
        quote_sequence=quote.sequence,
        quote_bid_ticks=quote.bid_ticks,
        quote_ask_ticks=quote.ask_ticks,
        policy_identity_sha256=policy.identity_sha256,
        instrument_mapping_sha256="2" * 64,
    )


@pytest.mark.parametrize(
    "name", ["max_lots", "min_lots", "max_quote_age_ns", "tick_size_ticks", "max_orders_per_minute"]
)
def test_gate_refuses_non_positive_limit(name: str) -> None:
    """Every positive-only limit is rejected when it is zero."""
    with pytest.raises(ValueError, match=name):
        RiskGate(_limits(**{name: 0}))


def test_gate_refuses_negative_clock_skew_but_accepts_zero() -> None:
    """Clock skew may be zero but not negative."""
    with pytest.raises(ValueError, match="must not be negative"):
        RiskGate(_limits(max_clock_skew_ns=-1))
    assert RiskGate(_limits(max_clock_skew_ns=0)).limits.max_clock_skew_ns == 0


def test_halt_and_resume_toggle_the_emergency_latch() -> None:
    """Halt blocks checks until resume clears it."""
    gate = RiskGate(_limits())
    gate.halt()
    assert gate.halted
    assert gate.check(_intent_fields(), _quote(), NOW) == GateDecision(False, "emergency_halt")
    gate.resume()
    assert not gate.halted
    assert gate.check(_intent_fields(), _quote(), NOW) == ADMITTED


def test_breach_latches_only_strictly_below_floor() -> None:
    """Equity equal to the floor does not breach; below it latches until a new session."""
    gate = RiskGate(_limits())
    gate.observe_equity(100, 100)
    assert not gate.breached
    gate.observe_equity(99, 100)
    assert gate.breached
    gate.observe_equity(500, 100)
    assert gate.breached
    gate.resume()
    assert gate.breached
    gate.start_session()
    assert not gate.breached


@pytest.fixture
def futures_policy() -> FuturesAccountPolicy:
    cfg = merge_config_overlay(
        load_config(),
        {
            "futures_account_policy": {
                "policy_id": "synthetic-v1",
                "provider": "synthetic",
                "account_id": "test-account",
                "stage": "evaluation",
                "jurisdiction": "synthetic",
                "symbol": "SYN",
                "provenance": "synthetic",
                "source_reference": "synthetic fixture",
                "source_sha256": "0" * 64,
                "retrieved_at_ns": NOW - 2,
                "effective_from_ns": NOW - 1,
                "effective_until_ns": NOW + 100,
                "review_due_ns": NOW + 50,
                "max_account_state_age_ns": 10,
                "daily_loss_limit_cents": 5_001,
                "max_loss_limit_cents": 10_003,
                "max_trade_risk_cents": 901,
                "max_total_risk_cents": 1_600,
                "max_contracts": 4,
                "drawdown_mode": "static",
                "round_trip_fee_per_contract_cents": 101,
                "margin_per_contract_cents": 1_005,
            }
        },
    )
    policy = FuturesAccountPolicy.from_config(cfg)
    assert policy is not None
    return policy


@pytest.fixture
def futures_account() -> FuturesAccountView:
    return FuturesAccountView(
        account_id="test-account",
        observed_at_ns=NOW,
        equity_cents=100_000,
        initial_equity_cents=100_000,
        session_start_equity_cents=100_000,
        open_risk_cents=300,
        pending_risk_cents=399,
        open_contracts=1,
        pending_contracts=1,
        available_margin_cents=1_005,
        entry_window_open=True,
    )


@pytest.mark.parametrize(
    ("stop_risk_cents", "equity_cents", "reason"),
    [
        (800, 100_000, "admitted"),
        (801, 100_000, "trade_risk_limit"),
        (800, 94_999, "loss_floor_capacity"),
    ],
)
def test_futures_gate_matches_shared_admission_at_the_cent_boundary(
    futures_policy: FuturesAccountPolicy,
    futures_account: FuturesAccountView,
    stop_risk_cents: int,
    equity_cents: int,
    reason: str,
) -> None:
    intent, quote = _intent_fields(symbol="SYN"), MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    order = _futures_order_risk(futures_policy, intent, quote, stop_risk_cents)
    account = replace(futures_account, equity_cents=equity_cents)
    offline = decide_futures_entry(futures_policy, account, order, NOW)
    gate = RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy)
    assert gate.max_total_risk_cents == futures_policy.max_total_risk_cents
    decision = gate.check(
        intent,
        quote,
        NOW,
        futures_account=account,
        futures_order=order,
    )
    assert decision.admitted == offline.allowed
    assert decision.reason == offline.reason == reason


def test_futures_gate_refuses_missing_stale_and_synthetic_live_evidence(
    futures_policy: FuturesAccountPolicy, futures_account: FuturesAccountView
) -> None:
    intent = _intent_fields(symbol="SYN")
    quote = MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    order = _futures_order_risk(futures_policy, intent, quote)
    default_policy = FuturesAccountPolicy.from_config(load_config())
    assert default_policy is None
    missing = RiskGate(_limits(), account_mode="futures_live", futures_policy=default_policy)
    assert missing.check(intent, quote, NOW).reason == "futures_policy_missing"
    live = RiskGate(_limits(), account_mode="futures_live", futures_policy=futures_policy)
    assert (
        live.check(intent, quote, NOW, futures_account=futures_account, futures_order=order).reason
        == "futures_policy_not_approved"
    )
    paper = RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy)
    assert paper.check(intent, quote, NOW).reason == "futures_risk_inputs_missing"
    assert (
        paper.check(
            intent, quote, NOW + 50, futures_account=futures_account, futures_order=order
        ).reason
        == "futures_policy_not_effective"
    )
    assert (
        paper.check(
            intent, quote, NOW + 11, futures_account=futures_account, futures_order=order
        ).reason
        == "futures_account_state_stale"
    )
    assert (
        paper.check(
            intent,
            quote,
            NOW,
            futures_account=futures_account,
            futures_order=replace(order, client_order_id="other"),
        ).reason
        == "futures_order_risk_mismatch"
    )


def test_futures_gate_preserves_both_breach_latches_and_shared_restored_state(
    futures_policy: FuturesAccountPolicy, futures_account: FuturesAccountView
) -> None:
    intent = _intent_fields(symbol="SYN")
    quote = MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    order = _futures_order_risk(futures_policy, intent, quote)
    gate = RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy)
    breached = replace(futures_account, equity_cents=89_996)
    assert (
        gate.check(intent, quote, NOW, futures_account=breached, futures_order=order).reason
        == "max_loss_breach"
    )
    assert gate.account_breached and gate.breached
    gate.resume()
    gate.start_session()
    assert gate.account_breached and not gate.breached
    restored = RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy)
    recovered = replace(futures_account, account_breached=True)
    assert (
        restored.check(intent, quote, NOW, futures_account=recovered, futures_order=order).reason
        == "max_loss_breach"
    )
    assert restored.account_breached


def test_futures_gate_binds_risk_to_order_terms_and_quote_snapshot(
    futures_policy: FuturesAccountPolicy, futures_account: FuturesAccountView
) -> None:
    intent = _intent_fields(symbol="SYN")
    quote = MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    order = _futures_order_risk(futures_policy, intent, quote)
    gate = RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy)

    assert gate.check(
        intent, quote, NOW, futures_account=futures_account, futures_order=order
    ).admitted
    changed_intent = replace(intent, side=Side.SELL, kind=OrderKind.LIMIT, limit_ticks=105)
    assert (
        gate.check(
            changed_intent,
            quote,
            NOW,
            futures_account=futures_account,
            futures_order=order,
        ).reason
        == "futures_order_risk_mismatch"
    )
    changed_quote = replace(quote, ask_ticks=106)
    assert (
        gate.check(
            intent,
            changed_quote,
            NOW,
            futures_account=futures_account,
            futures_order=order,
        ).reason
        == "futures_order_risk_mismatch"
    )


def test_futures_live_gate_refuses_unverified_durable_risk_source(
    futures_policy: FuturesAccountPolicy, futures_account: FuturesAccountView
) -> None:
    policy = replace(
        futures_policy,
        provenance="provider_official",
        approved=True,
        automated_use_permitted=True,
        market_data_entitlement_verified=True,
        order_api_entitlement_verified=True,
        deployment_approved=True,
    )
    intent = _intent_fields(symbol="SYN")
    quote = MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    account = replace(
        futures_account,
        risk_state_id="snapshot-1",
        risk_state_version=1,
        retained_account_floor_cents=89_997,
    )
    gate = RiskGate(_limits(), account_mode="futures_live", futures_policy=policy)
    assert (
        gate.check(
            intent,
            quote,
            NOW,
            futures_account=account,
            futures_order=_futures_order_risk(policy, intent, quote),
        ).reason
        == "futures_live_state_verification_unavailable"
    )


def test_durable_runtime_binds_futures_intent_to_clean_account_snapshot(
    tmp_path: Path,
    futures_policy: FuturesAccountPolicy,
    futures_account: FuturesAccountView,
) -> None:
    class CapturingOms:
        admission_binding: FuturesAdmissionBinding | None = None

        def outstanding_risk_cents(self) -> int:
            return 0

        def record_intent(
            self,
            intent: OrderIntent,
            run_id: str,
            *,
            reserved_risk_cents: int,
            max_total_risk_cents: int,
            admission_binding: FuturesAdmissionBinding | None,
        ) -> None:
            self.admission_binding = admission_binding

        def dispatch(self, client_order_id: str, submission_id: str, submit: Callable[..., Any]):
            return DispatchResult(OrderState.ACKED, "broker-1")

        def load(self) -> tuple[dict[str, OrderRecord], dict[str, int]]:
            return {}, {}

    scope = BrokerScope("synthetic-venue", futures_policy.account_id)
    intent = OrderIntent(
        "futures-order",
        "SYN",
        Side.BUY,
        OrderKind.MARKET,
        1,
        None,
        NOW,
        scope=scope,
        strategy_id="registered-strategy",
    )
    quote = MarketQuote("SYN", 100, 105, NOW, NOW, 1)
    order_risk = _futures_order_risk(futures_policy, intent, quote, 800)
    account = replace(futures_account, risk_state_id="snapshot-1", risk_state_version=3)
    snapshot = BrokerSnapshot(
        "snapshot-1",
        scope,
        NOW - 1,
        NOW,
        frozenset(SnapshotPart),
        account=AccountSnapshot(100_000, 100_000, NOW, NOW, scope),
        protection_verified=True,
        execution_final_through_ns=NOW,
    )
    oms = CapturingOms()
    runtime = LiveExecutionRuntime(
        MockBroker(),
        RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy),
        EventLog(tmp_path / "events.jsonl"),
        session_start_equity_cents=100_000,
        daily_loss_limit_cents=5_001,
        max_heartbeat_gap_ns=100,
        oms=oms,  # type: ignore[arg-type]
        run_id="run-1",
        provider_profile_identity_sha256="a" * 64,
    )
    runtime._last_snapshot = snapshot
    runtime.state.latest_quote[intent.symbol] = quote

    result = runtime._submit_durable(
        intent,
        NOW,
        account,
        order_risk,
        None,
        901,
        DispatchAction.ENTRY,
    )

    assert result.outcome == OrderState.ACKED, result
    assert order_risk.instrument_mapping_sha256 is not None
    assert oms.admission_binding == FuturesAdmissionBinding(
        policy_identity_sha256=futures_policy.identity_sha256,
        instrument_mapping_sha256=order_risk.instrument_mapping_sha256,
        risk_state_id="snapshot-1",
        risk_state_version=3,
        reconciliation_request_id="snapshot-1",
        snapshot_as_of_ns=NOW,
        account_observed_at_ns=NOW,
        account_equity_cents=100_000,
        decision_ns=NOW,
        provider_profile_identity_sha256="a" * 64,
    )


def test_durable_runtime_open_requires_a_bound_provider_profile(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exact provider profile identity"):
        LiveExecutionRuntime.open(
            broker=MockBroker(),
            gate=RiskGate(_limits()),
            log_path=tmp_path / "events.jsonl",
            session_start_equity_cents=100_000,
            daily_loss_limit_cents=5_000,
            max_heartbeat_gap_ns=100,
            oms=cast(Any, object()),
            run_id="registered-run",
            provider_profile_identity_sha256="a" * 64,
        )

    assert not (tmp_path / "events.owner").exists()


def test_futures_gate_accepts_signed_limit_and_quote_prices(
    futures_policy: FuturesAccountPolicy, futures_account: FuturesAccountView
) -> None:
    intent = _intent_fields(symbol="SYN", kind=OrderKind.LIMIT, limit_ticks=-5)
    quote = MarketQuote("SYN", -6, -5, NOW, NOW, 2)
    order = _futures_order_risk(futures_policy, intent, quote)
    gate = RiskGate(_limits(), account_mode="futures_paper", futures_policy=futures_policy)
    assert gate.check(
        intent,
        quote,
        NOW,
        futures_account=futures_account,
        futures_order=order,
    ).admitted


def test_gate_refuses_future_dated_quote() -> None:
    gate = RiskGate(_limits())
    future = _quote(receive_ns=NOW + 1)
    assert gate.check(_intent_fields(), future, NOW).reason == "future_market_data"


def test_halt_takes_precedence_over_breach_in_reason() -> None:
    """With both latches set, the halt is the reason reported first."""
    gate = RiskGate(_limits())
    gate.observe_equity(0, 1)
    gate.halt()
    assert gate.check(_intent_fields(), _quote(), NOW).reason == "emergency_halt"


def test_breach_refuses_orders_until_session_restart() -> None:
    """A breached session refuses orders with the breach reason."""
    gate = RiskGate(_limits())
    gate.observe_equity(0, 1)
    assert gate.check(_intent_fields(), _quote(), NOW).reason == "daily_loss_breach"


def test_expired_intent_is_refused() -> None:
    """An intent at or after its expiry is not sent."""
    gate = RiskGate(_limits())
    decision = gate.check(_intent_fields(expires_ns=NOW), _quote(), NOW)
    assert decision.reason == "intent_expired"


def test_missing_quote_is_refused() -> None:
    """No quote for the symbol means no market data."""
    gate = RiskGate(_limits())
    assert gate.check(_intent_fields(), None, NOW).reason == "no_market_data"


def test_quote_for_other_symbol_is_refused() -> None:
    """A quote whose symbol differs from the intent is refused."""
    gate = RiskGate(_limits())
    assert gate.check(_intent_fields(), _quote(symbol="NQ"), NOW).reason == "quote_symbol_mismatch"


def test_stale_quote_is_refused() -> None:
    """A quote older than the configured age is refused."""
    gate = RiskGate(_limits())
    stale = _quote(receive_ns=NOW - 2_000, source_ns=NOW - 2_000)
    assert gate.check(_intent_fields(), stale, NOW).reason == "stale_market_data"


def test_clock_skew_beyond_limit_is_refused() -> None:
    """Receive and source times further apart than the skew limit are refused."""
    gate = RiskGate(_limits())
    skewed = _quote(source_ns=NOW - 500)
    assert gate.check(_intent_fields(), skewed, NOW).reason == "clock_skew"


@pytest.mark.parametrize("lots", [0, 11])
def test_lots_outside_bounds_are_refused(lots: int) -> None:
    """Lots below the minimum or above the maximum are refused."""
    gate = RiskGate(_limits())
    assert gate.check(_intent_fields(lots=lots), _quote(), NOW).reason == "lots_out_of_bounds"


def test_limit_order_without_price_is_refused() -> None:
    """A limit intent must carry a price."""
    gate = RiskGate(_limits())
    intent = _intent_fields(kind=OrderKind.LIMIT, limit_ticks=None)
    assert gate.check(intent, _quote(), NOW).reason == "limit_price_missing"


def test_limit_price_off_tick_grid_is_refused() -> None:
    """A limit price that is not a multiple of the tick size is refused."""
    gate = RiskGate(_limits())
    intent = _intent_fields(kind=OrderKind.LIMIT, limit_ticks=102)
    assert gate.check(intent, _quote(), NOW).reason == "price_off_tick_grid"


def test_non_positive_limit_price_is_refused() -> None:
    """A zero limit price passes the grid check but is refused as non-positive."""
    gate = RiskGate(_limits())
    intent = _intent_fields(kind=OrderKind.LIMIT, limit_ticks=0)
    assert gate.check(intent, _quote(), NOW).reason == "price_not_positive"


def test_market_order_with_price_is_refused() -> None:
    """A market intent must not carry a limit price."""
    gate = RiskGate(_limits())
    intent = _intent_fields(limit_ticks=100)
    assert gate.check(intent, _quote(), NOW).reason == "market_order_has_limit_price"


def test_send_rate_limit_refuses_then_window_frees_slots() -> None:
    """Two sends in a minute block a third until the window slides past them."""
    gate = RiskGate(_limits())
    gate.record_sent(NOW)
    gate.record_sent(NOW)
    assert gate.check(_intent_fields(), _quote(), NOW).reason == "send_rate_limit"
    later = NOW + 60_000_000_000 + 1
    assert gate.check(_intent_fields(), _quote(receive_ns=later, source_ns=later), later) == (
        ADMITTED
    )


def test_limit_order_with_tick_aligned_price_is_admitted() -> None:
    """A positive, tick-aligned limit price is admitted."""
    gate = RiskGate(_limits())
    intent = _intent_fields(kind=OrderKind.LIMIT, limit_ticks=100)
    assert gate.check(intent, _quote(), NOW) == ADMITTED


# --- mock broker -----------------------------------------------------------------------------


def _quote_us(symbol: str = "US100", bid: int = 100, ask: int = 101) -> MarketQuote:
    """Return a quote for the mock broker tests."""
    return MarketQuote(symbol, bid, ask, NOW, NOW, 1)


def _market(cid: str = "c1", side: Side = Side.BUY, lots: int = 1) -> OrderIntent:
    """Return a market intent for the mock broker tests."""
    return OrderIntent(cid, "US100", side, OrderKind.MARKET, lots, None, NOW)


def _limit(limit: int, side: Side = Side.BUY, lots: int = 1, cid: str = "c1") -> OrderIntent:
    """Return a limit intent for the mock broker tests."""
    return OrderIntent(cid, "US100", side, OrderKind.LIMIT, lots, limit, NOW)


def test_submit_returns_broker_id_and_queues_accept_report() -> None:
    """Submitting returns a broker id and queues one accepted report, read once."""
    broker = MockBroker()
    broker_id = broker.submit(_market())
    assert broker_id.startswith("B")
    reports = broker.poll_reports()
    assert [(r.status, r.client_order_id, r.broker_order_id) for r in reports] == [
        ("accepted", "c1", broker_id)
    ]
    assert broker.poll_reports() == []


def test_market_buy_fills_at_ask_on_next_quote() -> None:
    """A resting market buy fills in full at the ask of the next quote."""
    broker = MockBroker()
    broker.submit(_market())
    broker.feed_quote(_quote_us(bid=100, ask=105))
    executions = broker.poll_executions()
    assert [(e.side, e.lots, e.price_ticks) for e in executions] == [(Side.BUY, 1, 105)]
    assert [(p.symbol, p.net_lots) for p in broker.positions()] == [("US100", 1)]


def test_market_sell_fills_at_bid_and_goes_short() -> None:
    """A market sell fills at the bid and reduces the net position."""
    broker = MockBroker()
    broker.submit(_market(side=Side.SELL))
    broker.feed_quote(_quote_us(bid=100, ask=105))
    executions = broker.poll_executions()
    assert executions[0].price_ticks == 100
    assert [p.net_lots for p in broker.positions()] == [-1]


def test_limit_fills_only_when_it_crosses_the_quote() -> None:
    """A limit buy rests until the ask reaches its limit, then fills at the limit."""
    broker = MockBroker()
    broker.submit(_limit(100))
    broker.feed_quote(_quote_us(ask=105))
    assert broker.poll_executions() == []
    broker.feed_quote(_quote_us(ask=100))
    executions = broker.poll_executions()
    assert [e.price_ticks for e in executions] == [100]


def test_limit_sell_fills_at_limit_when_bid_reaches_it() -> None:
    """A limit sell rests until the bid reaches its limit, then fills at the limit."""
    broker = MockBroker()
    broker.submit(_limit(110, side=Side.SELL))
    broker.feed_quote(_quote_us(bid=100))
    assert broker.poll_executions() == []
    broker.feed_quote(_quote_us(bid=115))
    assert [e.price_ticks for e in broker.poll_executions()] == [110]


def test_limit_never_fills_when_fill_at_limit_is_disabled() -> None:
    """With fill_at_limit off, a crossing limit order still does not fill."""
    broker = MockBroker(fill_at_limit=False)
    broker.submit(_limit(105))
    broker.feed_quote(_quote_us(ask=100))
    assert broker.poll_executions() == []


def test_fill_skips_other_symbols_and_filled_orders() -> None:
    """A quote for another symbol, or a quote after the fill, produces no new fill."""
    broker = MockBroker()
    broker.submit(_market())
    broker.feed_quote(_quote_us(symbol="NQ"))
    assert broker.poll_executions() == []
    broker.feed_quote(_quote_us())
    assert len(broker.poll_executions()) == 1
    broker.feed_quote(_quote_us())
    assert broker.poll_executions() == []


def test_cancel_resting_order_reports_canceled() -> None:
    """Cancelling a resting order queues a canceled report with the client's reason."""
    broker = MockBroker()
    broker_id = broker.submit(_limit(90))
    broker.poll_reports()
    broker.cancel(broker_id)
    reports = broker.poll_reports()
    assert [(r.status, r.reason) for r in reports] == [("canceled", "canceled by client")]


def test_cancel_unknown_or_filled_order_is_refused() -> None:
    """Cancelling an unknown order, or one already fully filled, raises BrokerError."""
    broker = MockBroker()
    with pytest.raises(BrokerError, match="no open order"):
        broker.cancel("B999999")
    broker_id = broker.submit(_market())
    broker.feed_quote(_quote_us())
    with pytest.raises(BrokerError, match=broker_id):
        broker.cancel(broker_id)


def test_disconnected_broker_refuses_every_call() -> None:
    """While disconnected, every broker call raises BrokerError and reconnect restores it."""
    broker = MockBroker()
    broker.script_disconnect()
    calls: list[Callable[[], object]] = [
        lambda: broker.submit(_market()),
        lambda: broker.cancel("B1"),
        lambda: broker.feed_quote(_quote_us()),
        broker.poll_quotes,
        broker.poll_reports,
        broker.poll_executions,
        broker.positions,
        broker.account,
    ]
    for call in calls:
        with pytest.raises(BrokerError, match="disconnected"):
            call()
    broker.reconnect()
    assert broker.poll_quotes() == []


def test_duplicate_script_repeats_last_fill_and_is_noop_without_fills() -> None:
    """The duplicate script repeats the last fill; with no fills it does nothing."""
    empty = MockBroker()
    empty.script_duplicate_last_execution()
    assert empty.poll_executions() == []
    broker = MockBroker()
    broker.submit(_market())
    broker.feed_quote(_quote_us())
    broker.script_duplicate_last_execution()
    executions = broker.poll_executions()
    assert len(executions) == 2
    assert executions[0].execution_id == executions[1].execution_id


def test_scripted_partial_fill_then_remainder_and_guards() -> None:
    """A partial fill leaves a positive remainder, guards invalid lots, and the rest fills later."""
    broker = MockBroker()
    broker_id = broker.submit(_limit(105, lots=3))
    broker.script_partial_fill(broker_id, 1, 105)
    with pytest.raises(BrokerError, match="positive remainder"):
        broker.script_partial_fill(broker_id, 0, 105)
    with pytest.raises(BrokerError, match="positive remainder"):
        broker.script_partial_fill(broker_id, 2, 105)
    assert [p.net_lots for p in broker.positions()] == [1]
    broker.feed_quote(_quote_us(ask=105))
    assert [p.net_lots for p in broker.positions()] == [3]


def test_scripted_reject_reports_without_creating_an_order() -> None:
    """A scripted reject queues a rejected report and no broker order exists."""
    broker = MockBroker()
    broker.script_reject(_market(cid="r1"), "no margin")
    reports = broker.poll_reports()
    assert [(r.status, r.client_order_id, r.reason) for r in reports] == [
        ("rejected", "r1", "no margin")
    ]
    with pytest.raises(BrokerError, match="no open order"):
        broker.cancel(reports[0].broker_order_id)


def test_account_balance_and_heartbeat_follow_the_mock_clock() -> None:
    """The account mirrors the set balance and the heartbeat follows the last message."""
    broker = MockBroker()
    broker.set_balance(1234)
    account = broker.account()
    assert (account.balance_cents, account.equity_cents) == (1234, 1234)
    assert broker.positions() == []
    broker.now_ns = 50
    broker.feed_quote(_quote_us())
    assert broker.heartbeat_ns() == 50


# --- runtime ---------------------------------------------------------------------------------


@dataclass
class _InjectingBroker(MockBroker):
    """Mock broker that can also deliver injected reports and fills the mock would not produce."""

    injected_reports: list[BrokerOrderReport] = field(default_factory=list)
    injected_executions: list[Execution] = field(default_factory=list)

    def poll_reports(self) -> list[BrokerOrderReport]:
        """Return the mock's reports followed by any injected reports."""
        base = super().poll_reports()
        extra, self.injected_reports = self.injected_reports, []
        return base + extra

    def poll_executions(self) -> list[Execution]:
        """Return the mock's fills followed by any injected fills."""
        base = super().poll_executions()
        extra, self.injected_executions = self.injected_executions, []
        return base + extra


@dataclass
class _CloseTrackingBroker(_InjectingBroker):
    close_count: int = 0

    def close(self) -> None:
        """Count runtime-owned close calls for lifecycle assertions."""
        self.close_count += 1


def _broker(balance: int = 10_000) -> _InjectingBroker:
    """Return an injecting broker with the given account balance."""
    broker = _InjectingBroker()
    broker.set_balance(balance)
    return broker


def _runtime(
    tmp_path: Path,
    broker: _InjectingBroker,
    *,
    max_gap_ns: int = FAR_NS,
    log_name: str = "events.jsonl",
) -> LiveExecutionRuntime:
    """Open a runtime on ``tmp_path`` with a halt file and generous limits."""
    runtime = LiveExecutionRuntime.open(
        broker=broker,
        gate=RiskGate(
            RiskLimits(
                max_lots=10,
                min_lots=1,
                max_quote_age_ns=10**9,
                max_clock_skew_ns=10**6,
                tick_size_ticks=1,
                max_orders_per_minute=100,
            )
        ),
        log_path=tmp_path / log_name,
        session_start_equity_cents=10_000,
        daily_loss_limit_cents=500,
        max_heartbeat_gap_ns=max_gap_ns,
    )
    runtime.halt_switch = EmergencyHalt(tmp_path / "HALT")
    return runtime


def test_runtime_close_closes_provider_once_and_releases_owner_lock(tmp_path: Path) -> None:
    broker = _CloseTrackingBroker()
    runtime = _runtime(tmp_path, broker)

    runtime.close()
    runtime.close()

    assert broker.close_count == 1
    assert not (tmp_path / "events.owner").exists()


def test_profiled_runtime_closes_broker_when_log_ownership_fails(tmp_path: Path) -> None:
    broker = _CloseTrackingBroker()

    class Registry:
        def build(self, _profile: object, _resolve_secret: object) -> _CloseTrackingBroker:
            return broker

    log_path = tmp_path / "events.jsonl"
    owner_path = tmp_path / "events.owner"
    owner_path.write_text("other-owner", encoding="utf-8")

    with pytest.raises(OwnershipError, match="another runtime owns"):
        LiveExecutionRuntime.open_profiled(
            cast(Any, object()),
            cast(Any, Registry()),
            cast(Any, lambda _name: "unused"),
            RiskGate(_limits()),
            log_path,
            10_000,
            500,
            FAR_NS,
        )

    assert broker.close_count == 1
    assert owner_path.read_text(encoding="utf-8") == "other-owner"


def _quote_at(bid: int = 100, ask: int = 101) -> MarketQuote:
    """Return a US100 quote received at NOW."""
    return MarketQuote("US100", bid, ask, NOW, NOW, 1)


def _limit_intent(cid: str = "L1", side: Side = Side.BUY, limit: int = 90) -> OrderIntent:
    """Return a one-lot limit intent created at NOW."""
    return OrderIntent(cid, "US100", side, OrderKind.LIMIT, 1, limit, NOW)


def _market_intent(cid: str = "M1", side: Side = Side.BUY) -> OrderIntent:
    """Return a one-lot market intent created at NOW."""
    return OrderIntent(cid, "US100", side, OrderKind.MARKET, 1, None, NOW)


def _kinds(runtime: LiveExecutionRuntime) -> list[str]:
    """Return the kinds of every record in the runtime's log, in order."""
    return [record.kind for record in runtime.log.records]


def _entry_submit(runtime: LiveExecutionRuntime, *args: Any, **kwargs: Any) -> Any:
    """Submit a test fixture explicitly classified as a new entry with synthetic health."""
    now_ns = args[1]
    now = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=now_ns // 1_000)
    heartbeat = TimedEvidence("broker/test", True, now)
    market_data = TimedEvidence("feed/test", True, now)
    oms_ready = TimedEvidence("oms/test", True, now)
    return runtime.submit(
        *args,
        **kwargs,
        dispatch_action=DispatchAction.ENTRY,
        health_snapshot=HealthSnapshot(
            now, heartbeat, market_data, oms_ready, False, DriftStatus.HEALTHY
        ),
        watchdog_policy=WatchdogPolicy(2, 2, 2),
    )


def test_open_takes_the_lock_and_starts_halted(tmp_path: Path) -> None:
    """Opening creates the owner lock, starts halted, and close removes the lock."""
    runtime = _runtime(tmp_path, _broker())
    assert (tmp_path / "events.owner").exists()
    assert runtime.gate.halted
    assert runtime.log.records == []
    runtime.close()
    assert not (tmp_path / "events.owner").exists()


def test_second_owner_is_refused_until_first_closes(tmp_path: Path) -> None:
    """A second open on a locked log is refused; after close the lock can be taken."""
    first = _runtime(tmp_path, _broker())
    with pytest.raises(OwnershipError, match="another runtime owns"):
        _runtime(tmp_path, _broker())
    first.close()
    second = _runtime(tmp_path, _broker())
    second.close()


def test_close_tolerates_a_lock_file_removed_elsewhere(tmp_path: Path) -> None:
    """Closing twice, or after the lock file vanished, does not raise."""
    runtime = _runtime(tmp_path, _broker())
    runtime.close()
    runtime.close()
    again = _runtime(tmp_path, _broker())
    (tmp_path / "events.owner").unlink()
    again.close()


def test_first_clean_reconciliation_resumes_sending(tmp_path: Path) -> None:
    """The first clean reconciliation clears the start-up halt."""
    runtime = _runtime(tmp_path, _broker())
    runtime.process(NOW)
    assert not runtime.gate.halted


def test_submit_sends_and_logs_intent_sent_submitted(tmp_path: Path) -> None:
    """An admitted intent is logged as intent, sent, then submitted, with the broker id."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(runtime, _market_intent(), NOW)
    assert (result.outcome, result.reason) == ("sent", "")
    assert result.broker_order_id is not None
    assert _kinds(runtime) == ["intent", "sent", "submitted"]
    assert runtime.state.broker_to_client == {result.broker_order_id: "M1"}


def test_submit_refused_by_operator_halt(tmp_path: Path) -> None:
    """A raised operator halt file refuses the submit before any other check."""
    runtime = _runtime(tmp_path, _broker())
    EmergencyHalt(tmp_path / "HALT").raise_halt("drill")
    result = _entry_submit(runtime, _market_intent(), NOW)
    assert (result.outcome, result.reason) == ("refused", "operator_halt")
    assert _kinds(runtime) == ["refused"]


def test_submit_refuses_duplicate_client_order_id(tmp_path: Path) -> None:
    """A second intent with the same client id is refused as a duplicate."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    _entry_submit(runtime, _market_intent(), NOW)
    result = _entry_submit(runtime, _market_intent(), NOW)
    assert result.reason == "duplicate_client_order_id"


def test_submit_refused_by_gate_is_logged_with_reason(tmp_path: Path) -> None:
    """A gate refusal is returned and written to the log with its reason."""
    runtime = _runtime(tmp_path, _broker())
    runtime.process(NOW)
    result = _entry_submit(runtime, _market_intent(), NOW)
    assert (result.outcome, result.reason) == ("refused", "no_market_data")
    assert runtime.log.records[-1].payload == {"client_order_id": "M1", "reason": "no_market_data"}


def test_broker_failure_on_submit_is_unacknowledged_and_halts(tmp_path: Path) -> None:
    """A broker error on submit is unacknowledged, halts the gate, and is logged."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    broker.script_disconnect()
    result = _entry_submit(runtime, _market_intent("U1"), NOW)
    assert (result.outcome, result.reason) == ("unacknowledged", "broker disconnected")
    assert runtime.gate.halted
    assert runtime.state.orders["U1"].broker_order_id is None
    assert _kinds(runtime)[-1] == "submit_unacknowledged"


def test_cancel_unknown_order_raises_key_error(tmp_path: Path) -> None:
    """Cancelling a client id the runtime never saw raises KeyError."""
    runtime = _runtime(tmp_path, _broker())
    with pytest.raises(KeyError):
        runtime.cancel("nope")


def test_cancel_order_without_broker_id_raises_key_error(tmp_path: Path) -> None:
    """An order whose submit was unacknowledged has no broker id to cancel."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    broker.script_disconnect()
    _entry_submit(runtime, _market_intent("U2"), NOW)
    with pytest.raises(KeyError, match="has no broker order id yet"):
        runtime.cancel("U2")


def test_cancel_resting_order_is_reported_canceled(tmp_path: Path) -> None:
    """A resting limit order cancelled through the runtime ends canceled after the next poll."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    _entry_submit(runtime, _limit_intent("L1", limit=90), NOW)
    runtime.cancel("L1")
    runtime.process(NOW)
    assert runtime.state.orders["L1"].state is OrderState.CANCELED
    assert runtime.log.records[-1].payload["state"] == "canceled"


def test_cancel_broker_failure_logs_and_halts(tmp_path: Path) -> None:
    """A failed cancel is logged as cancel_failed and halts the gate."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    _entry_submit(runtime, _limit_intent("L1", limit=90), NOW)
    broker.script_disconnect()
    runtime.cancel("L1")
    assert _kinds(runtime)[-1] == "cancel_failed"
    assert runtime.gate.halted


def test_process_returns_none_and_halts_on_broker_error(tmp_path: Path) -> None:
    """A broker error during process halts; a later clean pass does not clear it."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.script_disconnect()
    assert runtime.process(NOW) is None
    assert _kinds(runtime)[-1] == "broker_error"
    assert runtime.gate.halted
    broker.reconnect()
    assert runtime.process(NOW) is not None
    assert runtime.gate.halted


def test_process_records_quotes_as_latest(tmp_path: Path) -> None:
    """Quotes polled by process become the latest quote for their symbol."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    quote = _quote_at(bid=99, ask=100)
    broker.feed_quote(quote)
    runtime.process(NOW)
    assert runtime.state.latest_quote["US100"] == quote


def test_limit_fill_updates_position_and_order_state(tmp_path: Path) -> None:
    """A crossing limit buy fills, moves the order to filled, and adds to the local position."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(runtime, _limit_intent("L1", limit=101), NOW)
    assert result.broker_order_id is not None
    broker.feed_quote(_quote_at(ask=101))
    runtime.process(NOW)
    assert runtime.state.orders["L1"].state is OrderState.FILLED
    assert runtime.state.local_net_lots == {"US100": 1}
    assert _kinds(runtime) == ["intent", "sent", "submitted", "status", "fill"]


def test_sell_fill_reduces_local_position(tmp_path: Path) -> None:
    """A sell fill subtracts from the local net position."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at(bid=100, ask=101))
    runtime.process(NOW)
    _entry_submit(runtime, _limit_intent("S1", side=Side.SELL, limit=100), NOW)
    broker.feed_quote(_quote_at(bid=100, ask=101))
    runtime.process(NOW)
    assert runtime.state.local_net_lots == {"US100": -1}
    assert runtime.state.orders["S1"].state is OrderState.FILLED


def test_duplicate_fill_is_logged_but_applied_once(tmp_path: Path) -> None:
    """A repeated fill report is logged again but changes the position only once."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    _entry_submit(runtime, _limit_intent("L1", limit=101), NOW)
    broker.feed_quote(_quote_at(ask=101))
    broker.script_duplicate_last_execution()
    runtime.process(NOW)
    assert runtime.state.local_net_lots == {"US100": 1}
    assert _kinds(runtime).count("fill") == 2


def test_partial_fills_then_remainder_reach_filled(tmp_path: Path) -> None:
    """Two partial fills leave the order partially filled; the remainder then fills it."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(
        runtime, OrderIntent("P1", "US100", Side.BUY, OrderKind.LIMIT, 3, 101, NOW), NOW
    )
    assert result.broker_order_id is not None
    broker.script_partial_fill(result.broker_order_id, 1, 101)
    broker.script_partial_fill(result.broker_order_id, 1, 101)
    runtime.process(NOW)
    assert runtime.state.orders["P1"].state is OrderState.PARTIALLY_FILLED
    assert runtime.state.local_net_lots == {"US100": 2}
    broker.feed_quote(_quote_at(ask=101))
    runtime.process(NOW)
    assert _order_state(runtime, "P1") is OrderState.FILLED
    assert runtime.state.local_net_lots == {"US100": 3}


def test_unknown_broker_fill_is_orphan_and_reconciliation_halts(tmp_path: Path) -> None:
    """A fill for an order the runtime never sent is an orphan; positions then mismatch."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.submit(OrderIntent("X1", "US100", Side.BUY, OrderKind.LIMIT, 1, 101, NOW))
    broker.feed_quote(_quote_at(ask=101))
    broker.script_duplicate_last_execution()
    recon = runtime.process(NOW)
    assert recon is not None
    assert not recon.clean
    assert recon.mismatches == [PositionMismatch("US100", 0, 1)]
    assert len(recon.orphan_execution_ids) == 1
    assert runtime.state.orphan_execution_ids == recon.orphan_execution_ids
    assert runtime.gate.halted
    assert _kinds(runtime)[-1] == "reconciliation_failed"


def test_fill_matched_by_broker_order_id_when_client_id_missing(tmp_path: Path) -> None:
    """A fill without a client id is attributed through the broker order id."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(runtime, _limit_intent("L2", limit=90), NOW)
    assert result.broker_order_id is not None
    broker.injected_executions.append(
        Execution("EXI", result.broker_order_id, None, Side.BUY, 1, 90, NOW, NOW, 7)
    )
    runtime.process(NOW)
    assert runtime.state.orders["L2"].state is OrderState.FILLED
    assert runtime.state.local_net_lots == {"US100": 1}


def test_fill_without_any_client_link_is_orphan(tmp_path: Path) -> None:
    """A fill whose broker order id is unknown and has no client id is an orphan."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.injected_executions.append(Execution("EXZ", "BZZZ", None, Side.BUY, 1, 90, NOW, NOW, 8))
    runtime.process(NOW)
    assert runtime.state.orphan_execution_ids == ["EXZ"]
    assert runtime.state.local_net_lots == {}
    assert runtime.gate.halted


def test_report_for_unknown_order_is_logged_and_not_applied(tmp_path: Path) -> None:
    """A rejected report naming an order the runtime does not know is logged as an orphan."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.script_reject(_market_intent("GHOST"), "bad")
    runtime.process(NOW)
    assert "orphan_report" in _kinds(runtime)
    assert "GHOST" not in runtime.state.orders
    assert not runtime.gate.halted


def test_unmapped_report_status_is_logged_as_orphan(tmp_path: Path) -> None:
    """A status the runtime does not map is logged with the status text and not applied."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(runtime, _limit_intent("L3", limit=90), NOW)
    assert result.broker_order_id is not None
    broker.injected_reports.append(
        BrokerOrderReport(result.broker_order_id, "L3", "weird", "", NOW, NOW, 99)
    )
    runtime.process(NOW)
    assert runtime.log.records[-1].kind == "orphan_report"
    assert runtime.log.records[-1].payload["status"] == "weird"
    assert runtime.state.orders["L3"].state is OrderState.ACKED


def test_duplicate_report_sequence_is_not_logged_again(tmp_path: Path) -> None:
    """A status report at or below the applied sequence is ignored and not logged."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(runtime, _limit_intent("L3", limit=90), NOW)
    assert result.broker_order_id is not None
    broker.injected_reports.append(
        BrokerOrderReport(result.broker_order_id, "L3", "accepted", "", NOW, NOW, 0)
    )
    runtime.process(NOW)
    assert _kinds(runtime).count("status") == 1


def test_report_violating_state_machine_is_logged(tmp_path: Path) -> None:
    """An acknowledgement for an order only logged as intent is a violation and is recorded."""
    EventLog(tmp_path / "events.jsonl").append(
        "intent",
        {
            "client_order_id": "V1",
            "symbol": "US100",
            "side": "buy",
            "kind": "market",
            "lots": 1,
            "limit_ticks": None,
            "created_ns": NOW,
            "expires_ns": 0,
        },
    )
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    assert runtime.state.orders["V1"].state is OrderState.INTENT
    broker.injected_reports.append(BrokerOrderReport("B9", "V1", "accepted", "", NOW, NOW, 1))
    runtime.process(NOW)
    assert _kinds(runtime)[-1] == "order_violation"
    assert runtime.state.orders["V1"].state is OrderState.INTENT


def test_breach_is_logged_and_refuses_new_orders(tmp_path: Path) -> None:
    """Equity below the floor latches a breach that is logged and refuses new orders."""
    broker = _broker(balance=9_000)
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    assert runtime.gate.breached
    assert "breach" in _kinds(runtime)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    assert _entry_submit(runtime, _market_intent(), NOW).reason == "daily_loss_breach"


def test_heartbeat_loss_halts_and_stays_halted(tmp_path: Path) -> None:
    """Silence longer than the gap halts; the heartbeat halt is not cleared by reconciliation."""
    runtime = _runtime(tmp_path, _broker(), max_gap_ns=1_000)
    runtime.process(NOW)
    assert "heartbeat_lost" in _kinds(runtime)
    assert runtime.gate.halted
    runtime.process(NOW)
    assert runtime.gate.halted


def test_operator_halt_file_blocks_resume_until_cleared(tmp_path: Path) -> None:
    """A raised halt file keeps the gate halted even when reconciliation is clean."""
    runtime = _runtime(tmp_path, _broker())
    halt = EmergencyHalt(tmp_path / "HALT")
    halt.raise_halt("drill")
    runtime.process(NOW)
    assert runtime.gate.halted
    halt.clear()
    runtime.process(NOW)
    assert not runtime.gate.halted


def test_restart_replays_log_to_the_same_state(tmp_path: Path) -> None:
    """Reopening the log rebuilds orders, positions and broker mapping, and starts halted."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(runtime, _limit_intent("L1", limit=101), NOW)
    assert result.broker_order_id is not None
    broker.feed_quote(_quote_at(ask=101))
    runtime.process(NOW)
    runtime.close()

    reopened = _runtime(tmp_path, _broker())
    assert reopened.state.orders["L1"].state is OrderState.FILLED
    assert reopened.state.orders["L1"].broker_order_id == result.broker_order_id
    assert reopened.state.local_net_lots == {"US100": 1}
    assert reopened.state.broker_to_client == {result.broker_order_id: "L1"}
    assert reopened.gate.halted
    reopened.close()


def test_direct_fill_with_log_flag_is_written_to_the_log(tmp_path: Path) -> None:
    """Applying a fill with logging requested writes a fill record and updates the position."""
    broker = _broker()
    runtime = _runtime(tmp_path, broker)
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    result = _entry_submit(runtime, _limit_intent("L5", limit=90), NOW)
    assert result.broker_order_id is not None
    fill = Execution("EXD", result.broker_order_id, "L5", Side.BUY, 1, 90, NOW, NOW, 9)
    assert runtime._apply_execution(fill, log_it=True) is True
    assert _kinds(runtime)[-1] == "fill"
    assert runtime.state.local_net_lots == {"US100": 1}


def test_operator_halt_and_breach_persist_across_log_append_and_restart(tmp_path: Path) -> None:
    """Operator halts and breaches survive intervening log appends and runtime restarts."""
    broker = _broker()
    runtime = LiveExecutionRuntime.open(
        broker=broker,
        gate=RiskGate(_limits()),
        log_path=tmp_path / "events.jsonl",
        session_start_equity_cents=10_000,
        daily_loss_limit_cents=500,
        max_heartbeat_gap_ns=FAR_NS,
        max_drawdown_floor_cents=9_000,
    )
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    assert not runtime.gate.halted
    broker.script_disconnect()
    _entry_submit(runtime, _market_intent("U_ERR"), NOW)
    assert runtime.gate.halted
    assert runtime.state.operator_halt_required
    # Reconnect and append another poll/breach: clean reconciliation must NOT clear operator_halt_required.
    broker.connected = True
    broker.set_balance(9_400)
    runtime.process(NOW)
    assert runtime.gate.halted
    assert runtime.gate.breached
    assert runtime.state.operator_halt_required
    runtime.close()

    reopened = LiveExecutionRuntime.open(
        broker=_broker(),
        gate=RiskGate(_limits()),
        log_path=tmp_path / "events.jsonl",
        session_start_equity_cents=10_000,
        daily_loss_limit_cents=500,
        max_heartbeat_gap_ns=FAR_NS,
        max_drawdown_floor_cents=9_000,
    )
    assert reopened.gate.breached
    assert reopened.gate.halted
    assert reopened.state.operator_halt_required
    reopened.operator_resume("verified")
    assert not reopened.gate.halted
    assert not reopened.state.operator_halt_required
    reopened.close()


def test_max_loss_breach_and_operator_resume_replay_across_restarts(tmp_path: Path) -> None:
    """Max-loss breach latches, RiskLimits validation, and operator_resumed replay work end-to-end."""
    with pytest.raises(ValueError, match="min_lots must not exceed max_lots"):
        RiskGate(replace(_limits(), min_lots=5, max_lots=2))

    gate = RiskGate(_limits())
    gate.latch_account_breach()
    assert gate.account_breached is True
    assert gate.check(_market_intent("M_LATCH"), _quote_at(), NOW) == GateDecision(
        False, "max_loss_breach"
    )

    gate2 = RiskGate(_limits())
    gate2.observe_account_equity(8_900, 9_000)
    assert gate2.account_breached is True

    broker = _broker()
    runtime = LiveExecutionRuntime.open(
        broker=broker,
        gate=RiskGate(_limits()),
        log_path=tmp_path / "max_loss_events.jsonl",
        session_start_equity_cents=10_000,
        daily_loss_limit_cents=500,
        max_heartbeat_gap_ns=FAR_NS,
        max_drawdown_floor_cents=9_000,
    )
    runtime.process(NOW)
    broker.feed_quote(_quote_at())
    runtime.process(NOW)
    broker.script_disconnect()
    _entry_submit(runtime, _market_intent("U_ERR2"), NOW)
    assert runtime.state.operator_halt_required
    broker.connected = True
    broker.set_balance(8_900)
    runtime.process(NOW)
    assert runtime.gate.account_breached is True
    runtime.operator_resume("verified")
    runtime.close()

    reopened = LiveExecutionRuntime.open(
        broker=_broker(),
        gate=RiskGate(_limits()),
        log_path=tmp_path / "max_loss_events.jsonl",
        session_start_equity_cents=10_000,
        daily_loss_limit_cents=500,
        max_heartbeat_gap_ns=FAR_NS,
        max_drawdown_floor_cents=9_000,
    )
    assert reopened.gate.account_breached is True
    assert reopened.state.operator_halt_required is False
    reopened.close()


def test_safety_gate_allows_verified_class_under_latches_without_clearing_them() -> None:
    """Safety admission keeps entry blocked and leaves every entry latch unchanged."""
    gate = RiskGate(_limits())
    gate.halt()
    gate.latch_breach()
    gate.latch_account_breach()
    gate._profit_locked = True

    assert gate.check(_market_intent("ENTRY_BLOCKED"), _quote_at(), NOW).admitted is False
    safety = gate.check_safety_action(
        _market_intent("SAFE_REDUCE", Side.SELL),
        _quote_at(),
        NOW,
        DispatchAction.REDUCE_ONLY,
    )
    assert safety == ADMITTED
    assert gate.halted and gate.breached and gate.account_breached
    assert gate._profit_locked


def test_safety_action_requires_clean_reduction_and_no_pending_order(tmp_path: Path) -> None:
    """Runtime classification refuses same-side, over-close, stale, and pending actions."""
    runtime = _runtime(tmp_path, _broker())
    intent = _market_intent("REDUCE", Side.SELL)
    runtime.state.positions_reconciled = True
    runtime.state.local_net_lots["US100"] = 2
    assert runtime._validate_dispatch_action(intent, DispatchAction.REDUCE_ONLY) is None
    assert (
        runtime._validate_dispatch_action(
            _market_intent("SAME_SIDE", Side.BUY), DispatchAction.REDUCE_ONLY
        )
        == "dispatch_side_not_reducing"
    )
    assert (
        runtime._validate_dispatch_action(
            OrderIntent("OVER", "US100", Side.SELL, OrderKind.MARKET, 3, None, NOW),
            DispatchAction.EXIT,
        )
        == "exit_quantity_must_flatten_position"
    )
    runtime.state.positions_reconciled = False
    assert (
        runtime._validate_dispatch_action(intent, DispatchAction.REDUCE_ONLY)
        == "dispatch_position_unreconciled"
    )
    runtime.state.positions_reconciled = True
    runtime.state.orders["PENDING"] = OrderRecord(
        _market_intent("PENDING", Side.BUY), state=OrderState.ACKED
    )
    assert (
        runtime._validate_dispatch_action(intent, DispatchAction.REDUCE_ONLY)
        == "dispatch_symbol_has_pending_order"
    )
    runtime.close()
