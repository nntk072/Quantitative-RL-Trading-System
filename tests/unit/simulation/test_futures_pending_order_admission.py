"""Exact simulator futures admission, account transition, and refusal contracts."""

from __future__ import annotations

from dataclasses import replace
from types import MethodType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from market_data.futures.rollover import FuturesFeatureIdentity
from market_data.futures.specs import InstrumentSpec
from simulation.environment.accounting.trades import (
    TradeAccountingRuntimeMixin,
    _verified_tick_close_time_ns,
)
from simulation.environment.entries.execution import (
    EntryExecutionRuntimeMixin,
    FuturesPendingOrderContext,
)
from simulation.environment.env import TradingEnv
from simulation.environment.futures_execution import (
    FuturesDepthBook,
    FuturesDepthLevel,
    FuturesExecutionFillEvidence,
    FuturesSimulatorAccountTransition,
    FuturesStagedOpen,
    FuturesVerifiedOrderInput,
)
from simulation.environment.market_view import BarView
from simulation.environment.positions.entry_record import _open_commission_fields
from simulation.environment.quotes.fills import FillQuoteRuntimeMixin
from trading.account import AccountState, FuturesAccountPolicy, FuturesAccountView
from trading.execution import Broker, CostModel, FuturesExecutionProfile, Position
from trading.risk import FuturesLotMapping, FuturesOrderRisk


class _Harness(EntryExecutionRuntimeMixin):
    pass


class _AccountingHarness(TradeAccountingRuntimeMixin):
    pass


class _CloseHarness(FillQuoteRuntimeMixin):
    pass


class _Broker:
    def open_position(
        self, account: AccountState, quote: tuple[float, float], lots: float, direction: int
    ) -> Position:
        account.balance -= 1.0
        account.equity -= 1.0
        fill = quote[1] if direction == 1 else quote[0]
        return Position(direction, lots, fill, 10.0, fill, initial_size=lots)

    def open_futures_position(
        self,
        account: AccountState,
        direction: int,
        *,
        lots: str,
        contracts: int,
        decision_time_ns: int,
        fill_time_ns: int,
        available_contracts: int,
        fill_bid_ticks: int,
        fill_ask_ticks: int,
        fill_levels: tuple[tuple[int, int], ...],
    ) -> Position:
        del (
            contracts,
            decision_time_ns,
            fill_time_ns,
            available_contracts,
            fill_bid_ticks,
            fill_ask_ticks,
        )
        size = float(lots)
        account.balance -= 1.0
        account.equity -= 1.0
        fill = (
            sum(price * quantity for price, quantity in fill_levels)
            / sum(quantity for _, quantity in fill_levels)
            * 0.25
        )
        return Position(direction, size, fill, 10.0, fill, initial_size=size)

    def mark_to_market(
        self, account: AccountState, position: Position, quote: tuple[float, float]
    ) -> None:
        position.mark_price = quote[0] if position.direction == 1 else quote[1]
        account.update_equity(0.0)


def _policy(*, round_trip_fee_cents: int = 100, max_contracts: int = 2) -> FuturesAccountPolicy:
    """Build a provider-policy-shaped fixture for admission contract tests."""
    return FuturesAccountPolicy(
        policy_id="test-provider-policy-v1",
        provider="test-provider",
        account_id="test-account",
        stage="evaluation",
        jurisdiction="test",
        symbol="MES",
        provenance="provider_official",
        source_reference="unit-test fixture; no external provider evidence",
        source_sha256="1" * 64,
        retrieved_at_ns=0,
        effective_from_ns=0,
        effective_until_ns=2**63 - 1,
        review_due_ns=2**63 - 1,
        approved=True,
        automated_use_permitted=False,
        max_account_state_age_ns=1_000_000_000,
        daily_loss_limit_cents=500_000,
        max_loss_limit_cents=500_000,
        max_trade_risk_cents=20_000,
        max_total_risk_cents=50_000,
        max_contracts=max_contracts,
        drawdown_mode="static",
        round_trip_fee_per_contract_cents=round_trip_fee_cents,
        margin_per_contract_cents=1_000,
    )


def _account_view(decision_time_ns: int) -> FuturesAccountView:
    return FuturesAccountView(
        account_id="test-account",
        observed_at_ns=decision_time_ns,
        equity_cents=10_000_000,
        initial_equity_cents=10_000_000,
        session_start_equity_cents=10_000_000,
        open_risk_cents=0,
        pending_risk_cents=0,
        open_contracts=0,
        pending_contracts=0,
        available_margin_cents=10_000,
        entry_window_open=True,
        risk_state_id="synthetic-risk-state",
        risk_state_version=0,
    )


def _instrument() -> InstrumentSpec:
    return InstrumentSpec(
        instrument_id="MES",
        venue="synthetic-venue",
        root="MES",
        contract_code="MESZ25",
        currency="USD",
        tick_size_num=1,
        tick_size_den=4,
        multiplier_num=50,
        multiplier_den=1,
        expiry_ns=2**62,
        first_notice_ns=2**61,
        last_trade_ns=2**62 - 1,
        session_calendar_id="synthetic-calendar",
        effective_from_ns=0,
        effective_to_ns=2**63 - 1,
        source_ref="synthetic fixture only",
    )


def _intent(
    *,
    client_order_id: str = "synthetic-order-1",
    decision_time_ns: int | None = None,
    account: FuturesAccountView | None = None,
    decision_bar_index: int = 3,
    decision_bar_ohlc_ticks: tuple[int, int, int, int] = (400, 404, 398, 402),
    lots: str = "0.25",
    entry_ticks: int = 401,
    stop_ticks: int = 399,
    round_trip_fee_cents: int = 100,
    max_contracts: int = 2,
    available_contracts: int = 2,
    partial_fill_policy: str = "fill_or_kill",
    filled_contracts: int | None = None,
    matching_book: FuturesDepthBook | None = None,
) -> FuturesVerifiedOrderInput:
    decision_ns = (
        pd.Timestamp("2025-01-01T00:01:00Z").value if decision_time_ns is None else decision_time_ns
    )
    master_sha = "2" * 64
    policy = _policy(round_trip_fee_cents=round_trip_fee_cents, max_contracts=max_contracts)
    account_state = _account_view(decision_ns) if account is None else account
    instrument = _instrument()
    identity = FuturesFeatureIdentity(
        contract_mapping_sha256="4" * 64,
        calendar_revision_sha256="5" * 64,
        roll_rule_id="synthetic-roll-v1",
        roll_rule_sha256="6" * 64,
        roll_ledger_sha256="7" * 64,
    )
    mapping = FuturesLotMapping(
        mapping_id="synthetic-map",
        revision="1",
        source_reference="synthetic fixture only",
        source_sha256="8" * 64,
        instrument_master_sha256=master_sha,
        instrument_id="MES",
        effective_from_ns=0,
        effective_until_ns=2**63 - 1,
        policy_id=policy.policy_id,
        contracts_per_lot_num=4,
        contracts_per_lot_den=1,
        adverse_execution_ticks=1,
    )
    profile = FuturesExecutionProfile(
        profile_id="synthetic-profile-v1",
        source_reference="synthetic fixture only",
        source_sha256="9" * 64,
        instrument=instrument,
        instrument_master_sha256=master_sha,
        mapping=mapping,
        policy=policy,
        dataset_manifest_sha256="3" * 64,
        futures_feature_identity=identity,
        fill_model_id="synthetic-fill-v1",
        latency_model_id="synthetic-latency-v1",
        depth_model_id="synthetic-depth-v1",
        impact_model_id="synthetic-impact-v1",
        stale_data_policy_id="synthetic-stale-v1",
        partial_fill_policy=partial_fill_policy,
        max_quote_age_ns=1_000_000_000,
    )
    book = matching_book or FuturesDepthBook(
        instrument_id="MES",
        source_id="synthetic-source",
        channel_id="synthetic-channel",
        reset_epoch="synthetic-epoch-1",
        snapshot_sequence=12,
        source_sequence=12,
        event_index=0,
        source_time_ns=decision_ns - 100,
        received_at_ns=decision_ns - 50,
        available_at_ns=decision_ns - 50,
        sequence_contiguous=True,
        levels=(
            FuturesDepthLevel("bid", 400, available_contracts),
            FuturesDepthLevel("ask", entry_ticks, available_contracts),
        ),
    )
    return FuturesVerifiedOrderInput(
        client_order_id=client_order_id,
        instrument_id="MES",
        side="buy",
        lots=lots,
        entry_ticks=entry_ticks,
        stop_ticks=stop_ticks,
        quote_bid_ticks=400,
        quote_ask_ticks=entry_ticks,
        quote_source_id="synthetic-source",
        quote_source_channel_id="synthetic-channel",
        quote_reset_epoch="synthetic-epoch-1",
        quote_sequence=12,
        quote_source_ns=decision_ns - 100,
        quote_received_ns=decision_ns - 50,
        decision_time_ns=decision_ns,
        decision_bar_index=decision_bar_index,
        decision_bar_ohlc_ticks=decision_bar_ohlc_ticks,
        dataset_manifest_sha256="3" * 64,
        dataset_available_at_ns=decision_ns - 1_000,
        dataset_instrument_master_sha256=master_sha,
        futures_feature_identity=identity,
        mapping=mapping,
        instrument=instrument,
        instrument_master_sha256=master_sha,
        policy=policy,
        account=account_state,
        execution=FuturesExecutionFillEvidence(
            fill_model_id=profile.fill_model_id,
            latency_model_id=profile.latency_model_id,
            depth_model_id=profile.depth_model_id,
            impact_model_id=profile.impact_model_id,
            stale_data_policy_id=profile.stale_data_policy_id,
            partial_fill_policy=profile.partial_fill_policy,
            filled_contracts=filled_contracts,
            order_time_ns=decision_ns,
            arrival_time_ns=decision_ns,
            fill_time_ns=decision_ns,
            acknowledgement_time_ns=decision_ns,
            fill_report_time_ns=decision_ns,
            available_contracts=available_contracts,
            fill_bid_ticks=400,
            fill_ask_ticks=entry_ticks,
            matching_book=book,
        ),
        execution_profile=profile,
    )


def _bar_with_exact_ticks() -> BarView:
    return BarView(
        100.0,
        101.0,
        99.5,
        100.5,
        open_ticks=400,
        high_ticks=404,
        low_ticks=398,
        close_ticks=402,
    )


def _harness(provider: Any, *, asset_class: str = "futures") -> Any:
    env = cast(Any, object.__new__(_Harness))
    env.asset_class = asset_class
    env.position = None
    env.account = AccountState(initial_balance=100_000.0)
    env.broker = _Broker()
    env.futures_admission_provider = provider
    env.futures_execution_profile = _intent().execution_profile
    env._futures_simulator_account_transition = None
    env.instrument_symbol = "MES"
    env.cost_model = SimpleNamespace(point_size=0.25, point_value=1.0)
    env._tickbook = None
    env.tick_fill_slippage_points = 0.0
    env._last_fill_slippage = 0.0
    env.rejects = []
    env._source_bars = {3: _bar_with_exact_ticks()}
    env._reject = MethodType(lambda self, reason: self.rejects.append(reason), env)
    env._bar_at = MethodType(lambda self, index: self._source_bars[index], env)
    env._resolve_entry_execution_quote = MethodType(
        lambda self, bid, ask, stamp, _submission: (bid, ask, stamp, {"order_type": "market"}),
        env,
    )
    env._adverse_tick_fill_quote = MethodType(lambda self, quote, _side, **_kwargs: quote, env)
    setattr(  # noqa: B010 - bind the test method dynamically for this harness instance.
        env,
        "_build_entry_levels",
        MethodType(lambda self, *_args, **_kwargs: (100.25, 99.75, 101.0, 0.25, True, None), env),
    )
    env._initialize_open_position = MethodType(
        lambda self, *_args, **_kwargs: (
            None,
            float("nan"),
            3,
            pd.Timestamp("2025-01-01T00:00:00Z"),
        ),
        env,
    )
    env._append_open_trade = MethodType(lambda self, **_kwargs: None, env)
    return env


def _attempt_entry(env: Any, *, order_id: str = "synthetic-order-1") -> None:
    env._try_enter_position(
        1,
        0.01,
        2.0,
        _bar_with_exact_ticks(),
        pd.Series(dtype=float),
        pd.Timestamp("2025-01-01T00:00:00Z"),
        1,
        100.0,
        100.25,
        pd.Timestamp("2025-01-01T00:01:00Z"),
        order_id=order_id,
        fill_bar_idx=7,
        decision_bar_idx=3,
    )


def _staged_open(_risk: FuturesOrderRisk) -> FuturesStagedOpen:
    account = AccountState(initial_balance=100_000.0)
    lots = _risk.contracts / 4
    position = Position(
        1,
        lots,
        100.25,
        10.0,
        100.0,
        initial_size=lots,
        futures_contracts=_risk.contracts,
    )
    return FuturesStagedOpen(position, account)


def test_verified_futures_admission_commits_exact_risk_and_position_together() -> None:
    supplied = _intent()
    env = _harness(lambda _context: supplied)

    _attempt_entry(env)

    snapshot = env._futures_simulator_account_transition.snapshot
    assert env.position is snapshot.position
    assert env.account is snapshot.account
    assert env.position is not None
    assert env.position.entry_price == 100.25
    assert snapshot.account_view.open_contracts == 1
    assert snapshot.account_view.open_risk_cents == 3_850
    assert snapshot.account_view.pending_contracts == 0
    assert snapshot.account_view.pending_risk_cents == 0
    assert snapshot.account_view.available_margin_cents == 9_000
    assert snapshot.account_view.risk_state_version == 1
    assert env.rejects == []


def test_source_context_mismatch_refuses_before_account_or_position_mutation() -> None:
    supplied = replace(_intent(), client_order_id="different-order")
    env = _harness(lambda _context: supplied)
    previous_account = env.account

    _attempt_entry(env)

    assert env.account is previous_account
    assert env.position is None
    assert env._futures_simulator_account_transition is None
    assert env.rejects == ["futures_risk_inputs_missing_or_mismatched"]


@pytest.mark.parametrize(
    "mismatch",
    ["quantity", "stop", "entry"],
    ids=("quantity", "stop", "entry"),
)
def test_source_order_geometry_mismatch_refuses_before_account_mutation(
    mismatch: str,
) -> None:
    if mismatch == "quantity":
        supplied = _intent(lots="0.5")
    elif mismatch == "stop":
        supplied = _intent(stop_ticks=398)
    else:
        supplied = _intent(entry_ticks=402)
    env = _harness(lambda _context: supplied)
    previous_account = env.account

    _attempt_entry(env)

    assert env.account is previous_account
    assert env.position is None
    assert env._futures_simulator_account_transition is None
    assert env.rejects == ["futures_risk_inputs_missing_or_mismatched"]


def test_stale_account_version_refuses_before_staging_position() -> None:
    initial = _intent()
    transition = FuturesSimulatorAccountTransition(
        execution_profile=initial.execution_profile,
        policy=initial.policy,
        account_view=initial.account,
        account=AccountState(initial_balance=100_000.0),
    )
    assert transition.admit_and_open(initial, _staged_open).allowed
    stale = replace(
        initial,
        client_order_id="synthetic-order-2",
        account=replace(initial.account, risk_state_version=0),
    )
    staged = False

    def stage(_risk: FuturesOrderRisk) -> FuturesStagedOpen:
        nonlocal staged
        staged = True
        return _staged_open(_risk)

    result = transition.admit_and_open(stale, stage)

    assert not result.allowed
    assert result.reason == "futures_risk_state_version_mismatch"
    assert not staged
    assert transition.snapshot.account_view.risk_state_version == 1
    assert transition.snapshot.position is not None


def test_identical_order_replay_is_idempotent_and_changed_payload_conflicts() -> None:
    intent = _intent()
    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    first = transition.admit_and_open(intent, _staged_open)
    replay = transition.admit_and_open(
        intent, lambda _risk: pytest.fail("replay must not stage again")
    )
    changed = replace(intent, stop_ticks=398)
    conflict = transition.admit_and_open(
        changed, lambda _risk: pytest.fail("conflict must not stage")
    )

    assert first.allowed
    assert replay.allowed and replay.replayed
    assert replay.snapshot is first.snapshot
    assert conflict.reason == "futures_client_order_id_conflict"
    assert transition.snapshot.account_view.risk_state_version == 1
    assert transition.snapshot.account_view.open_contracts == 1


def test_failed_position_stage_rolls_back_risk_and_can_be_retried() -> None:
    intent = _intent()
    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    before = transition.snapshot

    with pytest.raises(RuntimeError, match="stage failed"):
        transition.admit_and_open(
            intent,
            lambda _risk: (_ for _ in ()).throw(RuntimeError("stage failed")),
        )

    assert transition.snapshot is before
    committed = transition.admit_and_open(intent, _staged_open)
    assert committed.allowed
    assert committed.snapshot.account_view.risk_state_version == 1


def test_finite_depth_refuses_full_order_under_fill_or_kill_policy() -> None:
    insufficient = _intent(lots="0.5", available_contracts=1)
    transition = FuturesSimulatorAccountTransition(
        execution_profile=insufficient.execution_profile,
        policy=insufficient.policy,
        account_view=insufficient.account,
        account=AccountState(initial_balance=100_000.0),
    )
    before = transition.snapshot
    stage_calls: list[int] = []

    def stage_if_admitted(risk: FuturesOrderRisk) -> FuturesStagedOpen:
        stage_calls.append(risk.contracts)
        return _staged_open(risk)

    result = transition.admit_and_open(insufficient, stage_if_admitted)

    assert not result.allowed
    assert result.reason == "futures_execution_depth_insufficient"
    assert result.order_risk is not None and result.order_risk.contracts == 2
    assert stage_calls == []
    assert transition.snapshot is before


def test_partial_ioc_fills_only_available_contracts_and_reserves_actual_exposure() -> None:
    intent = _intent(
        lots="0.5",
        available_contracts=1,
        partial_fill_policy="partial_ioc",
        filled_contracts=1,
    )
    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    stage_contracts: list[int] = []

    def stage_filled_contracts(risk: FuturesOrderRisk) -> FuturesStagedOpen:
        stage_contracts.append(risk.contracts)
        return _staged_open(risk)

    result = transition.admit_and_open(intent, stage_filled_contracts)

    assert result.allowed
    assert result.order_risk is not None
    assert result.order_risk.contracts == 1
    assert result.order_risk.stop_risk_cents == 3_750
    assert stage_contracts == [1]
    assert result.snapshot.position is not None
    assert result.snapshot.position.futures_contracts == 1
    assert result.snapshot.position.size == 0.25
    assert result.snapshot.account_view.open_contracts == 1
    assert result.snapshot.account_view.open_risk_cents == 3_850
    assert result.snapshot.account_view.available_margin_cents == 9_000


def test_simulator_admits_depth_sweep_with_actual_fill_level_stop_risk() -> None:
    decision_ns = pd.Timestamp("2025-01-01T00:01:00Z").value
    book = FuturesDepthBook(
        instrument_id="MES",
        source_id="synthetic-source",
        channel_id="synthetic-channel",
        reset_epoch="synthetic-epoch-1",
        snapshot_sequence=12,
        source_sequence=12,
        event_index=0,
        source_time_ns=decision_ns - 100,
        received_at_ns=decision_ns - 50,
        available_at_ns=decision_ns - 50,
        sequence_contiguous=True,
        levels=(
            FuturesDepthLevel("bid", 400, 2),
            FuturesDepthLevel("ask", 401, 1),
            FuturesDepthLevel("ask", 402, 1),
        ),
    )
    intent = _intent(lots="0.5", decision_time_ns=decision_ns, matching_book=book)
    assert tuple((fill.price_ticks, fill.contracts) for fill in intent.depth_sweep.fills) == (
        (401, 1),
        (402, 1),
    )
    assert intent.filled_stop_risk_cents == 8_750

    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    result = transition.admit_and_open(intent, _staged_open)

    assert result.allowed
    assert result.order_risk is not None
    assert result.order_risk.stop_risk_cents == 8_750


def test_partial_ioc_cannot_use_depth_to_bypass_requested_order_risk_limits() -> None:
    intent = _intent(
        lots="0.5",
        max_contracts=1,
        available_contracts=1,
        partial_fill_policy="partial_ioc",
        filled_contracts=1,
    )
    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    stage_calls: list[int] = []

    def stage_contract_limit_check(risk: FuturesOrderRisk) -> FuturesStagedOpen:
        stage_calls.append(risk.contracts)
        return _staged_open(risk)

    result = transition.admit_and_open(intent, stage_contract_limit_check)

    assert not result.allowed
    assert result.reason == "contract_limit"
    assert result.order_risk is not None and result.order_risk.contracts == 2
    assert stage_calls == []
    assert transition.snapshot.position is None


def test_partial_ioc_refuses_when_filled_contract_risk_is_not_integral_cents() -> None:
    base = _intent(
        lots="0.5",
        available_contracts=1,
        partial_fill_policy="partial_ioc",
        filled_contracts=1,
    )
    instrument = replace(base.instrument, multiplier_num=1, multiplier_den=50)
    profile = replace(base.execution_profile, instrument=instrument)
    intent = replace(base, instrument=instrument, execution_profile=profile)
    transition = FuturesSimulatorAccountTransition(
        execution_profile=profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    stage_calls: list[int] = []

    def stage_integral_risk_check(risk: FuturesOrderRisk) -> FuturesStagedOpen:
        stage_calls.append(risk.contracts)
        return _staged_open(risk)

    result = transition.admit_and_open(intent, stage_integral_risk_check)

    assert not result.allowed
    assert result.reason == "futures_partial_risk_not_integral_cents"
    assert result.order_risk is not None and result.order_risk.contracts == 2
    assert stage_calls == []
    assert transition.snapshot.position is None


def test_execution_evidence_rejects_partial_or_over_depth_fill_claims() -> None:
    with pytest.raises(ValueError, match="fill_or_kill evidence cannot report a partial fill"):
        _intent(lots="0.5", available_contracts=2, filled_contracts=1)

    with pytest.raises(ValueError, match="exceeds request or executable depth"):
        _intent(
            lots="0.5",
            available_contracts=1,
            partial_fill_policy="partial_ioc",
            filled_contracts=2,
        )


def test_partial_ioc_entry_path_records_filled_and_cancelled_contracts() -> None:
    intent = _intent(
        lots="0.5",
        available_contracts=1,
        partial_fill_policy="partial_ioc",
        filled_contracts=1,
    )
    env = _harness(lambda _context: intent)
    env.futures_execution_profile = intent.execution_profile
    env.broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0, commission_per_lot=17.0),
        contract_size=float(intent.execution_profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=intent.execution_profile,
    )
    env._build_entry_levels = MethodType(
        lambda self, *_args, **_kwargs: (100.25, 99.75, 101.0, 0.5, True, None), env
    )
    captured: list[dict[str, Any]] = []
    env._append_open_trade = MethodType(lambda self, **kwargs: captured.append(kwargs), env)

    _attempt_entry(env)

    assert env.rejects == []
    assert env.position is not None
    assert env.position.futures_contracts == 1
    assert env.position.size == 0.25
    assert env.position.futures_entry_fee_cents_total == 50
    assert env.position.futures_exit_fee_cents_total == 50
    assert len(captured) == 1
    metadata = captured[0]["execution_meta"]
    assert metadata["futures_requested_contracts"] == 2
    assert metadata["futures_filled_contracts"] == 1
    assert metadata["futures_cancelled_contracts"] == 1


def test_trading_environment_passes_each_depth_fill_into_broker_position() -> None:
    decision_ns = pd.Timestamp("2025-01-01T00:01:00Z").value
    book = FuturesDepthBook(
        instrument_id="MES",
        source_id="synthetic-source",
        channel_id="synthetic-channel",
        reset_epoch="synthetic-epoch-1",
        snapshot_sequence=12,
        source_sequence=12,
        event_index=0,
        source_time_ns=decision_ns - 100,
        received_at_ns=decision_ns - 50,
        available_at_ns=decision_ns - 50,
        sequence_contiguous=True,
        levels=(
            FuturesDepthLevel("bid", 400, 2),
            FuturesDepthLevel("ask", 401, 1),
            FuturesDepthLevel("ask", 402, 1),
        ),
    )
    intent = _intent(lots="0.5", decision_time_ns=decision_ns, matching_book=book)
    env = _harness(lambda _context: intent)
    env.futures_execution_profile = intent.execution_profile
    env.broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0),
        contract_size=float(intent.execution_profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=intent.execution_profile,
    )
    env._build_entry_levels = MethodType(
        lambda self, *_args, **_kwargs: (100.25, 99.75, 101.0, 0.5, True, None), env
    )

    _attempt_entry(env)

    assert env.rejects == []
    assert env.position is not None
    assert env.position.futures_entry_fill_ticks == ((401, 1), (402, 1))
    assert env.position.entry_price == pytest.approx(100.375)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("source_id", "different-source"),
        ("channel_id", "different-channel"),
        ("reset_epoch", "different-epoch"),
        ("source_sequence", 13),
    ],
)
def test_verified_order_refuses_depth_book_with_different_quote_identity(
    field_name: str, value: str | int
) -> None:
    intent = _intent()
    book = intent.execution.matching_book
    if field_name == "source_id":
        assert isinstance(value, str)
        mismatched_book = replace(book, source_id=value)
    elif field_name == "channel_id":
        assert isinstance(value, str)
        mismatched_book = replace(book, channel_id=value)
    elif field_name == "reset_epoch":
        assert isinstance(value, str)
        mismatched_book = replace(book, reset_epoch=value)
    else:
        assert field_name == "source_sequence"
        assert isinstance(value, int)
        mismatched_book = replace(book, source_sequence=value)

    with pytest.raises(ValueError, match="identity"):
        _intent(matching_book=mismatched_book)


def test_execution_evidence_requires_ack_and_fill_report_chronology() -> None:
    intent = _intent()

    with pytest.raises(ValueError, match="acknowledgement"):
        replace(intent.execution, acknowledgement_time_ns=intent.execution.order_time_ns - 1)

    with pytest.raises(ValueError, match="fill report"):
        replace(intent.execution, fill_report_time_ns=intent.execution.fill_time_ns - 1)


def test_broker_keeps_per_level_basis_when_partially_closing_futures_position() -> None:
    intent = _intent(lots="0.5")
    broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0),
        contract_size=float(intent.execution_profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=intent.execution_profile,
    )
    account = AccountState(initial_balance=100_000.0)
    position = broker.open_futures_position(
        account,
        1,
        lots=intent.lots,
        contracts=2,
        decision_time_ns=intent.decision_time_ns,
        fill_time_ns=intent.execution.fill_time_ns,
        available_contracts=2,
        fill_bid_ticks=400,
        fill_ask_ticks=401,
        fill_levels=((401, 1), (402, 1)),
    )

    assert position is not None
    assert position.entry_price == pytest.approx(100.375)
    assert position.futures_entry_fill_ticks == ((401, 1), (402, 1))

    first_pnl, first_fill = broker.close_position(
        account,
        position,
        (100.75, 100.75),
        contracts=1,
        exit_fill_levels=((403, 1),),
    )

    assert first_pnl == pytest.approx(24.50)
    assert first_fill == pytest.approx(100.75)
    assert position.futures_closed_entry_fill_ticks_last == ((401, 1),)
    assert position.futures_exit_fill_ticks_last == ((403, 1),)
    assert position.futures_gross_pnl_cents_last == 2_500
    remaining_entry_fills = cast(tuple[tuple[int, int], ...], position.futures_entry_fill_ticks)
    assert remaining_entry_fills == ((402, 1),)
    assert position.entry_price == pytest.approx(100.5)

    final_pnl, _ = broker.close_position(
        account,
        position,
        (100.5, 100.5),
        contracts=1,
        exit_fill_levels=((402, 1),),
    )

    assert final_pnl == pytest.approx(-0.50)
    remaining_entry_fills = cast(tuple[tuple[int, int], ...], position.futures_entry_fill_ticks)
    assert remaining_entry_fills == ()
    assert position.futures_contracts == 0


def test_futures_close_prices_each_exit_level_and_requires_exact_depth_levels() -> None:
    intent = _intent(lots="0.5")
    broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0),
        contract_size=float(intent.execution_profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=intent.execution_profile,
    )
    account = AccountState(initial_balance=100_000.0)
    position = broker.open_futures_position(
        account,
        1,
        lots=intent.lots,
        contracts=2,
        decision_time_ns=intent.decision_time_ns,
        fill_time_ns=intent.execution.fill_time_ns,
        available_contracts=2,
        fill_bid_ticks=400,
        fill_ask_ticks=401,
        fill_levels=((401, 1), (402, 1)),
    )
    assert position is not None
    before = (account.balance, position.size, position.futures_contracts)

    with pytest.raises(ValueError, match="exact finite-depth exit fill levels"):
        broker.close_position(account, position, (100.75, 100.75), contracts=2)

    assert (account.balance, position.size, position.futures_contracts) == before

    pnl, fill = broker.close_position(
        account,
        position,
        (100.75, 100.75),
        contracts=2,
        exit_fill_levels=((403, 1), (402, 1)),
    )

    assert fill == pytest.approx(100.625)
    assert pnl == pytest.approx(24.0)
    assert position.futures_closed_entry_fill_ticks_last == ((401, 1), (402, 1))
    assert position.futures_exit_fill_ticks_last == ((403, 1), (402, 1))
    assert position.futures_gross_pnl_cents_last == 2_500

    accounting = cast(Any, object.__new__(_AccountingHarness))
    accounting.position = position
    accounting.broker = broker
    accounting.trade_log = []
    accounting._pending_fill_cost_provenance = None
    accounting._active_step_execution = None
    accounting._last_realized_close_pnl = None
    accounting._last_realized_close_r = None
    accounting._pending_realized_r = None
    close_record = {"type": "tp_close", "pnl": pnl}
    accounting._stamp_exit(close_record, fill)

    assert close_record["gross_price_pnl"] == pytest.approx(25.0)
    assert close_record["futures_entry_fill_levels"] == ((401, 1), (402, 1))
    assert close_record["futures_exit_fill_levels"] == ((403, 1), (402, 1))
    assert close_record["net_pnl"] == pytest.approx(23.0)


def test_close_adapter_sweeps_finite_exit_depth_and_retains_residual_position() -> None:
    intent = _intent(lots="0.5")
    broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0),
        contract_size=float(intent.execution_profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=intent.execution_profile,
    )
    account = AccountState(initial_balance=100_000.0)
    position = broker.open_futures_position(
        account,
        1,
        lots=intent.lots,
        contracts=2,
        decision_time_ns=intent.decision_time_ns,
        fill_time_ns=intent.execution.fill_time_ns,
        available_contracts=2,
        fill_bid_ticks=400,
        fill_ask_ticks=401,
        fill_levels=((401, 1), (402, 1)),
    )
    assert position is not None
    env = cast(Any, object.__new__(_CloseHarness))
    env.asset_class = "futures"
    env.account = account
    env.broker = broker
    env.position = position
    exit_book = FuturesDepthBook(
        instrument_id="MES",
        source_id="close-feed",
        channel_id="depth",
        reset_epoch="epoch-1",
        snapshot_sequence=5,
        source_sequence=6,
        event_index=2,
        source_time_ns=100,
        received_at_ns=110,
        available_at_ns=110,
        sequence_contiguous=True,
        levels=(FuturesDepthLevel("bid", 403, 1), FuturesDepthLevel("ask", 404, 1)),
    )
    before = (account.balance, position.size, position.futures_contracts)

    with pytest.raises(ValueError, match="identified finite-depth exit book"):
        env._close_at_quote(position, (100.75, 101.0), contracts=2)

    assert (account.balance, position.size, position.futures_contracts) == before

    pnl, fill = env._close_at_quote(
        position,
        (100.75, 101.0),
        contracts=2,
        exit_depth_book=exit_book,
        order_arrival_time_ns=120,
    )

    assert pnl == pytest.approx(24.50)
    assert fill == pytest.approx(100.75)
    assert position.futures_contracts == 1
    assert position.futures_entry_fill_ticks == ((402, 1),)
    assert position.futures_exit_fill_ticks_last == ((403, 1),)
    assert env._pending_fill_cost_provenance["futures_exit_book"] == {
        "instrument_id": "MES",
        "source_id": "close-feed",
        "channel_id": "depth",
        "reset_epoch": "epoch-1",
        "snapshot_sequence": 5,
        "source_sequence": 6,
        "event_index": 2,
        "source_time_ns": 100,
        "received_at_ns": 110,
        "available_at_ns": 110,
        "order_arrival_time_ns": 120,
        "requested_contracts": 2,
        "filled_contracts": 1,
        "cancelled_contracts": 1,
        "exit_fill_levels": ((403, 1),),
    }


def test_partial_close_retains_full_reservation_until_position_is_flat() -> None:
    intent = _intent(lots="0.5")
    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    opened = transition.admit_and_open(intent, _staged_open)
    assert opened.snapshot.position is not None
    position = opened.snapshot.position

    partial_position = replace(position, size=0.25, futures_contracts=1)
    partial_account = AccountState(initial_balance=opened.snapshot.account.initial_balance)
    original_size = position.size
    original_contracts = position.futures_contracts

    def publish_partial_close() -> None:
        position.size = partial_position.size
        position.futures_contracts = partial_position.futures_contracts

    def rollback_partial_close() -> None:
        position.size = original_size
        position.futures_contracts = original_contracts

    assert transition.commit_close(
        position,
        partial_position,
        partial_account,
        publish_environment=publish_partial_close,
        rollback_environment=rollback_partial_close,
    )
    assert transition.snapshot.account_view.open_risk_cents == 7_700
    assert transition.snapshot.account_view.open_contracts == 1

    full_position = replace(position, size=0.0, futures_contracts=0)
    full_account = AccountState(initial_balance=opened.snapshot.account.initial_balance)

    def publish_full_close() -> None:
        position.size = full_position.size
        position.futures_contracts = full_position.futures_contracts

    def rollback_full_close() -> None:
        position.size = partial_position.size
        position.futures_contracts = partial_position.futures_contracts

    assert transition.commit_close(
        position,
        full_position,
        full_account,
        publish_environment=publish_full_close,
        rollback_environment=rollback_full_close,
    )
    assert transition.snapshot.position is None
    assert transition.snapshot.account_view.open_risk_cents == 0
    assert transition.snapshot.account_view.open_contracts == 0
    assert transition.snapshot.account_view.available_margin_cents == 10_000
    assert transition.snapshot.account_view.risk_state_version == 3


def test_odd_cent_policy_fee_is_allocated_once_across_partial_and_final_fills() -> None:
    intent = _intent(lots="0.5", round_trip_fee_cents=101)
    broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0, commission_per_lot=17.0),
        contract_size=float(intent.execution_profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=intent.execution_profile,
    )
    account = AccountState(initial_balance=100_000.0)
    position = broker.open_futures_position(
        account,
        1,
        lots=intent.lots,
        contracts=2,
        decision_time_ns=intent.decision_time_ns,
        fill_time_ns=intent.execution.fill_time_ns,
        available_contracts=intent.execution.available_contracts,
        fill_bid_ticks=401,
        fill_ask_ticks=401,
        fill_levels=((401, 2),),
    )
    assert position is not None
    assert account.balance == pytest.approx(99_999.00)
    assert position.futures_entry_fee_cents_total == 100
    assert position.futures_exit_fee_cents_total == 102

    open_row = {
        "type": "open",
        "position_id": position.position_id,
        **_open_commission_fields(broker, position),
    }
    assert open_row["entry_commission"] == pytest.approx(1.00)
    assert open_row["commission_per_lot"] == pytest.approx(2.00)
    assert open_row["futures_round_trip_fee_cents_per_contract"] == 101
    assert open_row["futures_round_trip_fee_cents_total"] == 202
    accounting = cast(Any, object.__new__(_AccountingHarness))
    accounting.position = position
    accounting.broker = broker
    accounting.trade_log = [open_row]
    accounting._pending_fill_cost_provenance = None
    accounting._active_step_execution = None
    accounting._last_realized_close_pnl = None
    accounting._last_realized_close_r = None
    accounting._pending_realized_r = None
    close_times: list[int] = []
    accounting._futures_simulator_account_transition = SimpleNamespace(
        record_verified_close_time=close_times.append
    )

    partial_pnl, partial_fill = broker.close_position(
        account, position, (100.25, 100.25), size=0.25, exit_fill_levels=((401, 1),)
    )
    partial = {
        "type": "tp_partial_close",
        "pnl": partial_pnl,
        "size": 0.25,
        "fill_quote_source": "tick",
        "actual_tick_time": pd.Timestamp(intent.decision_time_ns + 10, unit="ns", tz="UTC"),
    }
    accounting._stamp_exit(partial, partial_fill)

    final_pnl, final_fill = broker.close_position(
        account, position, (100.25, 100.25), exit_fill_levels=((401, 1),)
    )
    final = {
        "type": "tp_close",
        "pnl": final_pnl,
        "fill_quote_source": "tick",
        "actual_tick_time": pd.Timestamp(intent.decision_time_ns + 20, unit="ns", tz="UTC"),
    }
    accounting._stamp_exit(final, final_fill)

    assert partial["futures_entry_fee_allocated_cents"] == 50
    assert partial["futures_exit_fee_cents"] == 51
    assert partial["futures_contracts_closed"] == 1
    assert final["futures_entry_fee_allocated_cents"] == 50
    assert final["futures_exit_fee_cents"] == 51
    assert final["futures_contracts_closed"] == 1
    assert partial["commission_per_lot"] == pytest.approx(2.04)
    assert final["commission_per_lot"] == pytest.approx(2.04)
    assert partial["futures_round_trip_fee_cents_total"] == 202
    assert final["futures_round_trip_fee_cents_total"] == 202
    assert open_row["entry_commission"] == pytest.approx(1.00)
    assert open_row["commission_per_lot"] == pytest.approx(2.00)
    assert (
        sum(cast(int, record["futures_entry_fee_allocated_cents"]) for record in (partial, final))
        == 100
    )
    assert sum(cast(int, record["futures_exit_fee_cents"]) for record in (partial, final)) == 102
    assert account.balance == pytest.approx(99_997.98)
    assert position.futures_entry_fee_cents_remaining == 0
    assert position.futures_exit_fee_cents_remaining == 0
    assert position.futures_contracts == 0
    assert close_times == [intent.decision_time_ns + 10, intent.decision_time_ns + 20]
    assert (
        _verified_tick_close_time_ns(
            {"fill_quote_source": "tick", "actual_tick_time": "malformed-time"}
        )
        is None
    )


def test_futures_partial_close_rejects_fractional_contract_before_mutation() -> None:
    intent = _intent()
    broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0, commission_per_lot=17.0),
        contract_size=float(intent.execution_profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=intent.execution_profile,
    )
    account = AccountState(initial_balance=100_000.0)
    position = broker.open_futures_position(
        account,
        1,
        lots=intent.lots,
        contracts=1,
        decision_time_ns=intent.decision_time_ns,
        fill_time_ns=intent.execution.fill_time_ns,
        available_contracts=intent.execution.available_contracts,
        fill_bid_ticks=401,
        fill_ask_ticks=401,
        fill_levels=((401, 1),),
    )
    assert position is not None
    before = (
        account.balance,
        account.equity,
        position.size,
        position.futures_contracts,
        position.futures_entry_fee_cents_remaining,
        position.futures_exit_fee_cents_remaining,
    )

    with pytest.raises(ValueError, match="integer number of mapped futures contracts"):
        broker.close_position(account, position, (100.25, 100.25), size=0.125)

    assert (
        account.balance,
        account.equity,
        position.size,
        position.futures_contracts,
        position.futures_entry_fee_cents_remaining,
        position.futures_exit_fee_cents_remaining,
    ) == before


def test_futures_partial_close_can_address_contracts_without_decimal_lot_size() -> None:
    intent = _intent(
        lots="1",
        round_trip_fee_cents=101,
        max_contracts=3,
        available_contracts=3,
    )
    mapping = replace(intent.mapping, contracts_per_lot_num=3)
    profile = replace(intent.execution_profile, mapping=mapping)
    broker = Broker(
        cost_model=CostModel(point_size=0.25, point_value=1.0, commission_per_lot=17.0),
        contract_size=float(profile.multiplier_per_lot),
        asset_class="futures",
        futures_execution_profile=profile,
    )
    account = AccountState(initial_balance=100_000.0)
    position = broker.open_futures_position(
        account,
        1,
        lots="1",
        contracts=3,
        decision_time_ns=intent.decision_time_ns,
        fill_time_ns=intent.execution.fill_time_ns,
        available_contracts=intent.execution.available_contracts,
        fill_bid_ticks=401,
        fill_ask_ticks=401,
        fill_levels=((401, 3),),
    )
    assert position is not None

    pnl, fill = broker.close_position(
        account, position, (100.25, 100.25), contracts=1, exit_fill_levels=((401, 1),)
    )

    assert pnl == pytest.approx(-0.51)
    assert fill == pytest.approx(100.25)
    assert position.futures_contracts == 2
    assert position.size == pytest.approx(2 / 3)
    assert position.futures_entry_fee_cents_remaining == 100
    assert position.futures_exit_fee_cents_remaining == 102
    assert account.balance == pytest.approx(99_997.99)


def test_full_close_publish_failure_rolls_back_environment_and_reservation() -> None:
    intent = _intent()
    transition = FuturesSimulatorAccountTransition(
        execution_profile=intent.execution_profile,
        policy=intent.policy,
        account_view=intent.account,
        account=AccountState(initial_balance=100_000.0),
    )
    opened = transition.admit_and_open(intent, _staged_open)
    position = opened.snapshot.position
    assert position is not None
    before = transition.snapshot
    old_size = position.size
    old_contracts = position.futures_contracts
    environment_position: Position | None = position

    def fail_publish() -> None:
        nonlocal environment_position
        position.size = 0.0
        position.futures_contracts = 0
        environment_position = None
        raise RuntimeError("publish failed")

    def rollback() -> None:
        nonlocal environment_position
        position.size = old_size
        position.futures_contracts = old_contracts
        environment_position = position

    with pytest.raises(RuntimeError, match="publish failed"):
        transition.commit_close(
            position,
            replace(position, size=0.0, futures_contracts=0),
            AccountState(initial_balance=100_000.0),
            publish_environment=fail_publish,
            rollback_environment=rollback,
        )

    assert transition.snapshot is before
    assert environment_position is position
    assert position.size == old_size
    assert transition.snapshot.account_view.open_risk_cents == 3_850


def test_full_close_wrapper_rolls_back_published_environment_after_commit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent = _intent()
    entry_env = _harness(lambda _context: intent)
    _attempt_entry(entry_env)
    transition = entry_env._futures_simulator_account_transition
    position = entry_env.position
    assert transition is not None
    assert position is not None
    # This wrapper intentionally uses a minimal fake broker, so attach the exact
    # contract quantity that the admission transition already reserved.
    position.futures_contracts = 1

    class _CloseBroker(_Broker):
        futures_execution_profile = intent.execution_profile

        def requested_futures_close_contracts(
            self,
            position: Position,
            *,
            size: float | None = None,
            contracts: int | None = None,
        ) -> int:
            del size
            return position.futures_contracts if contracts is None else contracts

        def close_position(
            self,
            account: AccountState,
            position: Position,
            quote: tuple[float, float],
            size: float | None = None,
            contracts: int | None = None,
            exit_fill_levels: tuple[tuple[int, int], ...] | None = None,
        ) -> tuple[float, float]:
            del size, contracts, exit_fill_levels
            account.close_trade(-1.0)
            position.size = 0.0
            position.margin_used = 0.0
            position.futures_contracts = 0
            return -1.0, quote[0]

    env = cast(Any, object.__new__(_CloseHarness))
    env.asset_class = "futures"
    env.account = entry_env.account
    env.broker = _CloseBroker()
    env.position = position
    env._futures_simulator_account_transition = transition
    env._pending_futures_closed_position = None
    old_account = env.account
    old_position = replace(position)
    old_snapshot = transition.snapshot

    def fail_after_publish(
        _position: Position,
        _staged_position: Position,
        _staged_account: AccountState,
        *,
        publish_environment: Any,
        rollback_environment: Any,
    ) -> bool:
        try:
            publish_environment()
            raise RuntimeError("synthetic commit failure")
        except RuntimeError:
            rollback_environment()
            raise

    monkeypatch.setattr(transition, "commit_close", fail_after_publish)

    with pytest.raises(RuntimeError, match="synthetic commit failure"):
        env._close_at_quote(
            position,
            (100.0, 100.25),
            exit_depth_book=FuturesDepthBook(
                instrument_id="MES",
                source_id="close-feed",
                channel_id="depth",
                reset_epoch="epoch-1",
                snapshot_sequence=1,
                source_sequence=1,
                event_index=0,
                source_time_ns=100,
                received_at_ns=110,
                available_at_ns=110,
                sequence_contiguous=True,
                levels=(FuturesDepthLevel("bid", 400, 2), FuturesDepthLevel("ask", 401, 2)),
            ),
            order_arrival_time_ns=120,
        )

    assert transition.snapshot is old_snapshot
    assert env.account is old_account
    assert env.position is position
    assert env._pending_futures_closed_position is None
    assert position == old_position


def test_constructed_trading_env_reaches_exact_futures_entry_transition() -> None:
    index = pd.date_range("2025-01-06T14:30:00Z", periods=8, freq="min")
    count = len(index)
    bars = pd.DataFrame(
        {
            "open": np.full(count, 100.0),
            "high": np.full(count, 101.0),
            "low": np.full(count, 99.5),
            "close": np.full(count, 100.5),
            "spread": np.full(count, 0.25),
            "session_id": np.ones(count, dtype=np.int64),
            "open_ticks": np.full(count, 400, dtype=np.int64),
            "high_ticks": np.full(count, 404, dtype=np.int64),
            "low_ticks": np.full(count, 398, dtype=np.int64),
            "close_ticks": np.full(count, 402, dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "last_swing_low": np.full(count, 99.75),
            "last_swing_high": np.full(count, 101.0),
        },
        index=index,
    )
    profile = _intent().execution_profile
    provider_contexts: list[FuturesPendingOrderContext] = []

    def provider(context: FuturesPendingOrderContext) -> FuturesVerifiedOrderInput:
        provider_contexts.append(context)
        intent = _intent(
            client_order_id=context.client_order_id,
            decision_time_ns=context.decision_time_ns,
            account=context.account or _account_view(context.decision_time_ns),
            decision_bar_index=context.decision_bar_index,
            decision_bar_ohlc_ticks=context.bar_ohlc_ticks,
            lots=context.lots,
            entry_ticks=context.entry_ticks,
            stop_ticks=context.stop_ticks,
        )
        return replace(
            intent,
            execution=replace(
                intent.execution,
                arrival_time_ns=context.decision_time_ns + 20,
                fill_time_ns=context.decision_time_ns + 50,
                acknowledgement_time_ns=context.decision_time_ns + 10,
                fill_report_time_ns=context.decision_time_ns + 60,
            ),
        )

    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        episodic=False,
        block_overnight=False,
        asset_class="futures",
        futures_execution_profile=profile,
        futures_admission_provider=provider,
        instrument_symbol="MES",
        contract_size=200.0,
        cost_model=CostModel(point_size=0.25, point_value=1.0, spread_points=0.25),
    )
    setattr(  # noqa: B010 - bind the test method dynamically for this harness instance.
        env,
        "_build_entry_levels",
        MethodType(lambda self, *_args, **_kwargs: (100.25, 99.75, 101.0, 0.25, True, None), env),
    )
    fill_times: list[pd.Timestamp] = []

    def initialize_open_position(self: TradingEnv, *args: Any, **_kwargs: Any) -> tuple[Any, ...]:
        fill_times.append(pd.Timestamp(args[8]))
        return (3, 0, 3, pd.Timestamp("2025-01-06T14:30:00Z"))

    setattr(env, "_initialize_open_position", MethodType(initialize_open_position, env))  # noqa: B010
    setattr(env, "_append_open_trade", MethodType(lambda self, **_kwargs: None, env))  # noqa: B010

    env._try_enter_position(
        1,
        0.01,
        2.0,
        env._bar_at(3),
        pd.Series(dtype=float),
        index[3],
        1,
        100.0,
        100.25,
        index[4],
        order_id="trading-env-synthetic-order",
        fill_bar_idx=4,
        decision_bar_idx=3,
    )

    assert len(provider_contexts) == 1
    assert provider_contexts[0].execution_profile_id == profile.profile_id
    assert provider_contexts[0].lots == "0.25"
    assert provider_contexts[0].entry_ticks == 401
    assert provider_contexts[0].stop_ticks == 399
    assert fill_times == [
        pd.Timestamp(provider_contexts[0].decision_time_ns + 50, unit="ns", tz="UTC")
    ]
    assert env.position is not None
    assert env.broker.asset_class == "futures"
    assert env._futures_simulator_account_transition is not None
    assert env._futures_simulator_account_transition.snapshot.position is env.position
    assert env._futures_simulator_account_transition.snapshot.account is env.account
    assert env._futures_simulator_account_transition.snapshot.account_view.open_contracts == 1
    assert env._futures_simulator_account_transition.snapshot.account_view.open_risk_cents == 3_850
    assert env._futures_simulator_account_transition.snapshot.account_view.equity_cents == 9_998_700

    position = env.position
    assert position is not None
    close_time_ns = provider_contexts[0].decision_time_ns + 100
    pnl, fill_price = env._close_at_quote(
        position,
        (100.0, 100.25),
        exit_depth_book=FuturesDepthBook(
            instrument_id="MES",
            source_id="close-feed",
            channel_id="depth",
            reset_epoch="epoch-1",
            snapshot_sequence=1,
            source_sequence=1,
            event_index=0,
            source_time_ns=close_time_ns - 100,
            received_at_ns=close_time_ns - 50,
            available_at_ns=close_time_ns - 50,
            sequence_contiguous=True,
            levels=(FuturesDepthLevel("bid", 400, 1), FuturesDepthLevel("ask", 401, 1)),
        ),
        order_arrival_time_ns=close_time_ns,
    )
    assert isinstance(pnl, float)
    assert fill_price == pytest.approx(100.0)
    assert env.position is None
    assert env._futures_simulator_account_transition.snapshot.position is None
    assert env._futures_simulator_account_transition.snapshot.account_view.open_contracts == 0
    assert env._futures_simulator_account_transition.snapshot.account_view.open_risk_cents == 0
    assert env._pending_futures_closed_position is position

    close_time = pd.Timestamp(close_time_ns, unit="ns", tz="UTC")
    env._stamp_exit(
        {
            "type": "close",
            "pnl": pnl,
            "fill_quote_source": "tick",
            "actual_tick_time": close_time,
            "fill_time": close_time,
        },
        fill_price,
    )
    assert env._pending_futures_closed_position is None
    assert (
        env._futures_simulator_account_transition.snapshot.account_view.observed_at_ns
        == close_time_ns
    )


def test_invalid_quote_chronology_is_rejected_by_exact_input_contract() -> None:
    valid = _intent()

    with pytest.raises(ValueError, match="decision cannot precede quote availability"):
        replace(valid, quote_received_ns=valid.decision_time_ns + 1)


def test_mutable_decision_bar_ticks_are_rejected_by_exact_input_contract() -> None:
    valid = _intent()
    mutable_ticks = [400, 404, 398, 402]

    with pytest.raises(ValueError, match="decision_bar_ohlc_ticks"):
        replace(valid, decision_bar_ohlc_ticks=mutable_ticks)  # type: ignore[arg-type]

    mutable_ticks[0] = 401
    assert valid.decision_bar_ohlc_ticks == (400, 404, 398, 402)


def test_stale_quote_is_rejected_by_execution_profile_age_bound() -> None:
    valid = _intent()
    stale_source_time = valid.quote_received_ns - valid.execution_profile.max_quote_age_ns - 1

    with pytest.raises(ValueError, match="quote exceeds the execution profile age bound"):
        replace(
            valid,
            quote_source_ns=stale_source_time,
            execution=replace(
                valid.execution,
                matching_book=replace(
                    valid.execution.matching_book, source_time_ns=stale_source_time
                ),
            ),
        )


def test_quote_arrival_too_old_at_decision_is_refused() -> None:
    valid = _intent()
    max_age = valid.execution_profile.max_quote_age_ns
    received_at = valid.decision_time_ns - max_age - 1
    source_time = received_at - 10

    with pytest.raises(ValueError, match="quote exceeds the decision-time age bound"):
        replace(
            valid,
            quote_source_ns=source_time,
            quote_received_ns=received_at,
            execution=replace(
                valid.execution,
                matching_book=replace(
                    valid.execution.matching_book,
                    source_time_ns=source_time,
                    received_at_ns=received_at,
                    available_at_ns=received_at,
                ),
            ),
        )


def test_refused_futures_reversal_preserves_existing_position() -> None:
    calls: list[str] = []
    env = _harness(lambda _context: None, asset_class="futures")
    env.position = SimpleNamespace(direction=-1)
    env.tick_execution_required = True
    env.randomized_fill_latency_ms = 10.0
    env._resolve_randomized_tick_quote = MethodType(
        lambda self, *_args, **_kwargs: calls.append("tick_close"), env
    )
    env._close_opposing_position = MethodType(
        lambda self, *_args, **_kwargs: calls.append("close_position"), env
    )
    previous_position = env.position

    _attempt_entry(env)

    assert calls == []
    assert env.position is previous_position
    assert env.rejects == ["futures_risk_inputs_missing_or_mismatched"]


@pytest.mark.parametrize(
    ("bar", "decision_bar_index"),
    [
        (BarView(100.0, 101.0, 99.5, 100.5), 3),
        (
            BarView(
                100.0,
                101.0,
                99.5,
                100.5,
                # Deliberately pass a runtime-invalid float to test input refusal.
                open_ticks=cast(Any, 400.0),
                high_ticks=404,
                low_ticks=398,
                close_ticks=402,
            ),
            3,
        ),
        (_bar_with_exact_ticks(), None),
    ],
    ids=("missing_ticks", "noninteger_ticks", "missing_decision_bar_index"),
)
def test_invalid_futures_bar_ticks_refuse_before_provider_call(
    bar: BarView, decision_bar_index: int | None
) -> None:
    provider_calls: list[FuturesPendingOrderContext] = []

    def provider(context: FuturesPendingOrderContext) -> FuturesVerifiedOrderInput:
        provider_calls.append(context)
        return _intent()

    env = _harness(provider)
    env._source_bars = {} if decision_bar_index is None else {decision_bar_index: bar}
    previous_account = env.account

    env._try_enter_position(
        1,
        0.01,
        2.0,
        bar,
        pd.Series(dtype=float),
        pd.Timestamp("2025-01-01T00:00:00Z"),
        1,
        100.0,
        100.25,
        pd.Timestamp("2025-01-01T00:01:00Z"),
        order_id="synthetic-order-1",
        fill_bar_idx=7,
        decision_bar_idx=decision_bar_index,
    )

    assert provider_calls == []
    assert env.account is previous_account
    assert env.position is None
    expected_reason = (
        "futures_risk_inputs_missing_or_mismatched"
        if decision_bar_index is None
        else "futures_exact_tick_geometry_missing_or_mismatched"
    )
    assert env.rejects == [expected_reason]


def test_non_futures_entry_keeps_legacy_provider_free_path() -> None:
    env = _harness(
        lambda _context: pytest.fail("non-futures must not call futures provider"),
        asset_class="non_futures",
    )
    opened: list[int] = []
    setattr(env, "_entry_risk_capacity_allows", MethodType(lambda self, *_args: True, env))  # noqa: B010

    def open_entry_position(self: _Harness, *_args: Any) -> tuple[float, bool]:
        opened.append(1)
        return float(self.account.equity), True

    setattr(env, "_open_entry_position", MethodType(open_entry_position, env))  # noqa: B010

    _attempt_entry(env)

    assert opened == [1]
    assert env.rejects == []


def test_futures_admission_validates_bar_ticks_against_profile_tick_size_not_cost_model() -> None:
    provider_calls: list[FuturesPendingOrderContext] = []

    def provider(context: FuturesPendingOrderContext) -> FuturesVerifiedOrderInput:
        provider_calls.append(context)
        return _intent(
            client_order_id=context.client_order_id,
            decision_time_ns=context.decision_time_ns,
            account=context.account or _account_view(context.decision_time_ns),
            decision_bar_index=context.decision_bar_index,
            decision_bar_ohlc_ticks=context.bar_ohlc_ticks,
            lots=context.lots,
            entry_ticks=context.entry_ticks,
            stop_ticks=context.stop_ticks,
        )

    env = _harness(provider)
    # Legacy CFD default point_size differs from the profile's 0.25 futures tick size.
    env.cost_model = CostModel(point_size=0.01, point_value=1.0, spread_points=0.25)

    _attempt_entry(env)

    assert len(provider_calls) == 1
    assert env.rejects == []
    assert env.position is not None
    # Exact admitted fill stop risk: 1 contract * (402 - 399) ticks * $12.50/tick = $37.50.
    assert env.position.planned_risk_usd == pytest.approx(37.5)


def test_futures_admission_rejects_bar_scaled_to_cost_model_instead_of_profile_tick_size() -> None:
    provider_calls: list[FuturesPendingOrderContext] = []

    def provider(context: FuturesPendingOrderContext) -> FuturesVerifiedOrderInput:
        provider_calls.append(context)
        return _intent()

    env = _harness(provider)
    env.cost_model = CostModel(point_size=0.01, point_value=1.0, spread_points=0.25)
    # Ticks match cost_model.point_size=0.01 (10000 * 0.01 == 100.0), NOT profile tick_size=0.25.
    mismatched_bar = BarView(
        100.0,
        101.0,
        99.5,
        100.5,
        open_ticks=10000,
        high_ticks=10100,
        low_ticks=9950,
        close_ticks=10050,
    )
    env._source_bars = {3: mismatched_bar}

    env._try_enter_position(
        1,
        0.01,
        2.0,
        mismatched_bar,
        pd.Series(dtype=float),
        pd.Timestamp("2025-01-01T00:00:00Z"),
        1,
        100.0,
        100.25,
        pd.Timestamp("2025-01-01T00:01:00Z"),
        order_id="synthetic-order-1",
        fill_bar_idx=7,
        decision_bar_idx=3,
    )

    assert provider_calls == []
    assert env.position is None
    assert env.rejects == ["futures_exact_tick_geometry_missing_or_mismatched"]


def test_constructed_trading_env_binds_exact_futures_planned_risk_with_legacy_cfd_defaults() -> (
    None
):
    index = pd.date_range("2025-01-06T14:30:00Z", periods=8, freq="min")
    count = len(index)
    bars = pd.DataFrame(
        {
            "open": np.full(count, 100.0),
            "high": np.full(count, 101.0),
            "low": np.full(count, 99.5),
            "close": np.full(count, 100.5),
            "spread": np.full(count, 0.25),
            "session_id": np.ones(count, dtype=np.int64),
            "open_ticks": np.full(count, 400, dtype=np.int64),
            "high_ticks": np.full(count, 404, dtype=np.int64),
            "low_ticks": np.full(count, 398, dtype=np.int64),
            "close_ticks": np.full(count, 402, dtype=np.int64),
        },
        index=index,
    )
    features = pd.DataFrame(
        {
            "last_swing_low": np.full(count, 99.75),
            "last_swing_high": np.full(count, 101.0),
        },
        index=index,
    )
    profile = _intent().execution_profile

    def provider(context: FuturesPendingOrderContext) -> FuturesVerifiedOrderInput:
        intent = _intent(
            client_order_id=context.client_order_id,
            decision_time_ns=context.decision_time_ns,
            account=context.account or _account_view(context.decision_time_ns),
            decision_bar_index=context.decision_bar_index,
            decision_bar_ohlc_ticks=context.bar_ohlc_ticks,
            lots=context.lots,
            entry_ticks=context.entry_ticks,
            stop_ticks=context.stop_ticks,
        )
        return replace(
            intent,
            execution=replace(
                intent.execution,
                arrival_time_ns=context.decision_time_ns + 20,
                fill_time_ns=context.decision_time_ns + 50,
                acknowledgement_time_ns=context.decision_time_ns + 10,
                fill_report_time_ns=context.decision_time_ns + 60,
            ),
        )

    env = TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        episodic=False,
        block_overnight=False,
        asset_class="futures",
        futures_execution_profile=profile,
        futures_admission_provider=provider,
        instrument_symbol="MES",
        # Broker enforces per-lot multiplier parity (200.0); point_size stays at legacy CFD 0.01.
        contract_size=200.0,
        cost_model=CostModel(point_size=0.01, point_value=1.0, spread_points=0.25),
    )
    setattr(  # noqa: B010 - bind deterministic entry levels for this environment instance.
        env,
        "_build_entry_levels",
        MethodType(lambda self, *_args, **_kwargs: (100.25, 99.75, 101.0, 0.25, True, None), env),
    )

    env.reset()
    env.step_idx = 3
    env._try_enter_position(
        1,
        0.01,
        2.0,
        env._bar_at(3),
        features.iloc[3],
        index[3],
        1,
        100.0,
        100.25,
        index[4],
        order_id="synthetic-order-exact-risk",
        fill_bar_idx=4,
        decision_bar_idx=3,
    )

    assert env.position is not None
    # Exact admitted fill stop risk is $37.50 (402 -> 399 ticks), NOT naive requested $25.00 (401 -> 399).
    assert env.position.planned_risk_usd == pytest.approx(37.5)
    assert env.trade_log[-1]["type"] == "open"
    assert env.trade_log[-1]["modeled_stop_risk_usd"] == pytest.approx(37.5)


def test_futures_price_increment_helper_uses_profile_tick_size_over_cfd_cost_model() -> None:
    from simulation.environment.mixin_base import _price_increment_for
    from simulation.environment.positions.lifecycle import PositionRuntimeMixin

    profile = _intent().execution_profile

    class _LifecycleHarness(PositionRuntimeMixin):
        asset_class: str
        futures_execution_profile: FuturesExecutionProfile
        cost_model: CostModel
        allow_agent_tp_mode: bool

        @staticmethod
        def _finite(row: pd.Series, key: str) -> float | None:
            value = row.get(key)
            return float(value) if value is not None and np.isfinite(float(value)) else None

    harness = _LifecycleHarness()
    harness.asset_class = "futures"
    harness.futures_execution_profile = profile
    harness.cost_model = CostModel(point_size=0.01, point_value=1.0, spread_points=0.25)
    harness.allow_agent_tp_mode = True

    assert _price_increment_for(harness) == pytest.approx(0.25)
    # Non-futures preserves cost_model.point_size.
    cfd_env = SimpleNamespace(
        asset_class="non_futures",
        futures_execution_profile=profile,
        cost_model=CostModel(point_size=0.01, point_value=1.0),
    )
    assert _price_increment_for(cfd_env) == pytest.approx(0.01)

    # Trailing TP for futures snaps to 0.25 tick grid, not legacy 0.01.
    pos = Position(direction=1, size=0.25, entry_price=100.0, margin_used=10.0, tp1_price=101.0)
    pos.tp_mode = "trailing"
    pos.tp_hit_mask = 0
    feat_row = pd.Series({"last_swing_high": 101.10, "close": 100.5})
    harness._apply_tp_trailing(
        pos, feat_row, event_time=pd.Timestamp("2025-01-06T14:31:00Z"), bar_idx=4
    )
    assert pos.tp1_price == pytest.approx(101.25)
