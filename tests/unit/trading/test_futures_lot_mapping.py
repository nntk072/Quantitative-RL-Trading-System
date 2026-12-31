from __future__ import annotations

from dataclasses import replace
from typing import TypedDict, cast

import pytest

from market_data.futures.specs import InstrumentSpec
from trading.account.limits import FuturesAccountPolicy
from trading.risk import (
    FuturesLotMapping,
    futures_order_reservation_cents,
    map_futures_lot_order_risk,
)


@pytest.fixture
def mapping_inputs() -> tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy]:
    instrument = InstrumentSpec(
        instrument_id="SYN",
        venue="TEST",
        root="SYN",
        contract_code="SYNZ26",
        currency="USD",
        tick_size_num=1,
        tick_size_den=4,
        multiplier_num=5,
        multiplier_den=2,
        expiry_ns=None,
        first_notice_ns=None,
        last_trade_ns=None,
        session_calendar_id="test",
        effective_from_ns=0,
        effective_to_ns=1_000,
        source_ref="synthetic",
    )
    policy = FuturesAccountPolicy(
        policy_id="policy-1",
        provider="synthetic",
        account_id="account-1",
        stage="evaluation",
        jurisdiction="synthetic",
        symbol="SYN",
        provenance="synthetic",
        source_reference="fixture",
        source_sha256="a" * 64,
        retrieved_at_ns=0,
        effective_from_ns=100,
        effective_until_ns=900,
        review_due_ns=800,
        approved=False,
        automated_use_permitted=False,
        max_account_state_age_ns=10,
        daily_loss_limit_cents=10_000,
        max_loss_limit_cents=20_000,
        max_trade_risk_cents=2_000,
        max_total_risk_cents=5_000,
        max_contracts=10,
        drawdown_mode="static",
        round_trip_fee_per_contract_cents=25,
        margin_per_contract_cents=100,
    )
    mapping = FuturesLotMapping(
        mapping_id="map-1",
        revision="1",
        source_reference="fixture",
        source_sha256="b" * 64,
        instrument_master_sha256="c" * 64,
        instrument_id="SYN",
        effective_from_ns=100,
        effective_until_ns=900,
        policy_id="policy-1",
        contracts_per_lot_num=3,
        contracts_per_lot_den=2,
        adverse_execution_ticks=2,
    )
    return mapping, instrument, policy


class _MappingRiskKwargs(TypedDict):
    mapping: FuturesLotMapping
    instrument: InstrumentSpec
    instrument_master_sha256: str
    policy: FuturesAccountPolicy
    client_order_id: str
    lots: str
    entry_price: str
    stop_price: str
    decision_time_ns: int


def _mapping_risk_kwargs(
    mapping: FuturesLotMapping,
    instrument: InstrumentSpec,
    policy: FuturesAccountPolicy,
) -> _MappingRiskKwargs:
    return {
        "mapping": mapping,
        "instrument": instrument,
        "instrument_master_sha256": "c" * 64,
        "policy": policy,
        "client_order_id": "order-1",
        "lots": "2",
        "entry_price": "100",
        "stop_price": "99",
        "decision_time_ns": 150,
    }


def test_exact_lot_mapping_includes_adverse_ticks_without_fee_in_stop_risk(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy],
) -> None:
    mapping, instrument, policy = mapping_inputs
    order = map_futures_lot_order_risk(
        mapping=mapping,
        instrument=instrument,
        instrument_master_sha256="c" * 64,
        policy=policy,
        client_order_id="order-1",
        lots="2",
        entry_price="100",
        stop_price="99",
        decision_time_ns=150,
    )
    assert (order.contracts, order.stop_risk_cents) == (3, 1_125)
    assert futures_order_reservation_cents(policy, order) == 1_200
    assert order.policy_identity_sha256 == policy.identity_sha256
    assert order.instrument_mapping_sha256 is not None
    assert len(order.instrument_mapping_sha256) == 64


def test_order_identity_changes_when_instrument_economics_or_lot_mapping_changes(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy],
) -> None:
    mapping, instrument, policy = mapping_inputs
    original = map_futures_lot_order_risk(
        mapping=mapping,
        instrument=instrument,
        instrument_master_sha256="c" * 64,
        policy=policy,
        client_order_id="order-1",
        lots="2",
        entry_price="100",
        stop_price="99",
        decision_time_ns=150,
    )
    changed_mapping = map_futures_lot_order_risk(
        mapping=replace(mapping, revision="2"),
        instrument=instrument,
        instrument_master_sha256="c" * 64,
        policy=policy,
        client_order_id="order-1",
        lots="2",
        entry_price="100",
        stop_price="99",
        decision_time_ns=150,
    )
    changed_instrument = map_futures_lot_order_risk(
        mapping=mapping,
        instrument=replace(instrument, multiplier_num=instrument.multiplier_num * 2),
        instrument_master_sha256="c" * 64,
        policy=policy,
        client_order_id="order-1",
        lots="2",
        entry_price="100",
        stop_price="99",
        decision_time_ns=150,
    )

    assert original.instrument_mapping_sha256 != changed_mapping.instrument_mapping_sha256
    assert original.instrument_mapping_sha256 != changed_instrument.instrument_mapping_sha256


@pytest.mark.parametrize("lots", ["0.5", "1", "1.1"])
def test_mapping_rejects_non_integral_contract_counts(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy], lots: str
) -> None:
    mapping, instrument, policy = mapping_inputs
    with pytest.raises(ValueError, match="fractional contracts"):
        map_futures_lot_order_risk(
            mapping=mapping,
            instrument=instrument,
            instrument_master_sha256="c" * 64,
            policy=policy,
            client_order_id="order-1",
            lots=lots,
            entry_price="100",
            stop_price="99",
            decision_time_ns=150,
        )


def test_mapping_refuses_off_tick_prices_and_non_integral_cents(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy],
) -> None:
    mapping, instrument, policy = mapping_inputs
    common = _mapping_risk_kwargs(mapping, instrument, policy)
    off_tick: _MappingRiskKwargs = {**common, "stop_price": "99.1"}
    with pytest.raises(ValueError, match="whole number of ticks"):
        map_futures_lot_order_risk(**off_tick)
    cent_instrument = replace(instrument, multiplier_num=1, multiplier_den=7)
    non_integral_cents: _MappingRiskKwargs = {**common, "instrument": cent_instrument}
    with pytest.raises(ValueError, match="integral number of cents"):
        map_futures_lot_order_risk(**non_integral_cents)


def test_mapping_refuses_invalid_lot_text(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy],
) -> None:
    mapping, instrument, policy = mapping_inputs
    common = _mapping_risk_kwargs(mapping, instrument, policy)
    invalid_lots: _MappingRiskKwargs = {**common, "lots": "not-a-number"}
    with pytest.raises(ValueError, match="finite decimal value"):
        map_futures_lot_order_risk(**invalid_lots)


def test_mapping_refuses_float_lot_and_price_inputs(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy],
) -> None:
    mapping, instrument, policy = mapping_inputs
    common = _mapping_risk_kwargs(mapping, instrument, policy)
    invalid_lots: _MappingRiskKwargs = {**common, "lots": cast(str, 2.0)}
    invalid_entry_price: _MappingRiskKwargs = {**common, "entry_price": cast(str, 100.0)}
    with pytest.raises(TypeError, match="lots must be a decimal string"):
        map_futures_lot_order_risk(**invalid_lots)
    with pytest.raises(TypeError, match="price must be a decimal string"):
        map_futures_lot_order_risk(**invalid_entry_price)


def test_mapping_refuses_non_usd_instrument_currency(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy],
) -> None:
    mapping, instrument, policy = mapping_inputs
    common = _mapping_risk_kwargs(mapping, instrument, policy)
    non_usd: _MappingRiskKwargs = {
        **common,
        "instrument": replace(instrument, currency="EUR"),
    }
    with pytest.raises(ValueError, match="USD instrument currency"):
        map_futures_lot_order_risk(**non_usd)


@pytest.mark.parametrize("mismatch", ["master", "policy", "time"])
def test_mapping_refuses_identity_and_time_mismatch(
    mapping_inputs: tuple[FuturesLotMapping, InstrumentSpec, FuturesAccountPolicy],
    mismatch: str,
) -> None:
    mapping, instrument, policy = mapping_inputs
    if mismatch == "master":
        master_hash, active_policy, now = "d" * 64, policy, 150
    elif mismatch == "policy":
        master_hash, active_policy, now = "c" * 64, replace(policy, policy_id="other"), 150
    else:
        master_hash, active_policy, now = "c" * 64, policy, 900
    with pytest.raises(ValueError):
        map_futures_lot_order_risk(
            mapping=mapping,
            instrument=instrument,
            instrument_master_sha256=master_hash,
            policy=active_policy,
            client_order_id="order-1",
            lots="2",
            entry_price="100",
            stop_price="99",
            decision_time_ns=now,
        )
