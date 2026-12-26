"""Backend-neutral account state and risk-policy decision contract."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Final, Literal, Protocol

from market_data.futures.specs import InstrumentSpec
from trading.account.limits import FuturesAccountPolicy, FuturesAccountView, futures_loss_floors

RiskDailyPnlBasis = Literal[
    "session_net_equity", "legacy_gross_closed_losses", "ftmo_midnight_balance"
]
RISK_STATE_SCHEMA_V1 = "risk-state-v1"
RISK_DECISION_SCHEMA_V1 = "risk-decision-v1"
RISK_BREACH_EVENT_SCHEMA_V1 = "risk-breach-event-v1"
# A breach event of this schema carries the post-close decision time, daily-loss value and basis.
RISK_BREACH_EVENT_SCHEMA_V2 = "risk-breach-event-v2"
RISK_DAILY_PNL_BASIS_SESSION_EQUITY: Final[RiskDailyPnlBasis] = "session_net_equity"
RISK_DAILY_PNL_BASIS_LEGACY_GROSS_LOSSES: Final[RiskDailyPnlBasis] = "legacy_gross_closed_losses"
RISK_DAILY_PNL_BASIS_FTMO_MIDNIGHT: Final[RiskDailyPnlBasis] = "ftmo_midnight_balance"


@dataclass(frozen=True, slots=True)
class RiskState:
    """Account risk state provided to a risk policy.

    Attributes:
        equity: Current account equity.
        daily_pnl: Signed profit (positive) or loss (negative) for the current
            session under ``daily_pnl_basis``.
        open_risk: Risk already committed to open positions; non-negative.
        daily_loss_limit: Daily-loss threshold the caller is testing against;
            non-negative.
        daily_pnl_basis: How ``daily_pnl`` was measured.
        schema_version: Must equal ``RISK_STATE_SCHEMA_V1``.
    """

    equity: float
    daily_pnl: float
    open_risk: float
    daily_loss_limit: float
    daily_pnl_basis: RiskDailyPnlBasis
    schema_version: str = RISK_STATE_SCHEMA_V1

    def __post_init__(self) -> None:
        """Validate the versioned monetary state passed to a risk policy.

        Raises:
            ValueError: If the schema or daily-PnL basis is unsupported, any
                monetary value is non-finite, or ``open_risk`` or
                ``daily_loss_limit`` is negative.
        """
        if self.schema_version != RISK_STATE_SCHEMA_V1:
            raise ValueError(f"unsupported risk state schema: {self.schema_version!r}")
        if self.daily_pnl_basis not in {
            RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
            RISK_DAILY_PNL_BASIS_LEGACY_GROSS_LOSSES,
            RISK_DAILY_PNL_BASIS_FTMO_MIDNIGHT,
        }:
            raise ValueError(f"unsupported daily PnL basis: {self.daily_pnl_basis!r}")
        values = (self.equity, self.daily_pnl, self.open_risk, self.daily_loss_limit)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("risk state values must be finite")
        if self.open_risk < 0.0:
            raise ValueError("open_risk must be non-negative")
        if self.daily_loss_limit < 0.0:
            raise ValueError("daily_loss_limit must be non-negative")


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Risk-policy result for one requested trade.

    Attributes:
        allowed: Whether any risk is approved.
        risk_amount: Approved risk amount; zero when ``allowed`` is false.
        reason: Optional explanation when risk is reduced or denied.
        schema_version: Must equal ``RISK_DECISION_SCHEMA_V1``.
    """

    allowed: bool
    risk_amount: float
    reason: str | None = None
    schema_version: str = RISK_DECISION_SCHEMA_V1

    def __post_init__(self) -> None:
        """Validate the versioned approval returned by a risk policy.

        Raises:
            ValueError: If the schema is unsupported, ``risk_amount`` is
                non-finite or negative, or a denied decision approves non-zero risk.
        """
        if self.schema_version != RISK_DECISION_SCHEMA_V1:
            raise ValueError(f"unsupported risk decision schema: {self.schema_version!r}")
        if not math.isfinite(float(self.risk_amount)) or self.risk_amount < 0.0:
            raise ValueError("risk_amount must be finite and non-negative")
        if not self.allowed and self.risk_amount != 0.0:
            raise ValueError("a denied risk decision must approve zero risk")


class RiskPolicy(Protocol):
    """Evaluate requested risk without depending on a broker or policy model."""

    def decide(self, state: RiskState, requested_risk: float) -> RiskDecision:
        """Evaluate requested risk against the current account state.

        Args:
            state: Current account and open-risk state.
            requested_risk: Agent-requested risk amount.

        Returns:
            Approved risk decision and any policy reason.
        """
        ...


@dataclass(frozen=True, slots=True)
class FuturesOrderRisk:
    """Exact-cent risk estimate for one futures entry intent.

    Attributes:
        client_order_id: Identity of the intent to which the estimate applies.
        symbol: Instrument covered by the estimate.
        contracts: Number of contracts requested.
        stop_risk_cents: Worst-case stop loss across those contracts, including
            modeled adverse execution and excluding the configured fee reserve.
        policy_identity_sha256: Digest of the effective account-policy revision.
        instrument_mapping_sha256: Digest of instrument economics and the effective
            lot-to-contract mapping used to calculate stop risk.
    """

    client_order_id: str
    symbol: str
    contracts: int
    stop_risk_cents: int
    side: str | None = None
    kind: str | None = None
    limit_ticks: int | None = None
    protective: bool | None = None
    quote_source_ns: int | None = None
    quote_receive_ns: int | None = None
    quote_sequence: int | None = None
    quote_bid_ticks: int | None = None
    quote_ask_ticks: int | None = None
    policy_identity_sha256: str | None = None
    instrument_mapping_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate the positive risk amount and optional exact order snapshot."""
        for field in ("client_order_id", "symbol"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        if type(self.contracts) is not int or self.contracts <= 0:
            raise ValueError("contracts must be a positive integer")
        if type(self.stop_risk_cents) is not int or self.stop_risk_cents <= 0:
            raise ValueError("stop_risk_cents must be a positive integer")
        for field in ("side", "kind"):
            value = getattr(self, field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field} must be a non-empty string when supplied")
        for field in ("limit_ticks", "quote_bid_ticks", "quote_ask_ticks"):
            value = getattr(self, field)
            if value is not None and type(value) is not int:
                raise ValueError(f"{field} must be an integer when supplied")
        for field in ("quote_source_ns", "quote_receive_ns", "quote_sequence"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{field} must be a nonnegative integer when supplied")
        if self.protective is not None and type(self.protective) is not bool:
            raise ValueError("protective must be boolean when supplied")
        identity = (self.policy_identity_sha256, self.instrument_mapping_sha256)
        if any(value is not None for value in identity) and any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in identity
        ):
            raise ValueError(
                "policy and instrument mapping identities must be lowercase SHA-256 digests"
            )


@dataclass(frozen=True, slots=True)
class FuturesLotMapping:
    """Versioned evidence that maps simulator lots to exact futures contracts.

    Attributes:
        mapping_id: Stable identity of the lot-to-contract rule.
        revision: Rule revision bound to source and instrument evidence.
        source_reference: Source location or record identifying the mapping evidence.
        source_sha256: Lowercase SHA-256 digest of the mapping evidence.
        instrument_master_sha256: Digest of the instrument master used for conversion.
        instrument_id: Futures contract identity covered by the rule.
        effective_from_ns: Inclusive UTC nanosecond start of the rule's validity.
        effective_until_ns: Exclusive UTC nanosecond end of the rule's validity.
        policy_id: Account policy identity required for this mapping.
        contracts_per_lot_num: Positive numerator in the exact contracts-per-lot ratio.
        contracts_per_lot_den: Positive denominator in the exact contracts-per-lot ratio.
        adverse_execution_ticks: Nonnegative adverse tick reserve added to stop distance.
    """

    mapping_id: str
    revision: str
    source_reference: str
    source_sha256: str
    instrument_master_sha256: str
    instrument_id: str
    effective_from_ns: int
    effective_until_ns: int
    policy_id: str
    contracts_per_lot_num: int
    contracts_per_lot_den: int
    adverse_execution_ticks: int

    def __post_init__(self) -> None:
        """Require complete identity, digest, exact positive ratio, and range."""
        for field in (
            "mapping_id",
            "revision",
            "source_reference",
            "instrument_id",
            "policy_id",
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        for field in ("source_sha256", "instrument_master_sha256"):
            value = getattr(self, field)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        for field in ("effective_from_ns", "effective_until_ns"):
            if type(getattr(self, field)) is not int or getattr(self, field) < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if self.effective_until_ns <= self.effective_from_ns:
            raise ValueError("effective_until_ns must be after effective_from_ns")
        for field in ("contracts_per_lot_num", "contracts_per_lot_den"):
            if type(getattr(self, field)) is not int or getattr(self, field) <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if type(self.adverse_execution_ticks) is not int or self.adverse_execution_ticks < 0:
            raise ValueError("adverse_execution_ticks must be a nonnegative integer")


def map_futures_lot_order_risk(
    *,
    mapping: FuturesLotMapping,
    instrument: InstrumentSpec,
    instrument_master_sha256: str,
    policy: FuturesAccountPolicy,
    client_order_id: str,
    lots: str | Decimal | int,
    entry_price: str | Decimal | int,
    stop_price: str | Decimal | int,
    decision_time_ns: int,
) -> FuturesOrderRisk:
    """Convert synthetic lot and price inputs into exact contract and cent risk.

    The returned stop risk excludes fees; account admission adds the policy's
    shared fee reserve through ``futures_order_reservation_cents``.

    Args:
        mapping: Effective-dated lot conversion rule and provenance identity.
        instrument: Exact instrument tick, multiplier, and effective-date contract.
        instrument_master_sha256: Digest identifying the master that supplied ``instrument``.
        policy: Effective account risk policy bound by ``mapping.policy_id``.
        client_order_id: Stable identity for the proposed order.
        lots: Positive decimal lot quantity represented without binary float rounding.
        entry_price: Exact decimal entry price on the instrument's tick grid.
        stop_price: Exact decimal stop price on the instrument's tick grid.
        decision_time_ns: UTC nanosecond timestamp used to check every effective interval.

    Returns:
        Futures order risk with integer contracts and fee-exclusive integer-cent stop risk.

    Raises:
        ValueError: If identities/timing differ or any conversion is fractional.
        TypeError: If float inputs are supplied for exact-valued quantities.
    """
    if (
        type(decision_time_ns) is not int
        or not mapping.effective_from_ns <= decision_time_ns < mapping.effective_until_ns
    ):
        raise ValueError("decision time is outside the mapping effective interval")
    if instrument.instrument_id != mapping.instrument_id:
        raise ValueError("mapping instrument identity mismatch")
    if instrument.currency != "USD":
        raise ValueError("futures stop risk requires USD instrument currency")
    if instrument_master_sha256 != mapping.instrument_master_sha256:
        raise ValueError("instrument master identity mismatch")
    if policy.policy_id != mapping.policy_id or policy.symbol != instrument.instrument_id:
        raise ValueError("mapping policy or instrument identity mismatch")
    if not policy.is_effective_at(decision_time_ns):
        raise ValueError("decision time is outside the policy effective interval")
    if decision_time_ns < instrument.effective_from_ns or (
        instrument.effective_to_ns is not None and decision_time_ns >= instrument.effective_to_ns
    ):
        raise ValueError("decision time is outside the instrument effective interval")
    if isinstance(lots, str):
        try:
            lot_value = Decimal(lots)
        except InvalidOperation as exc:
            raise ValueError("lots must be a finite decimal value") from exc
    elif isinstance(lots, Decimal):
        lot_value = lots
    elif type(lots) is int:
        lot_value = Decimal(lots)
    else:
        raise TypeError("lots must be a decimal string, Decimal, or integer")
    if not lot_value.is_finite() or lot_value <= 0:
        raise ValueError("lots must be finite and positive")
    contracts = Fraction(lot_value) * Fraction(
        mapping.contracts_per_lot_num, mapping.contracts_per_lot_den
    )
    if contracts.denominator != 1:
        raise ValueError("lot quantity maps to fractional contracts")
    entry_ticks = instrument.price_to_ticks(entry_price)
    stop_ticks = instrument.price_to_ticks(stop_price)
    distance_ticks = abs(stop_ticks - entry_ticks) + mapping.adverse_execution_ticks
    if distance_ticks <= 0:
        raise ValueError("stop distance must be positive")
    risk_cents = (
        Fraction(distance_ticks) * instrument.tick_size * instrument.multiplier * contracts * 100
    )
    if risk_cents.denominator != 1:
        raise ValueError("stop risk is not an integral number of cents")
    return FuturesOrderRisk(
        client_order_id,
        instrument.instrument_id,
        contracts.numerator,
        risk_cents.numerator,
        policy_identity_sha256=policy.identity_sha256,
        instrument_mapping_sha256=_instrument_mapping_identity_sha256(
            mapping, instrument, instrument_master_sha256
        ),
    )


def map_futures_tick_order_risk(
    *,
    mapping: FuturesLotMapping,
    instrument: InstrumentSpec,
    instrument_master_sha256: str,
    policy: FuturesAccountPolicy,
    client_order_id: str,
    lots: str | Decimal | int,
    entry_ticks: int,
    stop_ticks: int,
    side: str,
    decision_time_ns: int,
) -> FuturesOrderRisk:
    """Convert exact lots and source ticks into fee-exclusive integer-cent stop risk.

    This tick-native form is for verified quote adapters that already retain
    integer prices. It never reconstructs decimal prices from binary floats.

    Args:
        mapping: Effective-dated exact lot-to-contract mapping.
        instrument: Effective-dated instrument tick and multiplier specification.
        instrument_master_sha256: Digest binding the mapping to its source master.
        policy: Effective-dated account risk and margin policy.
        client_order_id: Stable caller-assigned ID for idempotent order handling.
        lots: Exact decimal lot quantity.
        entry_ticks: Integer entry price in instrument ticks.
        stop_ticks: Integer protective stop price in instrument ticks.
        side: Order side, ``"buy"`` or ``"sell"``.
        decision_time_ns: UTC nanoseconds used to validate effective intervals.

    Returns:
        Exact contract count and stop risk in integer cents.
    """
    if (
        type(decision_time_ns) is not int
        or not mapping.effective_from_ns <= decision_time_ns < mapping.effective_until_ns
    ):
        raise ValueError("decision time is outside the mapping effective interval")
    if type(entry_ticks) is not int or type(stop_ticks) is not int:
        raise TypeError("entry_ticks and stop_ticks must be exact integers")
    if side not in {"buy", "sell"}:
        raise ValueError("side must be 'buy' or 'sell'")
    if (side == "buy" and stop_ticks >= entry_ticks) or (
        side == "sell" and stop_ticks <= entry_ticks
    ):
        raise ValueError("protective stop ticks must be beyond entry in the loss direction")
    if instrument.instrument_id != mapping.instrument_id:
        raise ValueError("mapping instrument identity mismatch")
    if instrument.currency != "USD":
        raise ValueError("futures stop risk requires USD instrument currency")
    if instrument_master_sha256 != mapping.instrument_master_sha256:
        raise ValueError("instrument master identity mismatch")
    if policy.policy_id != mapping.policy_id or policy.symbol != instrument.instrument_id:
        raise ValueError("mapping policy or instrument identity mismatch")
    if not policy.is_effective_at(decision_time_ns):
        raise ValueError("decision time is outside the policy effective interval")
    if decision_time_ns < instrument.effective_from_ns or (
        instrument.effective_to_ns is not None and decision_time_ns >= instrument.effective_to_ns
    ):
        raise ValueError("decision time is outside the instrument effective interval")
    if isinstance(lots, str):
        try:
            lot_value = Decimal(lots)
        except InvalidOperation as exc:
            raise ValueError("lots must be a finite decimal value") from exc
    elif isinstance(lots, Decimal):
        lot_value = lots
    elif type(lots) is int:
        lot_value = Decimal(lots)
    else:
        raise TypeError("lots must be a decimal string, Decimal, or integer")
    if not lot_value.is_finite() or lot_value <= 0:
        raise ValueError("lots must be finite and positive")
    contracts = Fraction(lot_value) * Fraction(
        mapping.contracts_per_lot_num, mapping.contracts_per_lot_den
    )
    if contracts.denominator != 1:
        raise ValueError("lot quantity maps to fractional contracts")
    distance_ticks = abs(stop_ticks - entry_ticks) + mapping.adverse_execution_ticks
    risk_cents = (
        Fraction(distance_ticks) * instrument.tick_size * instrument.multiplier * contracts * 100
    )
    if risk_cents.denominator != 1:
        raise ValueError("stop risk is not an integral number of cents")
    return FuturesOrderRisk(
        client_order_id,
        instrument.instrument_id,
        contracts.numerator,
        risk_cents.numerator,
        side=side,
        policy_identity_sha256=policy.identity_sha256,
        instrument_mapping_sha256=_instrument_mapping_identity_sha256(
            mapping, instrument, instrument_master_sha256
        ),
    )


def _instrument_mapping_identity_sha256(
    mapping: FuturesLotMapping, instrument: InstrumentSpec, instrument_master_sha256: str
) -> str:
    """Hash validated instrument economics and the effective lot mapping.

    Args:
        mapping: Effective contract-to-lot mapping used for the order.
        instrument: Exact instrument economics and tick specification.
        instrument_master_sha256: Digest of the source instrument master.

    Returns:
        SHA-256 digest binding the mapping, instrument and master identity.
    """
    payload = {
        "instrument": asdict(instrument),
        "instrument_master_sha256": instrument_master_sha256,
        "mapping": asdict(mapping),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class FuturesRiskDecision:
    """Full-size entry outcome and latches to retain in account state.

    Attributes:
        allowed: Whether the full entry may be reserved and dispatched.
        reason: Stable admission or refusal reason.
        daily_breached: Session daily-loss breach to retain.
        account_breached: Account maximum-loss breach to retain.
        daily_profit_locked: Active risk session's profit lock to retain.
        account_floor_cents: Known account floor to retain or None without a valid account observation.
    """

    allowed: bool
    reason: str
    daily_breached: bool = False
    account_breached: bool = False
    daily_profit_locked: bool = False
    account_floor_cents: int | None = None


def decide_futures_entry(
    policy: FuturesAccountPolicy | None,
    state: FuturesAccountView | None,
    order: FuturesOrderRisk | None,
    now_ns: int,
    *,
    require_live_approval: bool = False,
) -> FuturesRiskDecision:
    """Evaluate the same configured dollar limits in research and live admission.

    The caller must supply complete, causally available account and order risk
    inputs. An entry uses room above both hard floors after reserving pending
    and open risk, incremental stop risk and fees.

    Args:
        policy: Resolved dated account and instrument policy.
        state: Current reconciled account state, including durable latches.
        order: Risk estimate for the proposed entry.
        now_ns: Decision time in UTC nanoseconds.
        require_live_approval: Require official, approved automation evidence.

    Returns:
        Full-size entry decision and any latches the caller must preserve.
    """
    if policy is None:
        return FuturesRiskDecision(False, "futures_policy_missing")
    if not policy.is_effective_at(now_ns):
        return FuturesRiskDecision(False, "futures_policy_not_effective")
    if require_live_approval and (
        policy.provenance != "provider_official"
        or not policy.approved
        or not policy.automated_use_permitted
    ):
        return FuturesRiskDecision(False, "futures_policy_not_approved")
    if require_live_approval and not (
        policy.market_data_entitlement_verified
        and policy.order_api_entitlement_verified
        and policy.deployment_approved
    ):
        return FuturesRiskDecision(False, "futures_live_evidence_incomplete")
    if state is None:
        return FuturesRiskDecision(False, "futures_risk_inputs_missing")
    if state.account_id != policy.account_id:
        return FuturesRiskDecision(False, "futures_account_scope_mismatch")
    if not 0 <= now_ns - state.observed_at_ns <= policy.max_account_state_age_ns:
        return FuturesRiskDecision(False, "futures_account_state_stale")
    if require_live_approval and (
        state.risk_state_id is None
        or state.risk_state_version is None
        or state.retained_account_floor_cents is None
    ):
        return FuturesRiskDecision(False, "futures_durable_risk_state_missing")
    return _decide_futures_account(policy, state, order)


def _decide_futures_account(
    policy: FuturesAccountPolicy, state: FuturesAccountView, order: FuturesOrderRisk | None
) -> FuturesRiskDecision:
    """Apply account floors, locks, and entry capacity to a validated snapshot.

    Args:
        policy: Effective account limits and cost schedule.
        state: Current account balances, reservations, anchors, and latches.
        order: Exact entry risk estimate, or ``None`` when it is unavailable.

    Returns:
        Admission outcome with all known breach latches and the account floor.
    """
    daily_floor_cents, account_floor_cents, complete = futures_loss_floors(policy, state)
    daily_breached = state.daily_breached or state.equity_cents < daily_floor_cents
    account_breached = state.account_breached or state.equity_cents < account_floor_cents
    profit_limit = policy.daily_profit_lock_cents
    realized_pnl = state.daily_realized_pnl_cents
    profit_locked = state.daily_profit_locked or (
        profit_limit is not None and realized_pnl is not None and realized_pnl >= profit_limit
    )
    if account_breached:
        reason = "max_loss_breach"
    elif daily_breached:
        reason = "daily_loss_breach"
    elif profit_locked:
        reason = "daily_profit_lock"
    elif not complete:
        reason = "futures_drawdown_anchor_missing"
    elif profit_limit is not None and realized_pnl is None:
        reason = "futures_realized_pnl_missing"
    elif order is None:
        reason = "futures_risk_inputs_missing"
    else:
        decision = _check_futures_entry_amounts(
            policy, state, order, max(daily_floor_cents, account_floor_cents)
        )
        return replace(decision, account_floor_cents=account_floor_cents)
    return FuturesRiskDecision(
        False, reason, daily_breached, account_breached, profit_locked, account_floor_cents
    )


def _check_futures_entry_amounts(
    policy: FuturesAccountPolicy,
    state: FuturesAccountView,
    order: FuturesOrderRisk,
    floor_cents: int,
) -> FuturesRiskDecision:
    """Check instrument, contract, fee-inclusive risk, floor, and margin limits.

    Args:
        policy: Effective account limits and cost schedule.
        state: Current account balances and existing reservations.
        order: Proposed order's stop-loss estimate.
        floor_cents: Higher of the daily and account hard floors.

    Returns:
        Admission result for the full requested contract quantity.
    """
    if order.policy_identity_sha256 is None or order.instrument_mapping_sha256 is None:
        return FuturesRiskDecision(False, "futures_order_identity_missing")
    if order.policy_identity_sha256 != policy.identity_sha256:
        return FuturesRiskDecision(False, "futures_policy_identity_mismatch")
    if order.symbol != policy.symbol:
        return FuturesRiskDecision(False, "futures_instrument_scope_mismatch")
    if not state.entry_window_open:
        return FuturesRiskDecision(False, "futures_entry_window_closed")
    if state.open_contracts + state.pending_contracts + order.contracts > policy.max_contracts:
        return FuturesRiskDecision(False, "contract_limit")
    trade_risk = futures_order_reservation_cents(policy, order)
    if trade_risk > policy.max_trade_risk_cents:
        return FuturesRiskDecision(False, "trade_risk_limit")
    total_risk = state.open_risk_cents + state.pending_risk_cents + trade_risk
    if total_risk > policy.max_total_risk_cents:
        return FuturesRiskDecision(False, "total_risk_limit")
    if total_risk > state.equity_cents - floor_cents:
        return FuturesRiskDecision(False, "loss_floor_capacity")
    if order.contracts * policy.margin_per_contract_cents > state.available_margin_cents:
        return FuturesRiskDecision(False, "insufficient_margin")
    return FuturesRiskDecision(True, "admitted")


def futures_order_reservation_cents(policy: FuturesAccountPolicy, order: FuturesOrderRisk) -> int:
    """Return stop risk plus round-trip fees for every requested contract.

    Args:
        policy: Effective fees for the account and instrument.
        order: Exact contract count and stop-risk estimate.

    Returns:
        Integer-cent reservation required before an order is recorded.
    """
    return order.stop_risk_cents + order.contracts * policy.round_trip_fee_per_contract_cents


__all__ = [
    "FuturesOrderRisk",
    "FuturesRiskDecision",
    "RISK_DECISION_SCHEMA_V1",
    "RISK_DAILY_PNL_BASIS_LEGACY_GROSS_LOSSES",
    "RISK_DAILY_PNL_BASIS_SESSION_EQUITY",
    "RISK_STATE_SCHEMA_V1",
    "RiskDecision",
    "RiskDailyPnlBasis",
    "RiskPolicy",
    "RiskState",
    "decide_futures_entry",
    "futures_order_reservation_cents",
]
