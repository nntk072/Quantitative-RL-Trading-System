"""Exact simulator futures admission and account transition contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from threading import RLock
from typing import Any, Literal, Protocol

from market_data.futures.rollover import FuturesFeatureIdentity
from market_data.futures.specs import InstrumentSpec
from trading.account import AccountState, FuturesAccountPolicy, FuturesAccountView
from trading.execution import FuturesExecutionProfile, Position
from trading.risk import (
    FuturesLotMapping,
    FuturesOrderRisk,
    decide_futures_entry,
    futures_order_reservation_cents,
    map_futures_tick_order_risk,
)


def _is_sha256(value: str) -> bool:
    """Return whether ``value`` is a lowercase SHA-256 digest.

    Args:
        value: Candidate hexadecimal digest.

    Returns:
        Whether it contains exactly 64 lowercase hexadecimal characters.
    """
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


@dataclass(frozen=True, slots=True)
class FuturesDepthLevel:
    """One visible price level in an exact futures book snapshot.

    Attributes:
        side: Book side represented by this level.
        price_ticks: Exact instrument price in integer ticks.
        contracts: Positive visible contract quantity at the price.
    """

    side: Literal["bid", "ask"]
    price_ticks: int
    contracts: int

    def __post_init__(self) -> None:
        """Require an exact side, integer tick price and positive quantity."""
        if self.side not in {"bid", "ask"}:
            raise ValueError("futures depth side must be bid or ask")
        if type(self.price_ticks) is not int:
            raise TypeError("futures depth price must be an exact tick integer")
        if type(self.contracts) is not int or self.contracts <= 0:
            raise ValueError("futures depth quantity must be a positive contract count")


@dataclass(frozen=True, slots=True)
class FuturesDepthFill:
    """Exact quantity consumed at one matching-book price level.

    Attributes:
        price_ticks: Instrument price in exact integer ticks.
        contracts: Positive contracts consumed at this level.
    """

    price_ticks: int
    contracts: int


@dataclass(frozen=True, slots=True)
class FuturesDepthSweep:
    """Finite-depth result for one market order against an as-of book.

    Attributes:
        requested_contracts: Full market-order quantity before depth matching.
        available_contracts: Total executable quantity on the order's opposing side.
        fills: Price-priority fills; IOC cancellation is the requested remainder.
    """

    requested_contracts: int
    available_contracts: int
    fills: tuple[FuturesDepthFill, ...]

    @property
    def filled_contracts(self) -> int:
        """Return the quantity consumed from the book.

        Returns:
            Exact integer quantity across the recorded fill levels.
        """
        return sum(fill.contracts for fill in self.fills)

    @property
    def cancelled_contracts(self) -> int:
        """Return the unfilled IOC remainder.

        Returns:
            Requested quantity not consumed from available depth.
        """
        return self.requested_contracts - self.filled_contracts


@dataclass(frozen=True, slots=True)
class FuturesDepthBook:
    """Validated as-of depth snapshot with feed identity and sequence continuity.

    Attributes:
        instrument_id: Exact futures instrument represented by the book.
        source_id: Feed identity that produced the book.
        channel_id: Feed channel within the source.
        reset_epoch: Source reset epoch required to interpret sequence continuity.
        snapshot_sequence: Sequence of the snapshot from which this book was built.
        source_sequence: Latest source event incorporated into the book.
        event_index: Stable index for the source event within its batch.
        source_time_ns: Source timestamp in UTC nanoseconds.
        received_at_ns: Local receive timestamp in UTC nanoseconds.
        available_at_ns: Earliest consumer-visible timestamp in UTC nanoseconds.
        sequence_contiguous: Must be true; gaps and reset uncertainty are refused.
        levels: Finite typed bid and ask levels in instrument ticks and contracts.
    """

    instrument_id: str
    source_id: str
    channel_id: str
    reset_epoch: str
    snapshot_sequence: int
    source_sequence: int
    event_index: int
    source_time_ns: int
    received_at_ns: int
    available_at_ns: int
    sequence_contiguous: bool
    levels: tuple[FuturesDepthLevel, ...]

    def __post_init__(self) -> None:
        """Reject incomplete, crossed, stale-state or identity-free book snapshots."""
        for field_name in ("instrument_id", "source_id", "channel_id", "reset_epoch"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        for field_name in ("snapshot_sequence", "source_sequence", "event_index"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a nonnegative integer")
        if self.snapshot_sequence > self.source_sequence:
            raise ValueError("depth snapshot sequence cannot be newer than its source event")
        if type(self.sequence_contiguous) is not bool or not self.sequence_contiguous:
            raise ValueError("depth book has a sequence gap or reset")
        for field_name in ("source_time_ns", "received_at_ns", "available_at_ns"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a nonnegative integer")
        if not self.source_time_ns <= self.received_at_ns <= self.available_at_ns:
            raise ValueError("depth book times must follow source, receive and availability order")
        if (
            not isinstance(self.levels, tuple)
            or not self.levels
            or any(not isinstance(level, FuturesDepthLevel) for level in self.levels)
        ):
            raise ValueError("depth book requires typed finite bid and ask levels")
        keys = [(level.side, level.price_ticks) for level in self.levels]
        if len(set(keys)) != len(keys):
            raise ValueError("depth book cannot repeat a side and price level")
        bids = [level.price_ticks for level in self.levels if level.side == "bid"]
        asks = [level.price_ticks for level in self.levels if level.side == "ask"]
        if not bids or not asks:
            raise ValueError("depth book requires bid and ask liquidity")
        if max(bids) > min(asks):
            raise ValueError("depth book is crossed")

    def sweep_market_order(
        self,
        side: Literal["buy", "sell"],
        requested_contracts: int,
        *,
        order_arrival_time_ns: int,
        max_book_age_ns: int,
    ) -> FuturesDepthSweep:
        """Sweep finite visible depth in price priority after an order arrives.

        A book must have become available strictly before order arrival. Equal
        timestamps are refused because this contract has no shared source sequence
        that can establish whether the book or order arrived first.

        Args:
            side: Market-order side.
            requested_contracts: Positive exact number of contracts requested.
            order_arrival_time_ns: UTC nanoseconds when the order reaches matching.
            max_book_age_ns: Maximum source-to-arrival age of the book.

        Returns:
            The available depth and exact price-priority fills. Any unfilled IOC
            remainder is derived by ``FuturesDepthSweep.cancelled_contracts``.

        Raises:
            ValueError: If the request is invalid, the book is unavailable, stale,
                or has ambiguous same-time source ordering.
        """
        if side not in {"buy", "sell"}:
            raise ValueError("market-order side must be buy or sell")
        if type(requested_contracts) is not int or requested_contracts <= 0:
            raise ValueError("requested contracts must be a positive integer")
        if type(order_arrival_time_ns) is not int or order_arrival_time_ns < 0:
            raise ValueError("order arrival time must be a nonnegative integer")
        if type(max_book_age_ns) is not int or max_book_age_ns < 0:
            raise ValueError("maximum book age must be a nonnegative integer")
        if self.available_at_ns == order_arrival_time_ns:
            raise ValueError("same-time source ordering is unknown at order arrival")
        if self.available_at_ns > order_arrival_time_ns:
            raise ValueError("depth book was not available at order arrival")
        if order_arrival_time_ns - self.source_time_ns > max_book_age_ns:
            raise ValueError("depth book is stale at order arrival")
        level_side: Literal["bid", "ask"] = "ask" if side == "buy" else "bid"
        eligible = [level for level in self.levels if level.side == level_side]
        eligible.sort(key=lambda level: level.price_ticks, reverse=side == "sell")
        available_contracts = sum(level.contracts for level in eligible)
        remaining = requested_contracts
        fills: list[FuturesDepthFill] = []
        for level in eligible:
            filled = min(remaining, level.contracts)
            if filled:
                fills.append(FuturesDepthFill(level.price_ticks, filled))
                remaining -= filled
            if remaining == 0:
                break
        return FuturesDepthSweep(requested_contracts, available_contracts, tuple(fills))


@dataclass(frozen=True, slots=True)
class FuturesExecutionFillEvidence:
    """One exact execution result backed by finite depth and ordered timestamps.

    Attributes:
        fill_model_id: Registered execution model identity.
        latency_model_id: Registered latency model identity.
        depth_model_id: Registered depth model identity.
        impact_model_id: Registered impact model identity.
        stale_data_policy_id: Registered stale-data policy identity.
        partial_fill_policy: Supported fill-or-kill or partial IOC rule.
        order_time_ns: UTC nanoseconds when the order is submitted.
        arrival_time_ns: UTC nanoseconds when the order reaches matching.
        fill_time_ns: UTC nanoseconds when matching consumes depth.
        acknowledgement_time_ns: UTC nanoseconds when the order acknowledgement is reported.
        fill_report_time_ns: UTC nanoseconds when the fill report is received.
        available_contracts: Claimed opposing-side depth, checked against the book.
        fill_bid_ticks: Exact bid ticks associated with the execution evidence.
        fill_ask_ticks: Exact ask ticks associated with the execution evidence.
        matching_book: Identified, contiguous book used to derive fills.
        filled_contracts: Optional fill claim; when present it must equal the sweep.
    """

    fill_model_id: str
    latency_model_id: str
    depth_model_id: str
    impact_model_id: str
    stale_data_policy_id: str
    partial_fill_policy: str
    order_time_ns: int
    arrival_time_ns: int
    fill_time_ns: int
    acknowledgement_time_ns: int
    fill_report_time_ns: int
    available_contracts: int
    fill_bid_ticks: int
    fill_ask_ticks: int
    matching_book: FuturesDepthBook
    filled_contracts: int | None = None

    def __post_init__(self) -> None:
        """Require identified models, finite depth, and ordered event time."""
        for field_name in (
            "fill_model_id",
            "latency_model_id",
            "depth_model_id",
            "impact_model_id",
            "stale_data_policy_id",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(self.partial_fill_policy, str) or self.partial_fill_policy not in {
            "fill_or_kill",
            "partial_ioc",
        }:
            raise ValueError("execution evidence has an unsupported partial-fill policy")
        if self.filled_contracts is not None and (
            type(self.filled_contracts) is not int or self.filled_contracts <= 0
        ):
            raise ValueError("filled_contracts must be a positive integer when supplied")
        if self.partial_fill_policy == "partial_ioc" and self.filled_contracts is None:
            raise ValueError("partial_ioc evidence requires an exact filled contract count")
        for field_name in (
            "order_time_ns",
            "arrival_time_ns",
            "fill_time_ns",
            "acknowledgement_time_ns",
            "fill_report_time_ns",
        ):
            if type(getattr(self, field_name)) is not int or getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be a nonnegative integer")
        if type(self.available_contracts) is not int or self.available_contracts <= 0:
            raise ValueError("execution evidence requires finite positive contract depth")
        if type(self.fill_bid_ticks) is not int or type(self.fill_ask_ticks) is not int:
            raise TypeError("execution fill quote ticks must be exact integers")
        if not isinstance(self.matching_book, FuturesDepthBook):
            raise TypeError("matching_book must be a validated FuturesDepthBook")
        if self.fill_ask_ticks < self.fill_bid_ticks:
            raise ValueError("execution fill ask ticks must not be below bid ticks")
        if self.arrival_time_ns < self.order_time_ns or self.fill_time_ns < self.arrival_time_ns:
            raise ValueError("execution fill times must follow order and arrival times")
        if self.acknowledgement_time_ns < self.order_time_ns:
            raise ValueError("order acknowledgement cannot precede order submission")
        if self.fill_report_time_ns < self.fill_time_ns:
            raise ValueError("fill report cannot precede matching fill time")


@dataclass(frozen=True, slots=True)
class FuturesVerifiedOrderInput:
    """Immutable source-bound order evidence consumed by simulator admission.

    A source adapter must create this record from verified, exact source rows. Its
    constructor checks the record shape and cross-identities; it does not attest
    to the provider's source authenticity. The matching book must share the quote's
    source, channel, reset epoch, source sequence, and source/receive timestamps.
    The validated ``side`` value is ``"buy"`` or ``"sell"`` only.

    Attributes:
        client_order_id: Stable caller identity used for admission idempotency.
        instrument_id: Exact futures instrument selected for the order.
        side: Market-order side.
        lots: Exact decimal lot quantity requested by the strategy.
        entry_ticks: Decision reference price in exact instrument ticks.
        stop_ticks: Protective stop in exact instrument ticks.
        quote_bid_ticks: Exact source bid ticks at decision time.
        quote_ask_ticks: Exact source ask ticks at decision time.
        quote_source_id: Market source identity for the quote and matching book.
        quote_source_channel_id: Channel identity for the quote and matching book.
        quote_reset_epoch: Source reset epoch for the quote and matching book.
        quote_sequence: Source sequence bound to the quote and matching book.
        quote_source_ns: UTC nanoseconds when the quote was produced.
        quote_received_ns: UTC nanoseconds when the quote was received.
        decision_time_ns: UTC nanoseconds when the strategy decision was made.
        decision_bar_index: Source row index used for decision-time evidence.
        decision_bar_ohlc_ticks: Exact OHLC ticks for the decision bar.
        dataset_manifest_sha256: Digest binding the source dataset manifest.
        dataset_available_at_ns: UTC nanoseconds when the dataset row became usable.
        dataset_instrument_master_sha256: Instrument-master digest recorded by the dataset.
        futures_feature_identity: Feature and contract identity used for the decision.
        mapping: Effective exact lot-to-contract mapping.
        instrument: Exact instrument tick, multiplier, and contract specification.
        instrument_master_sha256: Instrument-master digest used by the order profile.
        policy: Effective account risk policy used for admission.
        account: Versioned account view used for the risk decision.
        execution: Fill, depth, timing, and matching-book evidence.
        execution_profile: Frozen model and policy identities for the order.
    """

    client_order_id: str
    instrument_id: str
    side: Literal["buy", "sell"]
    lots: str
    entry_ticks: int
    stop_ticks: int
    quote_bid_ticks: int
    quote_ask_ticks: int
    quote_source_id: str
    quote_source_channel_id: str
    quote_reset_epoch: str
    quote_sequence: int
    quote_source_ns: int
    quote_received_ns: int
    decision_time_ns: int
    decision_bar_index: int
    decision_bar_ohlc_ticks: tuple[int, int, int, int]
    dataset_manifest_sha256: str
    dataset_available_at_ns: int
    dataset_instrument_master_sha256: str
    futures_feature_identity: FuturesFeatureIdentity
    mapping: FuturesLotMapping
    instrument: InstrumentSpec
    instrument_master_sha256: str
    policy: FuturesAccountPolicy
    account: FuturesAccountView
    execution: FuturesExecutionFillEvidence
    execution_profile: FuturesExecutionProfile

    def __post_init__(self) -> None:
        """Validate exact values, source chronology, effective identities and scope."""
        for field_name in (
            "client_order_id",
            "instrument_id",
            "quote_source_id",
            "quote_source_channel_id",
            "quote_reset_epoch",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.side not in {"buy", "sell"}:
            raise ValueError("side must be 'buy' or 'sell'")
        if not isinstance(self.lots, str):
            raise TypeError("lots must be an exact decimal string")
        try:
            lot_value = Decimal(self.lots)
        except InvalidOperation as exc:
            raise ValueError("lots must be an exact finite decimal value") from exc
        if not lot_value.is_finite() or lot_value <= 0:
            raise ValueError("lots must be finite and positive")
        for field_name in ("entry_ticks", "stop_ticks", "quote_bid_ticks", "quote_ask_ticks"):
            if type(getattr(self, field_name)) is not int:
                raise TypeError(f"{field_name} must be an exact integer")
        for field_name in (
            "quote_sequence",
            "quote_source_ns",
            "quote_received_ns",
            "decision_time_ns",
            "decision_bar_index",
            "dataset_available_at_ns",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a nonnegative integer")
        if self.decision_bar_index < 0:
            raise ValueError("decision_bar_index must be nonnegative")
        if self.quote_ask_ticks < self.quote_bid_ticks:
            raise ValueError("quote ask ticks must not be below bid ticks")
        if self.quote_source_ns > self.quote_received_ns:
            raise ValueError("quote receive time cannot precede its source time")
        if self.quote_received_ns > self.decision_time_ns:
            raise ValueError("decision cannot precede quote availability")
        if self.dataset_available_at_ns > self.decision_time_ns:
            raise ValueError("decision cannot precede dataset availability")
        if self.side == "buy":
            if self.entry_ticks != self.quote_ask_ticks or self.stop_ticks >= self.entry_ticks:
                raise ValueError("buy entry and protective stop ticks are inconsistent")
        elif self.entry_ticks != self.quote_bid_ticks or self.stop_ticks <= self.entry_ticks:
            raise ValueError("sell entry and protective stop ticks are inconsistent")
        if (
            not isinstance(self.decision_bar_ohlc_ticks, tuple)
            or len(self.decision_bar_ohlc_ticks) != 4
            or any(type(value) is not int for value in self.decision_bar_ohlc_ticks)
        ):
            raise ValueError("decision_bar_ohlc_ticks must contain four exact integers")
        for field_name in (
            "dataset_manifest_sha256",
            "dataset_instrument_master_sha256",
            "instrument_master_sha256",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not _is_sha256(value):
                raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
        if not isinstance(self.futures_feature_identity, FuturesFeatureIdentity):
            raise TypeError("futures_feature_identity must be a FuturesFeatureIdentity")
        if not isinstance(self.mapping, FuturesLotMapping):
            raise TypeError("mapping must be a FuturesLotMapping")
        if not isinstance(self.instrument, InstrumentSpec):
            raise TypeError("instrument must be an InstrumentSpec")
        if not isinstance(self.policy, FuturesAccountPolicy):
            raise TypeError("policy must be a FuturesAccountPolicy")
        if not isinstance(self.account, FuturesAccountView):
            raise TypeError("account must be a FuturesAccountView")
        if not isinstance(self.execution, FuturesExecutionFillEvidence):
            raise TypeError("execution must be FuturesExecutionFillEvidence")
        if not isinstance(self.execution_profile, FuturesExecutionProfile):
            raise TypeError("execution_profile must be a FuturesExecutionProfile")
        requested_contracts = Fraction(Decimal(self.lots)) * Fraction(
            self.mapping.contracts_per_lot_num, self.mapping.contracts_per_lot_den
        )
        if requested_contracts.denominator != 1:
            raise ValueError("requested lots must map to an exact contract count")
        filled_contracts = self.execution.filled_contracts
        if filled_contracts is not None and (
            filled_contracts > requested_contracts.numerator
            or filled_contracts > self.execution.available_contracts
        ):
            raise ValueError("filled contract count exceeds request or executable depth")
        if self.execution_profile.partial_fill_policy == "fill_or_kill" and (
            filled_contracts is not None and filled_contracts != requested_contracts.numerator
        ):
            raise ValueError("fill_or_kill evidence cannot report a partial fill")
        book = self.execution.matching_book
        if book.instrument_id != self.instrument_id:
            raise ValueError("matching book instrument differs from the verified order")
        if (
            book.source_id != self.quote_source_id
            or book.channel_id != self.quote_source_channel_id
            or book.reset_epoch != self.quote_reset_epoch
            or book.source_sequence != self.quote_sequence
            or book.source_time_ns != self.quote_source_ns
            or book.received_at_ns != self.quote_received_ns
        ):
            raise ValueError("matching-book source identity differs from the verified quote")
        best_bid = max(level.price_ticks for level in book.levels if level.side == "bid")
        best_ask = min(level.price_ticks for level in book.levels if level.side == "ask")
        if (self.quote_bid_ticks, self.quote_ask_ticks) != (best_bid, best_ask):
            raise ValueError("quote ticks differ from the matching-book top of book")
        if self.decision_time_ns - self.quote_received_ns > self.execution_profile.max_quote_age_ns:
            raise ValueError("futures quote exceeds the decision-time age bound")
        if self.quote_received_ns - self.quote_source_ns > self.execution_profile.max_quote_age_ns:
            raise ValueError("futures quote exceeds the execution profile age bound")
        if self.execution.order_time_ns != self.decision_time_ns:
            raise ValueError("execution order time must equal the verified decision time")
        if (
            self.execution.fill_time_ns - self.quote_source_ns
            > self.execution_profile.max_quote_age_ns
        ):
            raise ValueError("execution fill quote exceeds the stale-data age bound")
        sweep = book.sweep_market_order(
            self.side,
            requested_contracts.numerator,
            order_arrival_time_ns=self.execution.arrival_time_ns,
            max_book_age_ns=self.execution_profile.max_quote_age_ns,
        )
        if self.execution.available_contracts != sweep.available_contracts:
            raise ValueError("claimed available depth differs from the matching book")
        if self.execution.filled_contracts is not None and (
            self.execution.filled_contracts != sweep.filled_contracts
        ):
            raise ValueError("claimed filled contracts differ from the matching-book sweep")
        expected_model_ids = (
            ("fill_model_id", self.execution_profile.fill_model_id),
            ("latency_model_id", self.execution_profile.latency_model_id),
            ("depth_model_id", self.execution_profile.depth_model_id),
            ("impact_model_id", self.execution_profile.impact_model_id),
            ("stale_data_policy_id", self.execution_profile.stale_data_policy_id),
            ("partial_fill_policy", self.execution_profile.partial_fill_policy),
        )
        if any(getattr(self.execution, name) != expected for name, expected in expected_model_ids):
            raise ValueError("execution evidence model identities differ from the profile")
        if (self.side == "buy" and self.execution.fill_ask_ticks != self.entry_ticks) or (
            self.side == "sell" and self.execution.fill_bid_ticks != self.entry_ticks
        ):
            raise ValueError("execution fill price does not match the requested entry ticks")
        if (
            self.instrument_id != self.instrument.instrument_id
            or self.mapping.instrument_id != self.instrument.instrument_id
            or self.policy.symbol != self.instrument.instrument_id
        ):
            raise ValueError("instrument identity differs across verified order inputs")
        if self.mapping.instrument_master_sha256 != self.instrument_master_sha256:
            raise ValueError("lot mapping instrument-master identity mismatch")
        if self.dataset_instrument_master_sha256 != self.instrument_master_sha256:
            raise ValueError("dataset instrument-master identity mismatch")
        if self.mapping.policy_id != self.policy.policy_id:
            raise ValueError("lot mapping policy identity mismatch")
        if self.account.account_id != self.policy.account_id:
            raise ValueError("account state and policy scope differ")
        if self.account.risk_state_id is None or self.account.risk_state_version is None:
            raise ValueError("simulator admission requires a versioned account state")
        if (
            self.execution_profile.instrument != self.instrument
            or self.execution_profile.mapping != self.mapping
            or self.execution_profile.instrument_master_sha256 != self.instrument_master_sha256
            or self.execution_profile.policy != self.policy
            or self.execution_profile.dataset_manifest_sha256 != self.dataset_manifest_sha256
            or self.execution_profile.futures_feature_identity != self.futures_feature_identity
        ):
            raise ValueError("verified order identities differ from the execution profile")

    @property
    def requested_contracts(self) -> int:
        """Return the exact contract quantity requested by the order.

        Returns:
            Exact integer quantity implied by the lot mapping.
        """
        return (
            Fraction(Decimal(self.lots))
            * Fraction(
                self.mapping.contracts_per_lot_num,
                self.mapping.contracts_per_lot_den,
            )
        ).numerator

    @property
    def filled_contracts(self) -> int:
        """Return the exact quantity filled by the selected execution policy.

        Returns:
            Exact contracts consumed from the verified matching book.
        """
        return self.depth_sweep.filled_contracts

    @property
    def cancelled_contracts(self) -> int:
        """Return the IOC remainder cancelled after the reported fill.

        Returns:
            Requested contracts that were not consumed from finite depth.
        """
        return self.requested_contracts - self.filled_contracts

    @property
    def depth_sweep(self) -> FuturesDepthSweep:
        """Return the price-priority sweep against the verified as-of book.

        Returns:
            Exact price-level fills and available opposing-side depth.
        """
        return self.execution.matching_book.sweep_market_order(
            self.side,
            self.requested_contracts,
            order_arrival_time_ns=self.execution.arrival_time_ns,
            max_book_age_ns=self.execution_profile.max_quote_age_ns,
        )

    @property
    def filled_stop_risk_cents(self) -> int:
        """Return fee-exclusive stop risk for the exact consumed price levels.

        Returns:
            Whole-cent stop risk for consumed contracts, including configured
            adverse execution ticks and excluding separately charged fees.
        """
        risk = sum(
            Fraction(abs(self.stop_ticks - fill.price_ticks) + self.mapping.adverse_execution_ticks)
            * self.instrument.tick_size
            * self.instrument.multiplier
            * fill.contracts
            * 100
            for fill in self.depth_sweep.fills
        )
        if risk.denominator != 1:
            raise ValueError("futures fill-level stop risk is not an integral number of cents")
        return risk.numerator

    def matches_context(self, context: FuturesPendingOrderContextLike) -> bool:
        """Return whether the source order binds to the requested simulator intent.

        Args:
            context: Immutable simulator context that the provider was asked to satisfy.

        Returns:
            Whether the order identity, geometry, timing, profile and account all match.
        """
        try:
            lots_match = Decimal(self.lots) == Decimal(str(context.lots))
        except (InvalidOperation, ValueError):
            lots_match = False
        return all(
            (
                self.client_order_id == context.client_order_id,
                self.instrument_id == context.instrument,
                self.side == context.side,
                lots_match,
                self.entry_ticks == context.entry_ticks,
                self.stop_ticks == context.stop_ticks,
                self.decision_time_ns == context.decision_time_ns,
                self.decision_bar_index == context.decision_bar_index,
                self.decision_bar_ohlc_ticks == context.bar_ohlc_ticks,
                self.execution_profile.profile_id == context.execution_profile_id,
                context.account is None or self.account == context.account,
            )
        )


class FuturesPendingOrderContextLike(Protocol):
    """Structural type for the execution mixin's immutable provider context."""

    @property
    def client_order_id(self) -> str:
        """Return the unique ID assigned to the pending client order.

        Returns:
            Stable client order ID.
        """
        ...

    @property
    def instrument(self) -> str:
        """Return the exact instrument identity used for the pending order.

        Returns:
            Instrument identifier.
        """
        ...

    @property
    def side(self) -> str:
        """Return the pending order side as ``buy`` or ``sell``.

        Returns:
            Order side.
        """
        ...

    @property
    def lots(self) -> str:
        """Return the exact decimal lot quantity requested by the order.

        Returns:
            Canonical decimal lot quantity.
        """
        ...

    @property
    def entry_ticks(self) -> int:
        """Return the entry price in integer instrument ticks.

        Returns:
            Exact entry price in ticks.
        """
        ...

    @property
    def stop_ticks(self) -> int:
        """Return the protective stop price in integer instrument ticks.

        Returns:
            Exact protective stop price in ticks.
        """
        ...

    @property
    def decision_time_ns(self) -> int:
        """Return the UTC nanosecond timestamp of the decision.

        Returns:
            Decision timestamp in UTC nanoseconds.
        """
        ...

    @property
    def decision_bar_index(self) -> int:
        """Return the environment-local index of the completed decision bar.

        Returns:
            Index of the completed decision bar.
        """
        ...

    @property
    def bar_ohlc_ticks(self) -> tuple[int, int, int, int]:
        """Return the completed decision bar's exact OHLC ticks.

        Returns:
            Open, high, low and close ticks in that order.
        """
        ...

    @property
    def account(self) -> FuturesAccountView | None:
        """Return the source-bound account view when one was supplied.

        Returns:
            Versioned account view, or ``None`` if the request omitted it.
        """
        ...

    @property
    def execution_profile_id(self) -> str | None:
        """Return the identity of the resolved futures execution profile.

        Returns:
            Execution profile ID, or ``None`` if it was not resolved.
        """
        ...


@dataclass(frozen=True, slots=True)
class FuturesStagedOpen:
    """Broker position and account copy built before the atomic simulator commit."""

    position: Position
    account: AccountState


@dataclass(frozen=True, slots=True)
class FuturesSimulatorAccountSnapshot:
    """One committed simulator account and position state."""

    execution_profile: FuturesExecutionProfile
    policy: FuturesAccountPolicy
    account_view: FuturesAccountView
    account: AccountState
    position: Position | None


@dataclass(frozen=True, slots=True)
class FuturesAdmissionTransition:
    """Result of a simulator admission and atomic position transition."""

    allowed: bool
    reason: str
    snapshot: FuturesSimulatorAccountSnapshot
    order_risk: FuturesOrderRisk | None = None
    replayed: bool = False


class FuturesPositionStageRefusal(RuntimeError):
    """Known simulator open refusal raised before an account transition commits."""

    def __init__(self, reason: str) -> None:
        """Create a refusal with its stable simulator reason.

        Args:
            reason: Stable reason code explaining why the open was refused.
        """
        super().__init__(reason)
        self.reason = reason


class FuturesSimulatorAccountTransition:
    """Account-scoped exact admission with version checks and idempotent open commit."""

    def __init__(
        self,
        *,
        execution_profile: FuturesExecutionProfile,
        policy: FuturesAccountPolicy,
        account_view: FuturesAccountView,
        account: AccountState,
        position: Position | None = None,
    ) -> None:
        """Create a simulator account transition from one versioned account snapshot.

        Args:
            execution_profile: Validated profile that binds instrument and fill semantics.
            policy: Account policy used for admission and reservation.
            account_view: Versioned account risk view used as the starting snapshot.
            account: Simulator account whose equity must match the risk view.
            position: Existing open position, if the account already holds one.
        """
        if policy != execution_profile.policy:
            raise ValueError("simulator account policy differs from the execution profile")
        if account_view.account_id != policy.account_id:
            raise ValueError("account state and policy scope differ")
        if account_view.risk_state_id is None or account_view.risk_state_version is None:
            raise ValueError("simulator account transition requires a versioned account state")
        if _account_equity_cents(account) != account_view.equity_cents:
            raise ValueError("simulator account equity differs from its versioned risk view")
        self._snapshot = FuturesSimulatorAccountSnapshot(
            execution_profile, policy, account_view, account, position
        )
        self._orders: dict[str, tuple[tuple[object, ...], FuturesAdmissionTransition]] = {}
        self._position_order_id: str | None = None
        self._lock = RLock()

    @property
    def snapshot(self) -> FuturesSimulatorAccountSnapshot:
        """Return the currently committed account/position state.

        Returns:
            Immutable account and position snapshot.
        """
        with self._lock:
            return self._snapshot

    def admit_and_open(
        self,
        intent: FuturesVerifiedOrderInput,
        stage_open: Callable[[FuturesOrderRisk], FuturesStagedOpen | None],
    ) -> FuturesAdmissionTransition:
        """Reserve, stage and atomically commit one futures position.

        Admission and open exposure are published under one account lock. A
        failed stage leaves account, risk, position and idempotency records
        unchanged. Identical replay returns the prior receipt; payload changes
        under the same client order ID refuse.

        Args:
            intent: Verified order and account evidence to admit.
            stage_open: Callback that builds an isolated position and account copy.

        Returns:
            Admission receipt with the committed snapshot or a stable refusal reason.
        """
        with self._lock:
            signature = _order_signature(intent)
            existing = self._orders.get(intent.client_order_id)
            if existing is not None:
                if existing[0] != signature:
                    return FuturesAdmissionTransition(
                        False,
                        "futures_client_order_id_conflict",
                        self._snapshot,
                        existing[1].order_risk,
                    )
                return replace(existing[1], replayed=True)

            current = self._snapshot
            if intent.policy != current.policy:
                return FuturesAdmissionTransition(
                    False, "futures_policy_identity_mismatch", current
                )
            if intent.execution_profile != current.execution_profile:
                return FuturesAdmissionTransition(
                    False, "futures_execution_profile_mismatch", current
                )
            if intent.account.account_id != current.account_view.account_id:
                return FuturesAdmissionTransition(False, "futures_account_scope_mismatch", current)
            if intent.account != current.account_view:
                return FuturesAdmissionTransition(
                    False, "futures_risk_state_version_mismatch", current
                )
            if current.position is not None:
                return FuturesAdmissionTransition(False, "futures_position_already_open", current)
            if not current.policy.approved:
                return FuturesAdmissionTransition(False, "futures_policy_not_approved", current)

            order_risk = map_futures_tick_order_risk(
                mapping=intent.mapping,
                instrument=intent.instrument,
                instrument_master_sha256=intent.instrument_master_sha256,
                policy=current.policy,
                client_order_id=intent.client_order_id,
                lots=intent.lots,
                entry_ticks=intent.entry_ticks,
                stop_ticks=intent.stop_ticks,
                side=intent.side,
                decision_time_ns=intent.decision_time_ns,
            )
            requested_order_risk = order_risk
            if (
                current.execution_profile.partial_fill_policy == "fill_or_kill"
                and intent.execution.available_contracts < requested_order_risk.contracts
            ):
                return FuturesAdmissionTransition(
                    False, "futures_execution_depth_insufficient", current, order_risk
                )
            decision = decide_futures_entry(
                current.policy,
                current.account_view,
                requested_order_risk,
                intent.decision_time_ns,
            )
            if not decision.allowed:
                self._retain_latches(decision)
                return FuturesAdmissionTransition(
                    False, decision.reason, self._snapshot, order_risk
                )

            filled_contracts = intent.filled_contracts
            try:
                filled_stop_risk_cents = intent.filled_stop_risk_cents
            except ValueError:
                return FuturesAdmissionTransition(
                    False,
                    "futures_partial_risk_not_integral_cents",
                    current,
                    requested_order_risk,
                )
            order_risk = replace(
                requested_order_risk,
                contracts=filled_contracts,
                stop_risk_cents=filled_stop_risk_cents,
            )
            filled_decision = decide_futures_entry(
                current.policy,
                current.account_view,
                order_risk,
                intent.decision_time_ns,
            )
            if not filled_decision.allowed:
                self._retain_latches(filled_decision)
                return FuturesAdmissionTransition(
                    False, filled_decision.reason, self._snapshot, order_risk
                )

            try:
                staged = stage_open(order_risk)
            except FuturesPositionStageRefusal as exc:
                return FuturesAdmissionTransition(False, exc.reason, self._snapshot, order_risk)
            if staged is None:
                return FuturesAdmissionTransition(
                    False, "futures_simulated_open_refused", self._snapshot, order_risk
                )
            committed_view = self._committed_view(
                current.account_view,
                current.policy,
                order_risk,
                staged.account,
                intent.execution.fill_time_ns,
                filled_decision.account_floor_cents,
            )
            self._snapshot = FuturesSimulatorAccountSnapshot(
                current.execution_profile,
                current.policy,
                committed_view,
                staged.account,
                staged.position,
            )
            self._position_order_id = intent.client_order_id
            result = FuturesAdmissionTransition(True, "admitted", self._snapshot, order_risk)
            self._orders[intent.client_order_id] = (signature, result)
            return result

    def commit_close(
        self,
        position: Position,
        staged_position: Position,
        staged_account: AccountState,
        *,
        publish_environment: Callable[[], None],
        rollback_environment: Callable[[], None],
    ) -> bool:
        """Commit broker/account close state with a full-close risk release.

        Partial closes publish their staged broker/account state but retain the
        full original risk and margin reservation. No per-contract split is
        inferred. Full closes release the exact reservation in the same locked
        transition that publishes the flat broker position.

        Args:
            position: Currently committed position being closed.
            staged_position: Broker-produced position after the requested close.
            staged_account: Isolated account state after the close fill.
            publish_environment: Callback that publishes the staged environment state.
            rollback_environment: Callback restoring the prior state if publish fails.

        Returns:
            Whether the staged close was committed.
        """
        with self._lock:
            if self._snapshot.position is not position or staged_position.size > position.size:
                return False
            current = self._snapshot.account_view
            full_close = staged_position.size <= 0
            closed_contracts = position.futures_contracts - staged_position.futures_contracts
            if (
                position.futures_contracts <= 0
                or staged_position.futures_contracts < 0
                or closed_contracts <= 0
                or current.open_contracts < closed_contracts
                or full_close != (staged_position.futures_contracts == 0)
            ):
                return False
            updated_view = replace(
                current,
                equity_cents=_account_equity_cents(staged_account),
                open_contracts=current.open_contracts - closed_contracts,
                risk_state_version=(current.risk_state_version or 0) + 1,
            )
            if full_close:
                if self._position_order_id is None:
                    return False
                committed = self._orders.get(self._position_order_id)
                if committed is None or committed[1].order_risk is None:
                    return False
                order = committed[1].order_risk
                reservation = futures_order_reservation_cents(self._snapshot.policy, order)
                margin = order.contracts * self._snapshot.policy.margin_per_contract_cents
                if current.open_risk_cents < reservation:
                    return False
                updated_view = replace(
                    updated_view,
                    open_risk_cents=current.open_risk_cents - reservation,
                    available_margin_cents=current.available_margin_cents + margin,
                )
            try:
                publish_environment()
            except Exception:
                rollback_environment()
                raise
            self._snapshot = replace(
                self._snapshot,
                account_view=updated_view,
                account=staged_account,
                position=None if full_close else position,
            )
            if full_close:
                self._position_order_id = None
            return True

    def record_verified_close_time(self, fill_time_ns: int) -> bool:
        """Advance observation time only from an exact, monotonic close fill timestamp.

        Args:
            fill_time_ns: Nonnegative UTC nanoseconds from the verified close fill.

        Returns:
            Whether the timestamp was valid and monotonic.
        """
        if type(fill_time_ns) is not int or fill_time_ns < 0:
            return False
        with self._lock:
            current = self._snapshot.account_view
            if fill_time_ns < current.observed_at_ns:
                return False
            if fill_time_ns == current.observed_at_ns:
                return True
            self._snapshot = replace(
                self._snapshot,
                account_view=replace(current, observed_at_ns=fill_time_ns),
            )
            return True

    def _retain_latches(self, decision: Any) -> None:
        """Persist hard-floor latches reported by the shared evaluator.

        Args:
            decision: Risk decision containing any newly breached or locked floors.
        """
        daily_breached = bool(getattr(decision, "daily_breached", False))
        account_breached = bool(getattr(decision, "account_breached", False))
        profit_locked = bool(getattr(decision, "daily_profit_locked", False))
        floor = getattr(decision, "account_floor_cents", None)
        current = self._snapshot.account_view
        retained_floor = current.retained_account_floor_cents
        if floor is not None:
            retained_floor = floor if retained_floor is None else max(retained_floor, floor)
        retained_daily_breach = current.daily_breached or daily_breached
        retained_account_breach = current.account_breached or account_breached
        retained_profit_lock = current.daily_profit_locked or profit_locked
        if (
            retained_daily_breach == current.daily_breached
            and retained_account_breach == current.account_breached
            and retained_profit_lock == current.daily_profit_locked
            and retained_floor == current.retained_account_floor_cents
        ):
            return
        updated = replace(
            current,
            daily_breached=retained_daily_breach,
            account_breached=retained_account_breach,
            daily_profit_locked=retained_profit_lock,
            retained_account_floor_cents=retained_floor,
            risk_state_version=(current.risk_state_version or 0) + 1,
        )
        if updated != current:
            self._snapshot = replace(self._snapshot, account_view=updated)

    @staticmethod
    def _committed_view(
        account: FuturesAccountView,
        policy: FuturesAccountPolicy,
        order: FuturesOrderRisk,
        staged_account: AccountState,
        fill_time_ns: int,
        decision_floor: int | None,
    ) -> FuturesAccountView:
        """Move an admitted order's exact reservation directly into open exposure.

        Args:
            account: Versioned account view before the fill.
            policy: Account policy defining risk and margin reservation amounts.
            order: Validated order risk and contract count.
            staged_account: Simulator account copy after the entry fill.
            fill_time_ns: UTC nanoseconds when the order filled.
            decision_floor: Account floor returned by the admission decision, if any.

        Returns:
            Updated account view with reserved risk converted to open exposure.
        """
        risk = futures_order_reservation_cents(policy, order)
        margin = order.contracts * policy.margin_per_contract_cents
        retained_floor = account.retained_account_floor_cents
        if decision_floor is not None:
            retained_floor = (
                decision_floor if retained_floor is None else max(retained_floor, decision_floor)
            )
        return replace(
            account,
            equity_cents=_account_equity_cents(staged_account),
            observed_at_ns=fill_time_ns,
            open_risk_cents=account.open_risk_cents + risk,
            open_contracts=account.open_contracts + order.contracts,
            available_margin_cents=account.available_margin_cents - margin,
            retained_account_floor_cents=retained_floor,
            risk_state_version=(account.risk_state_version or 0) + 1,
        )


def _order_signature(intent: FuturesVerifiedOrderInput) -> tuple[object, ...]:
    """Return order facts whose change under one ID is a replay conflict.

    Args:
        intent: Verified order to reduce to its replay identity fields.

    Returns:
        Immutable tuple of order, source, account and execution identities.
    """
    return (
        intent.client_order_id,
        intent.instrument_id,
        intent.side,
        intent.lots,
        intent.entry_ticks,
        intent.stop_ticks,
        intent.quote_bid_ticks,
        intent.quote_ask_ticks,
        intent.quote_source_id,
        intent.quote_source_channel_id,
        intent.quote_reset_epoch,
        intent.quote_sequence,
        intent.quote_source_ns,
        intent.quote_received_ns,
        intent.decision_time_ns,
        intent.decision_bar_index,
        intent.decision_bar_ohlc_ticks,
        intent.dataset_manifest_sha256,
        intent.dataset_available_at_ns,
        intent.dataset_instrument_master_sha256,
        intent.futures_feature_identity,
        intent.mapping,
        intent.instrument,
        intent.instrument_master_sha256,
        intent.policy,
        intent.execution,
        intent.execution_profile,
    )


def _account_equity_cents(account: AccountState) -> int:
    """Return simulator equity as integral cents without reconstructing a binary float.

    Args:
        account: Simulator account holding the equity value.

    Returns:
        Equity as exact integer cents.
    """
    value = Decimal(str(account.equity)) * 100
    integral = value.to_integral_value()
    if value != integral:
        raise ValueError("simulator account equity is not an integral number of cents")
    return int(integral)


__all__ = [
    "FuturesAdmissionTransition",
    "FuturesDepthBook",
    "FuturesDepthFill",
    "FuturesDepthLevel",
    "FuturesDepthSweep",
    "FuturesExecutionFillEvidence",
    "FuturesPositionStageRefusal",
    "FuturesSimulatorAccountSnapshot",
    "FuturesSimulatorAccountTransition",
    "FuturesStagedOpen",
    "FuturesVerifiedOrderInput",
]
