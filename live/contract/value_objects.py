"""Message types of the live execution contract.

Every external message carries its source timestamp and the local receive timestamp, both in UTC
nanoseconds, plus a sequence number. Prices are integer ticks and quantities are integer lots, so
no float rounding can change an order. Types are frozen dataclasses; the state lives in the runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any


class Side(StrEnum):
    """Identify the direction of an order or position.

    Values are ``buy`` and ``sell``; position accounting applies positive lots
    for buys and negative lots for sells.
    """

    BUY = "buy"
    SELL = "sell"


class OrderKind(StrEnum):
    """Identify a supported order type: market or limit."""

    MARKET = "market"
    LIMIT = "limit"


class DispatchAction(StrEnum):
    """Classify a requested live dispatch before applying entry-only policies.

    This value identifies intent only. It does not authorize an order or prove
    that broker-side protection or reduce-only semantics are available.
    """

    ENTRY = "entry"
    EXIT = "exit"
    REDUCE_ONLY = "reduce_only"
    CANCEL = "cancel"
    PROTECTION = "protection"


@dataclass(frozen=True, slots=True)
class BrokerScope:
    """Namespace broker-assigned identifiers by venue and account.

    Attributes:
        venue: Non-empty broker or venue identifier.
        account_id: Non-empty account identifier within the venue.
    """

    venue: str
    account_id: str

    def __post_init__(self) -> None:
        """Reject blank venue or account identifiers.

        Raises:
            ValueError: If either identity component is empty or whitespace-only.
        """
        if not self.venue.strip() or not self.account_id.strip():
            raise ValueError("broker scope requires a venue and an account")


LEGACY_SCOPE = BrokerScope("legacy", "legacy")


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """A request to trade, produced by the decision layer and checked by the risk gate.

    Attributes:
        client_order_id: Local identifier; unique per run. Doubles as the idempotency key.
        symbol: Broker-neutral instrument name.
        side: Buy or sell.
        kind: Market or limit.
        lots: Positive integer lots.
        limit_ticks: Limit price in ticks; required for limit orders, forbidden for market orders.
        created_ns: UTC nanoseconds when the decision was made.
        expires_ns: UTC nanoseconds after which an unfilled intent must not be sent; 0 for none.
        protective: Whether venue-side behavior links this order to an active position.
        reduce_only: Whether venue-side semantics prohibit increasing or reversing exposure.
    """

    client_order_id: str
    symbol: str
    side: Side
    kind: OrderKind
    lots: int
    limit_ticks: int | None
    created_ns: int
    expires_ns: int = 0
    scope: BrokerScope = LEGACY_SCOPE
    strategy_id: str = "legacy"
    parent_order_id: str | None = None
    replaces_order_id: str | None = None
    protective: bool = False
    reduce_only: bool = False

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> OrderIntent:
        """Decode serialized intent data, including legacy records without scope.

        Args:
            payload: Mapping containing the intent fields; ``side`` and ``kind``
                are string enum values, and ``scope`` is optional for legacy data.

        Returns:
            An intent with enum and broker-scope fields reconstructed.
        """
        return cls(
            **{
                **payload,
                "side": Side(payload["side"]),
                "kind": OrderKind(payload["kind"]),
                "scope": BrokerScope(**payload["scope"]) if "scope" in payload else LEGACY_SCOPE,
            }
        )


@dataclass(frozen=True, slots=True)
class MarketQuote:
    """Represent one timestamped bid and ask from the market stream.

    Attributes:
        symbol: Instrument identifier for the quote.
        bid_ticks: Best bid expressed in integer price ticks.
        ask_ticks: Best ask expressed in integer price ticks.
        source_ns: Quote source time in UTC nanoseconds.
        receive_ns: Local receive time in UTC nanoseconds.
        sequence: Source stream sequence number.
    """

    symbol: str
    bid_ticks: int
    ask_ticks: int
    source_ns: int
    receive_ns: int
    sequence: int


@dataclass(frozen=True, slots=True)
class Execution:
    """One fill report from the broker.

    Attributes:
        execution_id: Broker's identifier for this fill; the duplicate key.
        broker_order_id: Broker's identifier of the order that filled.
        client_order_id: Local identifier of that order, when the broker echoes it.
        side: Buy or sell.
        lots: Filled lots, positive.
        price_ticks: Fill price in ticks.
        source_ns: Broker timestamp of the fill.
        receive_ns: Local receive timestamp.
        sequence: Broker sequence number of the report stream.
        scope: Venue and account namespace for broker identifiers.
        symbol: Instrument identifier when supplied by the broker.
        epoch: Broker report-stream epoch used to distinguish sequence resets.
    """

    execution_id: str
    broker_order_id: str
    client_order_id: str | None
    side: Side
    lots: int
    price_ticks: int
    source_ns: int
    receive_ns: int
    sequence: int
    scope: BrokerScope = LEGACY_SCOPE
    symbol: str | None = None
    epoch: int = 0

    @property
    def economic_identity(self) -> tuple[str, str, Side, int, int, int, str | None]:
        """Return immutable economic fill data, independent of delivery metadata.

        Returns:
            Tuple of execution ID, broker order ID, side, lots, price ticks,
            source timestamp in UTC nanoseconds, and optional symbol.
        """
        return (
            self.execution_id,
            self.broker_order_id,
            self.side,
            self.lots,
            self.price_ticks,
            self.source_ns,
            self.symbol,
        )


@dataclass(frozen=True, slots=True)
class BrokerOrderReport:
    """Represent a broker status update for one order.

    Attributes:
        broker_order_id: Broker identifier for the order.
        client_order_id: Local identifier echoed by the broker.
        status: Broker status string mapped by the order state machine.
        reason: Broker-provided explanation for the status.
        source_ns: Broker event time in UTC nanoseconds.
        receive_ns: Local receive time in UTC nanoseconds.
        sequence: Report sequence within the broker stream epoch.
        scope: Venue and account namespace for broker identifiers.
        epoch: Broker stream epoch, which may change after sequence reset.
        filled_lots: Optional cumulative filled quantity in lots.
    """

    broker_order_id: str
    client_order_id: str
    status: str
    reason: str
    source_ns: int
    receive_ns: int
    sequence: int
    scope: BrokerScope = LEGACY_SCOPE
    epoch: int = 0
    filled_lots: int | None = None


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    """Represent the broker's position for one symbol in signed lots.

    Attributes:
        symbol: Instrument identifier.
        net_lots: Signed quantity; long is positive and short is negative.
        source_ns: Broker snapshot time in UTC nanoseconds.
        receive_ns: Local receive time in UTC nanoseconds.
        scope: Venue and account namespace for the position.
    """

    symbol: str
    net_lots: int
    source_ns: int
    receive_ns: int
    scope: BrokerScope = LEGACY_SCOPE


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    """Represent broker account balance and equity in integer cents.

    Attributes:
        balance_cents: Account balance in cents.
        equity_cents: Account equity in cents.
        source_ns: Broker snapshot time in UTC nanoseconds.
        receive_ns: Local receive time in UTC nanoseconds.
        scope: Venue and account namespace for the account values.
    """

    balance_cents: int
    equity_cents: int
    source_ns: int
    receive_ns: int
    scope: BrokerScope = LEGACY_SCOPE


@dataclass(frozen=True, slots=True)
class CfdAdmissionBinding:
    """Bind a CFD reservation to policy, account snapshot, and exact broker profile.

    ``provider_profile_identity_sha256`` ties durable order admission to the
    provider, environment, account, routes, and capabilities chosen at runtime.
    """

    policy_id: str
    policy_identity_sha256: str
    state_cursor: int
    reconciliation_request_id: str
    snapshot_as_of_ns: int
    account_balance_cents: int
    account_equity_cents: int
    account_observed_at_ns: int
    daily_reset_session_id: str
    daily_balance_anchor_cents: int
    daily_equity_anchor_cents: int
    maximum_balance_anchor_cents: int
    maximum_equity_anchor_cents: int
    daily_floor_cents: int
    maximum_floor_cents: int
    decision_ns: int
    provider_profile_identity_sha256: str | None = None

    def __post_init__(self) -> None:
        """Reject malformed or noncausal CFD admission evidence."""
        for field in ("policy_id", "reconciliation_request_id", "daily_reset_session_id"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonempty string")
        digest = self.policy_identity_sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("policy_identity_sha256 must be a lowercase SHA-256 digest")
        provider_digest = self.provider_profile_identity_sha256
        if provider_digest is not None and (
            not isinstance(provider_digest, str)
            or len(provider_digest) != 64
            or any(character not in "0123456789abcdef" for character in provider_digest)
        ):
            raise ValueError("provider_profile_identity_sha256 must be a lowercase SHA-256 digest")
        try:
            if (
                date.fromisoformat(self.daily_reset_session_id).isoformat()
                != self.daily_reset_session_id
            ):
                raise ValueError
        except ValueError as exc:
            raise ValueError("daily_reset_session_id must be an ISO date") from exc
        for field in (
            "state_cursor",
            "snapshot_as_of_ns",
            "account_balance_cents",
            "account_equity_cents",
            "account_observed_at_ns",
            "daily_balance_anchor_cents",
            "daily_equity_anchor_cents",
            "maximum_balance_anchor_cents",
            "maximum_equity_anchor_cents",
            "daily_floor_cents",
            "maximum_floor_cents",
            "decision_ns",
        ):
            if type(getattr(self, field)) is not int:
                raise ValueError(f"{field} must be an integer")
        if (
            self.state_cursor < 0
            or self.account_balance_cents <= 0
            or self.account_equity_cents <= 0
            or min(
                self.daily_balance_anchor_cents,
                self.daily_equity_anchor_cents,
                self.maximum_balance_anchor_cents,
                self.maximum_equity_anchor_cents,
            )
            < 0
        ):
            raise ValueError("CFD admission cursor and account values are invalid")
        if (
            min(
                self.snapshot_as_of_ns,
                self.account_observed_at_ns,
                self.decision_ns,
            )
            < 0
        ):
            raise ValueError("CFD admission timestamps must be nonnegative")
        if max(self.snapshot_as_of_ns, self.account_observed_at_ns) > self.decision_ns:
            raise ValueError("CFD admission evidence cannot be newer than its decision")


@dataclass(frozen=True, slots=True)
class FuturesAdmissionBinding:
    """Bind a futures reservation to policy, instrument, account, and broker evidence.

    Attributes:
        policy_identity_sha256: Digest of the effective exact-cent account policy.
        instrument_mapping_sha256: Digest of instrument economics and contract mapping.
        risk_state_id: Reconciliation request ID anchoring the account-risk snapshot.
        risk_state_version: OMS event watermark included in that risk snapshot.
        reconciliation_request_id: Broker request identity used for the clean OMS snapshot.
        snapshot_as_of_ns: Broker snapshot cutoff time in UTC nanoseconds.
        account_observed_at_ns: Account row source time in UTC nanoseconds.
        account_equity_cents: Integer-cent equity supplied to the risk decision.
        decision_ns: Decision time in UTC nanoseconds.
        provider_profile_identity_sha256: Digest of the exact selected provider profile.
    """

    policy_identity_sha256: str
    instrument_mapping_sha256: str
    risk_state_id: str
    risk_state_version: int
    reconciliation_request_id: str
    snapshot_as_of_ns: int
    account_observed_at_ns: int
    account_equity_cents: int
    decision_ns: int
    provider_profile_identity_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate immutable evidence identity and causal timestamps."""
        for field in ("policy_identity_sha256", "instrument_mapping_sha256"):
            value = getattr(self, field)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        provider_digest = self.provider_profile_identity_sha256
        if provider_digest is not None and (
            not isinstance(provider_digest, str)
            or len(provider_digest) != 64
            or any(character not in "0123456789abcdef" for character in provider_digest)
        ):
            raise ValueError("provider_profile_identity_sha256 must be a lowercase SHA-256 digest")
        for field in ("risk_state_id", "reconciliation_request_id"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        if type(self.risk_state_version) is not int or self.risk_state_version < 0:
            raise ValueError("risk_state_version must be a nonnegative integer")
        if type(self.account_equity_cents) is not int:
            raise ValueError("account_equity_cents must be an integer")
        if self.risk_state_id != self.reconciliation_request_id:
            raise ValueError("risk_state_id must match the clean reconciliation request")
        for field in ("snapshot_as_of_ns", "account_observed_at_ns", "decision_ns"):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if max(self.snapshot_as_of_ns, self.account_observed_at_ns) > self.decision_ns:
            raise ValueError("futures admission evidence cannot be newer than its decision")
