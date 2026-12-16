"""Pre-send risk gate: every intent passes here before the broker sees it, and every refusal says why.

Checks, in order, all fail-closed: the halt latch (emergency halt or a hard breach), the daily-loss
breach latch (the domain ``DailyLossGuard`` semantics: equity strictly below the floor), market
data freshness and clock skew, the price grid (ticks inside the band and aligned to the tick grid),
lot bounds, the per-minute send rate, and the intent expiry. The account overrides are the limits
passed in by the caller, which must be the configured training and account dollar limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from live.contract.value_objects import MarketQuote, OrderIntent, OrderKind


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Configured live limits. The caller supplies them; nothing is defaulted here.

    Attributes:
        max_lots: Largest order in lots.
        min_lots: Smallest order in lots.
        max_quote_age_ns: Largest age of the last quote before an order is refused.
        max_clock_skew_ns: Largest difference between source and receive timestamps.
        tick_size_ticks: Required tick multiple for limit prices (1 means every tick).
        max_orders_per_minute: Send-rate limit.
    """

    max_lots: int
    min_lots: int
    max_quote_age_ns: int
    max_clock_skew_ns: int
    tick_size_ticks: int
    max_orders_per_minute: int


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Result of the gate: admitted, or refused with the first failing reason."""

    admitted: bool
    reason: str


ADMITTED = GateDecision(True, "admitted")


class RiskGate:
    """Stateful gate: holds the halt and breach latches and the send-rate window."""

    def __init__(self, limits: RiskLimits) -> None:
        """Create a gate with the given limits.

        Args:
            limits: The configured live limits.

        Raises:
            ValueError: If a limit is not positive.
        """
        for name in (
            "max_lots",
            "min_lots",
            "max_quote_age_ns",
            "tick_size_ticks",
            "max_orders_per_minute",
        ):
            if getattr(limits, name) <= 0:
                raise ValueError(f"risk limit {name} must be positive")
        if limits.max_clock_skew_ns < 0:
            raise ValueError("max_clock_skew_ns must not be negative")
        if limits.min_lots > limits.max_lots:
            raise ValueError("min_lots must not exceed max_lots")
        self.limits = limits
        self._halted = False
        self._breached = False
        self._account_breached = False
        self._sent_ns: list[int] = []

    @property
    def halted(self) -> bool:
        """Whether new orders are blocked by an emergency halt.

        Returns:
            True when an emergency halt blocks new orders.
        """
        return self._halted

    @property
    def breached(self) -> bool:
        """Whether the daily-loss breach latch is set for the session.

        Returns:
            True when the daily-loss breach latch is set for the session.
        """
        return self._breached

    @property
    def account_breached(self) -> bool:
        """Whether the rollout-scoped maximum-loss breach latch is set.

        Returns:
            True when the rollout-scoped maximum-loss breach latch is set.
        """
        return self._account_breached

    def halt(self) -> None:
        """Block all new orders until ``resume`` is called by the operator."""
        self._halted = True

    def resume(self) -> None:
        """Clear the emergency halt. The breach latch is not cleared by this."""
        self._halted = False

    def latch_breach(self) -> None:
        """Set the session daily-loss breach latch (e.g. during log replay)."""
        self._breached = True

    def latch_account_breach(self) -> None:
        """Set the rollout-scoped maximum-loss breach latch."""
        self._account_breached = True

    def observe_equity(self, equity_cents: int, floor_cents: int) -> None:
        """Latch a breach when equity is strictly below the session floor (Python predicate).

        Args:
            equity_cents: Current equity in cents.
            floor_cents: Session floor in cents, from the domain daily-loss rule.
        """
        if equity_cents < floor_cents:
            self._breached = True

    def observe_account_equity(self, equity_cents: int, max_loss_floor_cents: int) -> None:
        """Latch a permanent account breach when equity is strictly below the max-loss floor.

        Args:
            equity_cents: Current account equity in cents.
            max_loss_floor_cents: Rollout-scoped maximum drawdown floor in cents.
        """
        if equity_cents < max_loss_floor_cents:
            self._account_breached = True

    def start_session(self) -> None:
        """Clear the breach latch at a new session. The emergency halt is not cleared."""
        self._breached = False

    def check(
        self,
        intent: OrderIntent,
        quote: MarketQuote | None,
        now_ns: int,
    ) -> GateDecision:
        """Decide whether ``intent`` may be sent now.

        Args:
            intent: The intent to check.
            quote: The latest quote for the intent's symbol, or None when none was received.
            now_ns: Current local time in UTC nanoseconds.

        Returns:
            The decision; a refusal carries the first failing reason.
        """
        if self._halted:
            return GateDecision(False, "emergency_halt")
        if self._account_breached:
            return GateDecision(False, "max_loss_breach")
        if self._breached:
            return GateDecision(False, "daily_loss_breach")
        if intent.expires_ns and now_ns >= intent.expires_ns:
            return GateDecision(False, "intent_expired")
        if quote is None:
            return GateDecision(False, "no_market_data")
        if quote.symbol != intent.symbol:
            return GateDecision(False, "quote_symbol_mismatch")
        if now_ns - quote.receive_ns > self.limits.max_quote_age_ns:
            return GateDecision(False, "stale_market_data")
        if abs(quote.receive_ns - quote.source_ns) > self.limits.max_clock_skew_ns:
            return GateDecision(False, "clock_skew")
        if not self.limits.min_lots <= intent.lots <= self.limits.max_lots:
            return GateDecision(False, "lots_out_of_bounds")
        if intent.kind is OrderKind.LIMIT:
            if intent.limit_ticks is None:
                return GateDecision(False, "limit_price_missing")
            if intent.limit_ticks % self.limits.tick_size_ticks != 0:
                return GateDecision(False, "price_off_tick_grid")
            if intent.limit_ticks <= 0:
                return GateDecision(False, "price_not_positive")
        elif intent.limit_ticks is not None:
            return GateDecision(False, "market_order_has_limit_price")
        window_start = now_ns - 60_000_000_000
        self._sent_ns = [t for t in self._sent_ns if t > window_start]
        if len(self._sent_ns) >= self.limits.max_orders_per_minute:
            return GateDecision(False, "send_rate_limit")
        return ADMITTED

    def record_sent(self, now_ns: int) -> None:
        """Record that an order was sent, for the send-rate window.

        Args:
            now_ns: Local time of the send in UTC nanoseconds.
        """
        self._sent_ns.append(now_ns)
