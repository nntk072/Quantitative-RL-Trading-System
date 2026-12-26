"""Pre-send risk gate with fail-closed account and order checks.

The explicit futures modes require current account and order risk inputs.
Futures live mode also requires approved, effective evidence of automation
entitlement. Legacy callers supply loss floors through the observation methods.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from live.contract.value_objects import DispatchAction, MarketQuote, OrderIntent, OrderKind
from trading.account import (
    CfdAccountView,
    CfdFirmPolicyProfile,
    FuturesAccountPolicy,
    FuturesAccountView,
    cfd_loss_floors,
)
from trading.risk import (
    FuturesOrderRisk,
    decide_futures_entry,
    futures_order_reservation_cents,
)

AccountRiskMode = Literal["legacy", "futures_paper", "futures_live"]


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
    """Report admission or the first risk check that refused an order.

    Attributes:
        admitted: Whether the intent passed the gate and may be sent.
        reason: ``admitted`` on success, otherwise the first refusal code.
    """

    admitted: bool
    reason: str


ADMITTED = GateDecision(True, "admitted")


class RiskGate:
    """Hold fail-closed risk latches and enforce pre-send order limits.

    Session daily-loss and profit-lock state can reset at a verified session
    transition. Emergency halt and rollout maximum-loss breach state persist
    until explicitly cleared by their respective controls.
    """

    def __init__(
        self,
        limits: RiskLimits,
        *,
        account_mode: AccountRiskMode = "legacy",
        futures_policy: FuturesAccountPolicy | None = None,
        cfd_policy: CfdFirmPolicyProfile | None = None,
    ) -> None:
        """Create a gate with the given limits.

        Args:
            limits: The configured live limits.
            account_mode: Legacy observations, futures paper, or approved futures live.
            futures_policy: Account policy resolved from the shared configuration.
            cfd_policy: Exact reviewed CFD firm-program policy, when CFD checks are enabled.

        Raises:
            ValueError: If a configured limit or account mode is invalid.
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
        if account_mode not in ("legacy", "futures_paper", "futures_live"):
            raise ValueError("unsupported risk gate account mode")
        if account_mode == "legacy" and futures_policy is not None:
            raise ValueError("futures policy requires an explicit futures account mode")
        self.limits = limits
        self._account_mode = account_mode
        self._futures_policy = futures_policy
        self._cfd_policy = cfd_policy
        self._halted = False
        self._breached = False
        self._account_breached = False
        self._profit_locked = False
        self._futures_account_floor_cents: int | None = None
        self._sent_ns: list[int] = []

    @property
    def halted(self) -> bool:
        """Whether new orders are blocked by an emergency halt.

        Returns:
            True when an emergency halt blocks new orders.
        """
        return self._halted

    @property
    def cfd_policy(self) -> CfdFirmPolicyProfile | None:
        """Return the immutable CFD policy bound to this gate, if configured.

        Returns:
            Bound firm policy, or ``None`` for a non-CFD gate.
        """
        return self._cfd_policy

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

    @property
    def max_total_risk_cents(self) -> int | None:
        """Return the immutable configured cap for open and pending futures risk.

        Returns:
            The configured total-risk cap, or ``None`` when no futures policy exists.
        """
        return None if self._futures_policy is None else self._futures_policy.max_total_risk_cents

    def halt(self) -> None:
        """Block all new orders until ``resume`` is called by the operator.

        Returns:
            ``None``. Sets the emergency halt latch.
        """
        self._halted = True

    def resume(self) -> None:
        """Clear the emergency halt without clearing either breach latch.

        Returns:
            ``None``.
        """
        self._halted = False

    def latch_breach(self) -> None:
        """Set the session daily-loss breach latch, such as during log replay.

        Returns:
            ``None``.
        """
        self._breached = True

    def latch_account_breach(self) -> None:
        """Set the rollout-scoped maximum-loss breach latch.

        Returns:
            ``None``.
        """
        self._account_breached = True

    def observe_equity(self, equity_cents: int, floor_cents: int) -> None:
        """Latch a breach when equity is strictly below the session floor (Python predicate).

        Args:
            equity_cents: Current equity in cents.
            floor_cents: Session floor in cents, from the domain daily-loss rule.

        Returns:
            ``None``; the breach latch changes only when equity is below the floor.
        """
        if equity_cents < floor_cents:
            self._breached = True

    def observe_account_equity(self, equity_cents: int, max_loss_floor_cents: int) -> None:
        """Latch a permanent account breach when equity is strictly below the max-loss floor.

        Args:
            equity_cents: Current account equity in cents.
            max_loss_floor_cents: Rollout-scoped maximum drawdown floor in cents.

        Returns:
            ``None``; the account breach latch changes only below the floor.
        """
        if equity_cents < max_loss_floor_cents:
            self._account_breached = True

    def start_session(self) -> None:
        """Reset session daily-loss and profit latches at a verified transition.

        Returns:
            ``None``. Emergency halt and account breach remain latched.
        """
        self._breached = False
        self._profit_locked = False

    def check(
        self,
        intent: OrderIntent,
        quote: MarketQuote | None,
        now_ns: int,
        *,
        futures_account: FuturesAccountView | None = None,
        futures_order: FuturesOrderRisk | None = None,
        cfd_account: CfdAccountView | None = None,
    ) -> GateDecision:
        """Decide whether ``intent`` may be sent now.

        Args:
            intent: The intent to check.
            quote: The latest quote for the intent's symbol, or None when none was received.
            now_ns: Current local time in UTC nanoseconds.
            futures_account: Reconciled, current futures account state.
            futures_order: Worst-case stop risk estimate for the exact futures order.
            cfd_account: Fresh reconciled CFD state bound to the exact policy revision.

        Returns:
            The decision; a refusal carries the first failing reason.
        """
        futures_refusal = self._futures_refusal(
            intent, quote, now_ns, futures_account, futures_order
        )
        cfd_refusal = self._cfd_refusal(now_ns, cfd_account)
        if self._halted:
            return GateDecision(False, "emergency_halt")
        if self._account_breached:
            return GateDecision(False, "max_loss_breach")
        if self._breached:
            return GateDecision(False, "daily_loss_breach")
        if self._profit_locked:
            return GateDecision(False, "daily_profit_lock")
        if futures_refusal is not None:
            return futures_refusal
        if cfd_refusal is not None:
            return cfd_refusal
        return self._check_order(intent, quote, now_ns)

    def _cfd_refusal(self, now_ns: int, state: CfdAccountView | None) -> GateDecision | None:
        """Fail closed when CFD policy or reconciled account evidence is invalid.

        Args:
            now_ns: Current decision time in UTC nanoseconds.
            state: Fresh account state bound to the policy, if available.

        Returns:
            A refusal decision when evidence or a loss floor fails; otherwise ``None``.
        """
        if self._cfd_policy is None:
            return GateDecision(False, "cfd_policy_missing") if state is not None else None
        policy = self._cfd_policy
        if not policy.is_effective_at(now_ns):
            return GateDecision(False, "cfd_policy_not_effective")
        if state is None:
            return GateDecision(False, "cfd_account_state_missing")
        if state.policy_id != policy.policy_id:
            return GateDecision(False, "cfd_policy_mismatch")
        if now_ns < state.observed_at_ns:
            return GateDecision(False, "cfd_account_state_from_future")
        if now_ns - state.observed_at_ns > 5_000_000_000:
            return GateDecision(False, "cfd_account_state_stale")
        if state.daily_breach_latched:
            self._breached = True
        if state.maximum_breach_latched:
            self._account_breached = True
        try:
            daily_floor, maximum_floor = cfd_loss_floors(policy, state)
        except (ValueError, TypeError):
            return GateDecision(False, "cfd_account_state_invalid")
        if state.equity_cents < daily_floor:
            self._breached = True
        if state.equity_cents < maximum_floor:
            self._account_breached = True
        return None

    def check_safety_action(
        self,
        intent: OrderIntent,
        quote: MarketQuote | None,
        now_ns: int,
        action: DispatchAction,
        *,
        futures_account: FuturesAccountView | None = None,
        futures_order: FuturesOrderRisk | None = None,
    ) -> GateDecision:
        """Admit a pre-verified reducing action while entry latches remain set.

        The runtime must independently prove that the action reduces its cleanly
        reconciled position and that no symbol order is pending. This gate keeps
        the ordinary quote, expiry, order-shape, size, and send-rate checks. It
        does not clear or modify any latch. Account-scoped/futures states are
        refused because the current account policy only defines entry admission.

        Args:
            intent: Reducing order intent already checked against reconciled position state.
            quote: Current causally valid market quote, when the order type requires one.
            now_ns: Current UTC time in nanoseconds for quote expiry and send-rate checks.
            action: EXIT, REDUCE_ONLY, or PROTECTION classification validated by the runtime.
            futures_account: Optional account snapshot; present values are refused until
                account-scoped safety-action policy is defined.
            futures_order: Optional futures stop-risk estimate; present values are refused
                until account-scoped safety-action policy is defined.

        Returns:
            A gate decision from ordinary order checks or a fail-closed safety refusal.
        """
        if not isinstance(action, DispatchAction) or action not in {
            DispatchAction.EXIT,
            DispatchAction.REDUCE_ONLY,
            DispatchAction.PROTECTION,
        }:
            return GateDecision(False, "safety_action_type_invalid")
        if (
            self._account_mode != "legacy"
            or futures_account is not None
            or futures_order is not None
        ):
            return GateDecision(False, "safety_account_state_unsupported")
        return self._check_order(intent, quote, now_ns)

    def _futures_refusal(
        self,
        intent: OrderIntent,
        quote: MarketQuote | None,
        now_ns: int,
        state: FuturesAccountView | None,
        order: FuturesOrderRisk | None,
    ) -> GateDecision | None:
        """Apply futures policy and reject risk estimates bound to different inputs.

        Args:
            intent: Order being evaluated.
            quote: Current quote used to bind the order risk estimate, if present.
            now_ns: Current local time in UTC nanoseconds.
            state: Current reconciled futures account view, if available.
            order: Futures stop-risk estimate, if available.

        Returns:
            A refusal decision when policy denies or cannot verify the inputs;
            otherwise ``None`` so the ordinary order checks can continue.
        """
        if self._account_mode == "legacy":
            if state is not None or order is not None:
                return GateDecision(False, "futures_account_mode_required")
            return None

        order_matches = order is None or (
            type(intent.lots) is int
            and (intent.client_order_id, intent.symbol, intent.lots)
            == (order.client_order_id, order.symbol, order.contracts)
            and order.side == intent.side.value
            and order.kind == intent.kind.value
            and order.limit_ticks == intent.limit_ticks
            and order.protective == intent.protective
            and quote is not None
            and (
                order.quote_source_ns,
                order.quote_receive_ns,
                order.quote_sequence,
                order.quote_bid_ticks,
                order.quote_ask_ticks,
            )
            == (
                quote.source_ns,
                quote.receive_ns,
                quote.sequence,
                quote.bid_ticks,
                quote.ask_ticks,
            )
        )
        known_floor = self._futures_account_floor_cents
        if (
            state is not None
            and known_floor is not None
            and (
                state.retained_account_floor_cents is None
                or state.retained_account_floor_cents < known_floor
            )
        ):
            state = replace(state, retained_account_floor_cents=known_floor)
        decision = decide_futures_entry(
            self._futures_policy,
            state,
            order if order_matches else None,
            now_ns,
            require_live_approval=self._account_mode == "futures_live",
        )
        self._breached |= decision.daily_breached
        self._account_breached |= decision.account_breached
        self._profit_locked |= decision.daily_profit_locked
        if decision.account_floor_cents is not None:
            self._futures_account_floor_cents = decision.account_floor_cents
        if decision.allowed and self._account_mode == "futures_live":
            return GateDecision(False, "futures_live_state_verification_unavailable")
        if (
            not order_matches
            and decision.reason == "futures_risk_inputs_missing"
            and state is not None
        ):
            return GateDecision(False, "futures_order_risk_mismatch")
        return None if decision.allowed else GateDecision(False, decision.reason)

    def required_futures_reservation_cents(self, order: FuturesOrderRisk) -> int | None:
        """Return the configured stop-and-fee reserve, or ``None`` without policy.

        Args:
            order: Exact contract count and stop-risk estimate.

        Returns:
            Required integer-cent reserve when a policy is configured.
        """
        if self._futures_policy is None:
            return None
        return futures_order_reservation_cents(self._futures_policy, order)

    def _check_order(
        self, intent: OrderIntent, quote: MarketQuote | None, now_ns: int
    ) -> GateDecision:
        """Check expiry, quote freshness and causality, order limits, and send rate.

        Args:
            intent: Order intent to validate.
            quote: Latest quote for the intent symbol, if available.
            now_ns: Current local time in UTC nanoseconds.

        Returns:
            Admission or the first refusal decision.
        """
        if intent.expires_ns and now_ns >= intent.expires_ns:
            return GateDecision(False, "intent_expired")
        if quote is None:
            return GateDecision(False, "no_market_data")
        if quote.symbol != intent.symbol:
            return GateDecision(False, "quote_symbol_mismatch")
        if quote.receive_ns > now_ns or quote.source_ns > now_ns:
            return GateDecision(False, "future_market_data")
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
            if intent.limit_ticks <= 0 and self._account_mode == "legacy":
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

        Returns:
            ``None``; appends the timestamp to the rolling send-rate window.
        """
        self._sent_ns.append(now_ns)
