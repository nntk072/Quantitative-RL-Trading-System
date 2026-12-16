"""FTMO-style account state tracker.

Tracks equity, balance, daily P&L, and absolute loss from initial balance.
``max_drawdown`` here means peak loss from *initial* balance (not trailing HWM).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from trading.account.limits import (
    daily_floor as compute_daily_floor,
)
from trading.account.limits import (
    remaining_account_capacity as compute_remaining_account_capacity,
)
from trading.account.limits import (
    remaining_daily_capacity as compute_remaining_daily_capacity,
)

if TYPE_CHECKING:
    from trading.risk.contracts import RiskDailyPnlBasis, RiskState


@dataclass
class AccountState:
    """Mutable account state for the backtester / environment.

    Monetary fields are account-currency dollars. ``update_equity`` and
    ``close_trade`` validate inputs before mutating, so a rejected amount
    leaves the state unchanged.

    Attributes:
        initial_balance: Starting balance; must be finite and positive.
        policy_mode: ``"legacy"`` or ``"repeated_payout"``; any other value
            makes ``daily_pnl_basis`` raise ``ValueError`` unless an override
            is set.
        daily_pnl_basis_override: Explicit daily-PnL basis, or ``None`` for the
            session-equity default.
        balance: Realised balance (closed trades only).
        equity: Balance plus unrealised open P&L.
        peak_equity: Informational high-water mark of equity; not a loss limit.
        peak_eod_equity: High-water mark of equity at completed NY sessions.
        payout_drawdown_floor: Equity floor locked after a payout under a
            dynamic drawdown mode, else ``None``.
        max_peak_eod_drawdown_usd: Largest recorded drawdown from the
            end-of-session peak.
        session_start_balance: Balance at the start of the current loss session.
        session_start_equity: Equity at the start of the current loss session.
        daily_loss: Gross closed-trade losses this session; positive means loss.
        max_drawdown: Peak loss from the initial balance in dollars (positive),
            not a trailing drawdown.
        open_pnl: Unrealised P&L of open positions.
    """

    initial_balance: float = 100_000.0
    policy_mode: str = "legacy"
    daily_pnl_basis_override: RiskDailyPnlBasis | None = None
    balance: float = field(init=False)
    equity: float = field(init=False)
    peak_equity: float = field(init=False)
    peak_eod_equity: float = field(init=False)
    payout_drawdown_floor: float | None = field(init=False)
    max_peak_eod_drawdown_usd: float = field(init=False)
    session_start_balance: float = field(init=False)
    session_start_equity: float = field(init=False)
    daily_loss: float = field(init=False)
    max_drawdown: float = field(init=False)
    open_pnl: float = field(init=False)

    def __post_init__(self) -> None:
        """Validate inputs and set every derived field to the initial balance.

        Raises:
            ValueError: If ``initial_balance`` is non-finite, boolean, or not
                positive, or ``daily_pnl_basis_override`` is not one of the
                supported bases.
        """
        initial_balance = self._validated_amount(self.initial_balance, "initial_balance")
        if initial_balance <= 0.0:
            raise ValueError("initial_balance must be finite and positive")
        self.initial_balance = initial_balance
        if self.daily_pnl_basis_override not in {
            None,
            "session_net_equity",
            "legacy_gross_closed_losses",
            "ftmo_midnight_balance",
        }:
            raise ValueError(
                f"unsupported daily PnL basis override: {self.daily_pnl_basis_override!r}"
            )
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.peak_eod_equity = self.initial_balance
        self.payout_drawdown_floor = None
        self.max_peak_eod_drawdown_usd = 0.0
        self.session_start_balance = self.initial_balance
        self.session_start_equity = self.initial_balance
        self.daily_loss = 0.0
        self.max_drawdown = 0.0
        self.open_pnl = 0.0

    def _update_loss_from_initial(self) -> None:
        """Track peak absolute loss vs initial balance (FTMO max-loss, not trailing)."""
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        loss = self.loss_from_initial()
        if loss > self.max_drawdown:
            self.max_drawdown = loss

    def update_equity(self, open_pnl: float) -> None:
        """Recompute equity from balance + unrealised P&L and update loss tracking.

        Args:
            open_pnl: Unrealised P&L in account currency; stored as ``open_pnl``.

        Raises:
            ValueError: If ``open_pnl`` or the resulting equity is not finite.
        """
        pnl = self._validated_amount(open_pnl, "open_pnl")
        equity = self.balance + pnl
        if not math.isfinite(equity):
            raise ValueError("equity must remain finite")
        self.open_pnl = pnl
        self.equity = equity
        self._update_loss_from_initial()

    def close_trade(self, pnl: float) -> None:
        """Realise P&L from a closed trade and clear open P&L.

        Only losses add to ``daily_loss`` (by their absolute value); profits
        raise ``balance`` but never reduce ``daily_loss``.

        Args:
            pnl: Realised P&L in account currency (negative for a loss).

        Raises:
            ValueError: If ``pnl``, the new balance, or the new ``daily_loss``
                is not finite. State is unchanged in that case.
        """
        realized_pnl = self._validated_amount(pnl, "pnl")
        balance = self.balance + realized_pnl
        if not math.isfinite(balance):
            raise ValueError("balance must remain finite")
        daily_loss = self.daily_loss
        if realized_pnl < 0:
            daily_loss += abs(realized_pnl)
            if not math.isfinite(daily_loss):
                raise ValueError("daily_loss must remain finite")
        self.balance = balance
        self.open_pnl = 0.0
        self.equity = self.balance
        self._update_loss_from_initial()
        self.daily_loss = daily_loss

    def close_partial(self, pnl: float, remaining_open_pnl: float) -> None:
        """Realise P&L on a partial close and immediately set remaining open P&L.

        Args:
            pnl: Realised P&L for the closed portion in account currency.
            remaining_open_pnl: Unrealised P&L on the remaining open position.
        """
        realized_pnl = self._validated_amount(pnl, "pnl")
        rem_pnl = self._validated_amount(remaining_open_pnl, "remaining_open_pnl")
        balance = self.balance + realized_pnl
        equity = balance + rem_pnl
        if not math.isfinite(balance) or not math.isfinite(equity):
            raise ValueError("balance and equity must remain finite")
        daily_loss = self.daily_loss
        if realized_pnl < 0:
            daily_loss += abs(realized_pnl)
            if not math.isfinite(daily_loss):
                raise ValueError("daily_loss must remain finite")
        self.balance = balance
        self.open_pnl = rem_pnl
        self.equity = equity
        self._update_loss_from_initial()
        self.daily_loss = daily_loss

    def reset_daily(self) -> None:
        """Set a new session equity anchor and clear the prior loss counter."""
        self.session_start_balance = self.balance
        self.session_start_equity = self.equity
        self.daily_loss = 0.0

    def canonical_daily_loss(self) -> float:
        """Return the session loss under the selected daily-PnL basis.

        Returns:
            ``max(0, -daily_pnl)`` from ``to_risk_state``; zero while the
            session is flat or in profit.
        """
        state = self.to_risk_state(daily_loss_limit=0.0)
        return max(0.0, -state.daily_pnl)

    @property
    def daily_pnl_basis(self) -> RiskDailyPnlBasis:
        """Return the versioned daily-PnL basis used for daily risk.

        Returns:
            The explicitly selected basis, or session equity by default.

        Raises:
            ValueError: If no override is set and ``policy_mode`` is neither
                ``"legacy"`` nor ``"repeated_payout"``.
        """
        from trading.risk.contracts import (
            RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
        )

        if self.daily_pnl_basis_override is not None:
            return self.daily_pnl_basis_override
        if self.policy_mode not in {"legacy", "repeated_payout"}:
            raise ValueError(f"unknown account policy mode: {self.policy_mode!r}")
        return RISK_DAILY_PNL_BASIS_SESSION_EQUITY

    def to_risk_state(self, *, daily_loss_limit: float, open_risk: float = 0.0) -> RiskState:
        """Build the versioned risk-policy view of the current account.

        ``RiskState.daily_pnl`` is signed: positive for session gains and
        negative for session losses. Historical gross-negative-close accounting
        is available only when an old trace explicitly supplies that basis.

        Args:
            daily_loss_limit: Current hard or soft daily-loss threshold.
            open_risk: Risk already committed to open positions.

        Returns:
            A validated ``risk-state-v1`` account snapshot.

        Raises:
            ValueError: If the daily-PnL basis is invalid or ``RiskState``
                rejects its inputs.
        """
        from trading.risk.contracts import (
            RISK_DAILY_PNL_BASIS_SESSION_EQUITY,
            RiskState,
        )

        basis = self.daily_pnl_basis
        if basis == RISK_DAILY_PNL_BASIS_SESSION_EQUITY:
            daily_pnl = float(self.equity) - float(self.session_start_equity)
        elif basis == "ftmo_midnight_balance":
            # FTMO 2-Step: current equity versus the balance at Prague midnight.
            daily_pnl = float(self.equity) - float(self.session_start_balance)
        else:
            daily_pnl = -float(self.daily_loss)
        return RiskState(
            equity=float(self.equity),
            daily_pnl=daily_pnl,
            open_risk=float(open_risk),
            daily_loss_limit=float(daily_loss_limit),
            daily_pnl_basis=basis,
        )

    def daily_floor(self, daily_loss_limit: float) -> float:
        """Return the session equity anchor minus its fixed loss allowance.

        The anchor is the session-start balance under the
        ``ftmo_midnight_balance`` basis and the session-start equity otherwise.

        Args:
            daily_loss_limit: Maximum permitted daily loss in account currency.

        Returns:
            Anchor minus ``daily_loss_limit``.
        """
        anchor = (
            self.session_start_balance
            if self.daily_pnl_basis == "ftmo_midnight_balance"
            else self.session_start_equity
        )
        return compute_daily_floor(anchor, daily_loss_limit)

    def remaining_daily_capacity(self, daily_loss_limit: float) -> float:
        """Return equity above the daily floor, clamped at zero.

        Uses the same anchor as ``daily_floor``. A zero result means equity is
        at or below the floor; this method does not itself decide a breach.

        Args:
            daily_loss_limit: Maximum daily loss in account currency.

        Returns:
            Nonnegative remaining daily capacity.
        """
        anchor = (
            self.session_start_balance
            if self.daily_pnl_basis == "ftmo_midnight_balance"
            else self.session_start_equity
        )
        return compute_remaining_daily_capacity(anchor, self.equity, daily_loss_limit)

    def remaining_account_capacity(self, account_floor: float) -> float:
        """Return equity capacity above the account floor.

        Args:
            account_floor: Minimum permitted account equity.

        Returns:
            Nonnegative remaining account capacity.
        """
        return compute_remaining_account_capacity(self.equity, account_floor)

    def reset_operating_balance(
        self,
        post_payout_balance: float,
        *,
        max_drawdown_mode: str = "static",
    ) -> None:
        """Reset account anchors after payout while preserving retained profit.

        Args:
            post_payout_balance: Account balance remaining after withdrawal.
            max_drawdown_mode: Maximum-loss mode controlling the payout floor.
                ``"static"`` sets no floor; ``"eod"`` and ``"intraday_trailing"``
                lock the floor at ``initial_balance``.

        Raises:
            ValueError: If ``post_payout_balance`` is non-finite or negative, or
                ``max_drawdown_mode`` is not one of the three supported modes.
        """
        balance = self._validated_amount(post_payout_balance, "post_payout_balance")
        if balance < 0.0:
            raise ValueError("post_payout_balance must be non-negative")
        if max_drawdown_mode not in {"static", "eod", "intraday_trailing"}:
            raise ValueError("unsupported max_drawdown_mode for payout reset")
        self.balance = balance
        self.equity = balance
        self.open_pnl = 0.0
        self.peak_equity = max(self.peak_equity, self.equity)
        self.session_start_balance = self.balance
        self.session_start_equity = self.equity
        self.daily_loss = 0.0
        # Dynamic drawdowns lock at initial capital after payout; static mode
        # keeps its original fixed percentage floor and does not add a payout cap.
        self.payout_drawdown_floor = self.initial_balance if max_drawdown_mode != "static" else None

    @staticmethod
    def _validated_amount(value: float, name: str) -> float:
        """Return a finite monetary input or fail before mutating account state.

        Args:
            value: Monetary value to validate.
            name: Field name included in validation errors.

        Returns:
            Finite monetary amount as a float.

        Raises:
            ValueError: If ``value`` is a bool, is not convertible to float, or
                is NaN or infinite.
        """
        if isinstance(value, bool):
            raise ValueError(f"{name} must be finite")
        try:
            amount = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite") from exc
        if not math.isfinite(amount):
            raise ValueError(f"{name} must be finite")
        return amount

    def loss_from_initial(self) -> float:
        """Return the current loss versus the initial balance, floored at zero.

        Returns:
            ``max(0, initial_balance - equity)`` in account currency.
        """
        return max(0.0, self.initial_balance - self.equity)

    def drawdown_pct(self) -> float:
        """Return the peak loss from the initial balance as a fraction of it.

        Returns:
            ``max_drawdown / initial_balance``, or 0.0 if the initial balance is zero.
        """
        return self.max_drawdown / self.initial_balance if self.initial_balance else 0.0

    def trailing_drawdown_pct(self) -> float:
        """Current drawdown from peak equity (HWM) as a fraction of peak.

        Returns:
            ``(peak_equity - equity) / peak_equity`` floored at zero, or 0.0
            when ``peak_equity`` is not positive.
        """
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, (self.peak_equity - self.equity) / self.peak_equity)

    def record_eod_equity(self) -> float:
        """Record end-of-session equity and return drawdown from the prior EOD peak.

        Updates ``max_peak_eod_drawdown_usd`` and then ``peak_eod_equity`` in
        place; the returned drawdown is measured before the peak is raised.

        Returns:
            Dollar drawdown from the previous end-of-session equity peak.
        """
        drawdown_usd = self.peak_eod_drawdown_usd
        self.max_peak_eod_drawdown_usd = max(self.max_peak_eod_drawdown_usd, drawdown_usd)
        self.peak_eod_equity = max(self.peak_eod_equity, self.equity)
        return drawdown_usd

    @property
    def peak_eod_drawdown_usd(self) -> float:
        """Current dollar drawdown from the last completed-session equity peak.

        Returns:
            ``max(0, peak_eod_equity - equity)`` in account currency.
        """
        return max(0.0, self.peak_eod_equity - self.equity)

    def to_array(self) -> list[float]:
        """Return the account block of the environment observation.

        Returns:
            Five values, each divided by ``initial_balance``: balance minus
            one, equity minus one, open P&L, daily loss, and peak loss from
            the initial balance, in that order.
        """
        return [
            self.balance / self.initial_balance - 1.0,
            self.equity / self.initial_balance - 1.0,
            self.open_pnl / self.initial_balance,
            self.daily_loss / self.initial_balance,
            self.max_drawdown / self.initial_balance,
        ]
