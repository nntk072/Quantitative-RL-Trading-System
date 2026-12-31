"""Apply the simulation's resolved account policy to Studio paper ledgers."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any, cast
from zoneinfo import ZoneInfo

from simulation.environment.trading_environment_factory import guardrail_kwargs
from trading.account import AccountState
from trading.policy import build_payout_reset_event, resolve_trading_policy
from trading.risk import FTMOGuardrails, FTMOMidnightSnapshotUnavailable, ftmo_trading_day
from trading.risk.contracts import RiskDailyPnlBasis


class StudioRiskLedger:
    """Track configured risk, session anchors and payouts using the engine contracts."""

    def __init__(self, cfg: Any) -> None:
        """Resolve explicit hard limits from the same configuration as training.

        Args:
            cfg: Resolved training configuration containing policy, session and costs.
        """
        self.policy = resolve_trading_policy(cfg)
        block = cfg.get("trading_policy", {})
        limits = (
            block.get("repeated_payout", {}) if self.policy.repeated_payout else cfg.get("ftmo", {})
        )
        required = ("daily_loss_limit_pct", "max_loss_limit_initial_pct")
        if not all(key in limits and limits[key] is not None for key in required):
            raise ValueError("explicit daily and maximum loss limits are required")
        if "max_drawdown_mode" not in cfg.get("ftmo", {}):
            raise ValueError("explicit maximum drawdown mode is required")
        self.guardrails = FTMOGuardrails(**guardrail_kwargs(cfg))
        self.session_timezone = ZoneInfo(str(cfg.session.tz))
        costs = cfg.get("costs", {})
        keys = (
            "spread_us100",
            "spread_us500",
            "slippage_points",
            "commission_per_lot",
            "point_value",
        )
        if not all(key in costs for key in keys):
            raise ValueError("explicit paper execution costs are required")
        self.costs = {key: float(costs[key]) for key in keys}
        self.point_value = self.costs["point_value"] * float(cfg.account.contract_size)
        if (
            any(not math.isfinite(value) or value < 0 for value in self.costs.values())
            or not math.isfinite(self.point_value)
            or self.point_value <= 0
        ):
            raise ValueError("invalid paper execution costs")
        self.initial = float(
            self.policy.operating_balance
            if self.policy.repeated_payout
            else cfg.account.initial_balance
        )
        if self.policy.repeated_payout and float(cfg.account.initial_balance) != self.initial:
            raise ValueError("repeated payout initial balance must equal operating balance")
        self.reset()

    def reset(self) -> None:
        """Start a new explicitly reset paper ledger."""
        self.account = AccountState(
            initial_balance=self.initial,
            policy_mode=self.policy.mode,
            daily_pnl_basis_override=cast(RiskDailyPnlBasis | None, self.policy.daily_pnl_basis),
        )
        self.session_id: Any = None
        self.breaches: dict[str, bool] = {"daily": False, "maximum": False, "trailing": False}
        self.events: list[dict[str, Any]] = []
        self.cycle = 0

    def advance(self, timestamp: int, session_id: Any, *, open_position: bool) -> None:
        """Reset anchors only on an identified session transition.

        Args:
            timestamp: Observation time in Unix seconds.
            session_id: Source session identifier, or ``None`` to derive the local date.
            open_position: Whether exposure remains open across the transition.

        Raises:
            FTMOMidnightSnapshotUnavailable: An open position crosses Prague midnight
                without a verified equity snapshot.
        """
        if self.policy.daily_loss_reset_source == "prague_midnight":
            session_id = ftmo_trading_day(datetime.fromtimestamp(timestamp, UTC))
        elif session_id is None:
            session_id = (
                datetime.fromtimestamp(timestamp, UTC).astimezone(self.session_timezone).date()
            )
        if self.session_id is not None and session_id != self.session_id:
            if self.policy.daily_loss_reset_source == "prague_midnight" and open_position:
                raise FTMOMidnightSnapshotUnavailable(
                    "open position crossed FTMO midnight without a verified snapshot"
                )
            self.account.record_eod_equity()
            self.account.reset_daily()
        self.session_id = session_id

    def mark(self, open_pnl: float, timestamp: int) -> str:
        """Latch only breaches recognized by the shared guardrail operators.

        Args:
            open_pnl: Current unrealized profit or loss in account currency.
            timestamp: Unix seconds recorded with any newly latched breach.

        Returns:
            First latched breach kind, or an empty string when no breach exists.
        """
        self.account.update_equity(open_pnl)
        checks = (
            ("daily", self.guardrails.check_daily),
            ("maximum", self.guardrails.check_max_drawdown),
            ("trailing", self.guardrails.check_trailing_dd),
        )
        for name, check in checks:
            if check(self.account) and not self.breaches[name]:
                self.breaches[name] = True
                self.events.append(
                    {
                        "type": "breach",
                        "kind": name,
                        "time": timestamp,
                        "equity": self.account.equity,
                    }
                )
        return next((name for name, latched in self.breaches.items() if latched), "")

    def close(self, pnl: float, remaining_pnl: float = 0.0) -> None:
        """Record realized P&L, including the remaining open mark on scale-out.

        Args:
            pnl: Realized profit or loss for the closed quantity.
            remaining_pnl: Unrealized profit or loss on the remaining quantity.
        """
        self.account.close_partial(pnl, remaining_pnl)

    def payout(self, timestamp: int) -> float:
        """Apply the shared flat-only payout transition and retain its ledger event.

        Args:
            timestamp: Unix seconds recorded for the payout transition.

        Returns:
            Payout in account currency, or zero when no transition is allowed.
        """
        if any(self.breaches.values()):
            return 0.0
        event = build_payout_reset_event(
            balance=self.account.balance,
            policy=self.policy,
            cycle=self.cycle,
            event_time=timestamp,
            max_drawdown_mode=self.guardrails.max_drawdown_mode,
        )
        if event is None:
            return 0.0
        self.events.append(event)
        self.cycle += 1
        self.account.reset_operating_balance(
            float(event["balance_after_reset"]), max_drawdown_mode=self.guardrails.max_drawdown_mode
        )
        return float(event["payout"])

    def floors(self) -> tuple[float, float]:
        """Return current daily and maximum equity floors for display and replay.

        Returns:
            Daily floor followed by the maximum-loss floor in account currency.
        """
        anchor = (
            self.account.session_start_balance
            if self.account.daily_pnl_basis == "ftmo_midnight_balance"
            else self.account.session_start_equity
        )
        return anchor - self.guardrails.daily_limit_for(
            self.account
        ), self.guardrails.max_loss_floor_for(self.account)

    def permits_stop_risk(self, risk_usd: float) -> bool:
        """Apply the engine's per-trade ceiling and remaining hard-loss capacity.

        Args:
            risk_usd: Proposed stop loss exposure in US dollars.

        Returns:
            Whether the exposure fits below both floors without a latched breach.
        """
        return (
            not any(self.breaches.values())
            and not self.guardrails.check_trade_risk(risk_usd, self.account)
            and risk_usd < min(self.account.equity - floor for floor in self.floors())
        )

    def instrument_costs(self, symbol: str) -> tuple[float, float, float]:
        """Resolve configured costs for the supported paper instruments.

        Args:
            symbol: Supported cash instrument identifier.

        Returns:
            Round-trip commission, configured spread and round-trip slippage.

        Raises:
            ValueError: No paper cost configuration exists for the symbol.
        """
        name = symbol.upper()
        key = {"US100.CASH": "spread_us100", "US500.CASH": "spread_us500"}.get(name)
        if key is None:
            raise ValueError("configured paper costs are unavailable for this symbol")
        return (
            2 * self.costs["commission_per_lot"],
            self.costs[key],
            2 * self.costs["slippage_points"],
        )
