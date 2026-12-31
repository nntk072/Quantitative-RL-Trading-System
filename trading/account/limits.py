"""Account loss floors and remaining risk capacity."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

FUTURES_ACCOUNT_POLICY_SCHEMA_V1 = "futures-account-policy-v1"
FuturesAccountStage = Literal["evaluation", "funded", "personal"]
FuturesDrawdownMode = Literal["static", "eod", "intraday_trailing"]
FuturesPolicyProvenance = Literal["synthetic", "provider_official"]


def canonical_daily_loss(session_start_equity: float, equity: float) -> float:
    """Return session-start equity minus current equity, floored at zero.

    Args:
        session_start_equity: Equity at the start of the current loss session.
        equity: Current account equity.

    Returns:
        Nonnegative realized daily loss.
    """
    return max(0.0, float(session_start_equity) - float(equity))


def daily_floor(session_start_equity: float, daily_loss_limit: float) -> float:
    """Calculate the lowest permitted equity for the daily-loss rule.

    Args:
        session_start_equity: Equity at the start of the loss session.
        daily_loss_limit: Maximum permitted daily loss in account currency.

    Returns:
        Equity floor for the session.
    """
    return float(session_start_equity) - float(daily_loss_limit)


def remaining_daily_capacity(
    session_start_equity: float, equity: float, daily_loss_limit: float
) -> float:
    """Calculate remaining loss capacity under the daily limit.

    Args:
        session_start_equity: Equity at the start of the loss session.
        equity: Current account equity.
        daily_loss_limit: Maximum permitted daily loss.

    Returns:
        Nonnegative remaining daily capacity.
    """
    return max(0.0, float(equity) - daily_floor(session_start_equity, daily_loss_limit))


def remaining_account_capacity(equity: float, account_floor: float) -> float:
    """Calculate equity available above the account floor.

    Args:
        equity: Current account equity.
        account_floor: Minimum permitted account equity.

    Returns:
        Nonnegative capacity above the floor.
    """
    return max(0.0, float(equity) - float(account_floor))


@dataclass(frozen=True, slots=True, kw_only=True)
class FuturesAccountPolicy:
    """Exact-cent entry limits and evidence for one futures account and instrument.

    All money uses integer USD cents and timestamps use integer UTC nanoseconds.
    Fix the policy ID to the reviewed revision of the limit, fee and margin
    schedules. A schedule change requires a new effective policy record.

    Attributes:
        policy_id: Identity of this effective revision.
        provider: Provider whose account the policy covers.
        account_id: Account scope identifier supplied with reconciled state.
        stage: Evaluation, funded or personal account stage.
        jurisdiction: Jurisdiction covered by the evidence.
        symbol: Exact instrument covered by the fee and margin schedule.
        provenance: Synthetic fixture or official provider documentation.
        source_reference: URI or document reference for the reviewed evidence.
        source_sha256: Lowercase SHA-256 digest of the evidence.
        retrieved_at_ns: Earliest time the evidence was available.
        effective_from_ns: Inclusive beginning of the policy's effective interval.
        effective_until_ns: Exclusive end of the effective interval.
        review_due_ns: Exclusive expiration of the evidence review.
        approved: Whether the evidence has been reviewed and approved.
        automated_use_permitted: Whether the evidence permits automated use.
        market_data_entitlement_verified: Whether target-account market data rights were verified.
        order_api_entitlement_verified: Whether target-account order API rights were verified.
        deployment_approved: Whether the exact deployment environment was approved.
        max_account_state_age_ns: Maximum age of the reconciled account state.
        daily_loss_limit_cents: Hard loss allowance from the session anchor.
        max_loss_limit_cents: Hard loss allowance from the account anchor.
        max_trade_risk_cents: Stop risk and fees allowed for one entry.
        max_total_risk_cents: Stop risk and fees allowed across open and pending entries.
        max_contracts: Maximum gross contracts across open and pending entries.
        drawdown_mode: Account anchor based on initial equity, completed sessions or intraday peaks.
        round_trip_fee_per_contract_cents: Conservative fee reserve per new contract.
        margin_per_contract_cents: Conservative incremental margin required per new contract.
        daily_profit_lock_cents: Approved realized session profit trigger, when configured.
        schema_version: Version of the exact-cent policy contract.
    """

    policy_id: str
    provider: str
    account_id: str
    stage: FuturesAccountStage
    jurisdiction: str
    symbol: str
    provenance: FuturesPolicyProvenance
    source_reference: str
    source_sha256: str
    retrieved_at_ns: int
    effective_from_ns: int
    effective_until_ns: int
    review_due_ns: int
    approved: bool
    automated_use_permitted: bool
    max_account_state_age_ns: int
    daily_loss_limit_cents: int
    max_loss_limit_cents: int
    max_trade_risk_cents: int
    max_total_risk_cents: int
    max_contracts: int
    drawdown_mode: FuturesDrawdownMode
    round_trip_fee_per_contract_cents: int
    margin_per_contract_cents: int
    market_data_entitlement_verified: bool = False
    order_api_entitlement_verified: bool = False
    deployment_approved: bool = False
    daily_profit_lock_cents: int | None = None
    schema_version: str = FUTURES_ACCOUNT_POLICY_SCHEMA_V1

    def __post_init__(self) -> None:
        """Reject unsupported policy versions, evidence, and typed inputs."""
        if self.schema_version != FUTURES_ACCOUNT_POLICY_SCHEMA_V1:
            raise ValueError(f"unsupported futures account policy schema: {self.schema_version!r}")
        for field in (
            "policy_id",
            "provider",
            "account_id",
            "jurisdiction",
            "symbol",
            "source_reference",
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        if (
            not isinstance(self.source_sha256, str)
            or re.fullmatch(r"[a-f0-9]{64}", self.source_sha256) is None
        ):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if self.stage not in ("evaluation", "funded", "personal"):
            raise ValueError("unsupported futures account stage")
        if self.provenance not in ("synthetic", "provider_official"):
            raise ValueError("unsupported futures policy provenance")
        if self.drawdown_mode not in ("static", "eod", "intraday_trailing"):
            raise ValueError("unsupported futures drawdown mode")
        for field in (
            "approved",
            "automated_use_permitted",
            "market_data_entitlement_verified",
            "order_api_entitlement_verified",
            "deployment_approved",
        ):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be boolean")
        if self.provenance == "synthetic" and (self.approved or self.automated_use_permitted):
            raise ValueError(
                "synthetic futures policy cannot claim provider approval or entitlement"
            )
        self._validate_amounts_and_dates()

    def _validate_amounts_and_dates(self) -> None:
        """Require positive limits and a non-empty reviewed effective interval."""
        for field in (
            "max_account_state_age_ns",
            "daily_loss_limit_cents",
            "max_loss_limit_cents",
            "max_trade_risk_cents",
            "max_total_risk_cents",
            "max_contracts",
            "margin_per_contract_cents",
        ):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        for field in (
            "retrieved_at_ns",
            "effective_from_ns",
            "effective_until_ns",
            "review_due_ns",
            "round_trip_fee_per_contract_cents",
        ):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if max(self.effective_from_ns, self.retrieved_at_ns) >= min(
            self.effective_until_ns, self.review_due_ns
        ):
            raise ValueError("futures policy must have a nonempty effective and reviewed interval")
        if self.max_trade_risk_cents > self.max_total_risk_cents:
            raise ValueError("max_trade_risk_cents must not exceed max_total_risk_cents")
        if self.daily_profit_lock_cents is not None and (
            type(self.daily_profit_lock_cents) is not int
            or self.daily_profit_lock_cents <= 0
            or self.provenance != "provider_official"
            or not self.approved
        ):
            raise ValueError(
                "daily_profit_lock_cents requires a positive integer and approved provider evidence"
            )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> FuturesAccountPolicy | None:
        """Resolve the same exact-cent settings for offline and live callers.

        Args:
            config: Resolved configuration rooted at the framework defaults.

        Returns:
            The configured policy, or None when no policy ID has been configured.

        Raises:
            ValueError: If the configured section or any required field is invalid.
        """
        settings = config.get("futures_account_policy")
        if settings is None:
            return None
        if not isinstance(settings, Mapping):
            raise ValueError("futures_account_policy must be a mapping")
        if settings.get("policy_id", "") == "":
            return None
        try:
            return cls(**settings)
        except TypeError as exc:
            raise ValueError("invalid futures_account_policy fields") from exc

    def is_effective_at(self, now_ns: int) -> bool:
        """Check evidence availability and policy validity at a decision timestamp.

        Args:
            now_ns: Decision time in UTC nanoseconds.

        Returns:
            Whether the policy applies at the decision time.
        """
        return type(now_ns) is int and max(
            self.effective_from_ns, self.retrieved_at_ns
        ) <= now_ns < min(self.effective_until_ns, self.review_due_ns)

    @property
    def identity_sha256(self) -> str:
        """Return the digest of every effective policy field.

        Returns:
            Lowercase SHA-256 digest suitable for binding an order risk decision
            to this exact account-policy revision.
        """
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class FuturesAccountView:
    """Reconciled account inputs shared by futures entry consumers.

    Attributes:
        account_id: Account scope covered by the snapshot.
        observed_at_ns: Availability time in UTC nanoseconds.
        equity_cents: Marked equity, including open PnL.
        initial_equity_cents: Original account anchor before withdrawals.
        session_start_equity_cents: Verified opening equity for the active risk session.
        open_risk_cents: Remaining worst-case loss and fees on filled positions.
        pending_risk_cents: Worst-case loss and fees reserved for pending entries.
        open_contracts: Gross filled contracts across the account.
        pending_contracts: Gross pending entry contracts across the account.
        available_margin_cents: Margin headroom after open and pending reservations.
        entry_window_open: Whether verified session and news rules permit an entry now.
        completed_session_peak_cents: Highest verified completed-session anchor, if required.
        intraday_peak_cents: Highest verified intraday anchor, if required.
        retained_account_floor_cents: Previously established hard floor, including after withdrawals.
        daily_realized_pnl_cents: Realized net PnL for the active risk session.
        daily_breached: Durable breach flag for the active risk session.
        account_breached: Durable account breach flag carried across sessions and withdrawals.
        daily_profit_locked: Durable profit-lock flag for the active risk session.
        risk_state_id: Account-scoped identity of the durable risk snapshot.
        risk_state_version: Monotonic version restored from the durable risk store.
    """

    account_id: str
    observed_at_ns: int
    equity_cents: int
    initial_equity_cents: int
    session_start_equity_cents: int
    open_risk_cents: int
    pending_risk_cents: int
    open_contracts: int
    pending_contracts: int
    available_margin_cents: int
    entry_window_open: bool
    completed_session_peak_cents: int | None = None
    intraday_peak_cents: int | None = None
    retained_account_floor_cents: int | None = None
    daily_realized_pnl_cents: int | None = None
    daily_breached: bool = False
    account_breached: bool = False
    daily_profit_locked: bool = False
    risk_state_id: str | None = None
    risk_state_version: int | None = None

    def __post_init__(self) -> None:
        """Validate the reconciled account snapshot and durable risk cursor."""
        if not isinstance(self.account_id, str) or not self.account_id.strip():
            raise ValueError("account_id must be a non-empty string")
        for field in ("initial_equity_cents", "session_start_equity_cents", "equity_cents"):
            if type(getattr(self, field)) is not int:
                raise ValueError(f"{field} must be an integer")
        for field in (
            "observed_at_ns",
            "open_risk_cents",
            "pending_risk_cents",
            "open_contracts",
            "pending_contracts",
        ):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if self.initial_equity_cents <= 0:
            raise ValueError("initial_equity_cents must be positive")
        if type(self.available_margin_cents) is not int:
            raise ValueError("available_margin_cents must be an integer")
        for field in (
            "completed_session_peak_cents",
            "intraday_peak_cents",
            "retained_account_floor_cents",
            "daily_realized_pnl_cents",
        ):
            value = getattr(self, field)
            if value is not None and type(value) is not int:
                raise ValueError(f"{field} must be an integer when supplied")
        for field in (
            "entry_window_open",
            "daily_breached",
            "account_breached",
            "daily_profit_locked",
        ):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be boolean")
        if self.risk_state_id is not None and (
            not isinstance(self.risk_state_id, str) or not self.risk_state_id.strip()
        ):
            raise ValueError("risk_state_id must be non-empty when supplied")
        if self.risk_state_version is not None and (
            type(self.risk_state_version) is not int or self.risk_state_version < 0
        ):
            raise ValueError("risk_state_version must be nonnegative when supplied")
        if (self.risk_state_id is None) != (self.risk_state_version is None):
            raise ValueError("risk_state_id and risk_state_version must be supplied together")


def futures_loss_floors(
    policy: FuturesAccountPolicy, state: FuturesAccountView
) -> tuple[int, int, bool]:
    """Derive the daily and account hard floors in cents from verified anchors.

    Args:
        policy: Effective futures policy.
        state: Reconciled state providing the relevant peaks and retained floor.

    Returns:
        Daily and account equity floors, and whether the account anchor is
        complete. A missing required peak leaves the known hard floor in force.
    """
    daily = state.session_start_equity_cents - policy.daily_loss_limit_cents
    anchor: int | None = state.initial_equity_cents
    if policy.drawdown_mode == "eod":
        anchor = state.completed_session_peak_cents
    elif policy.drawdown_mode == "intraday_trailing":
        anchor = (
            None
            if state.intraday_peak_cents is None
            else max(state.intraday_peak_cents, state.equity_cents)
        )
    highest_anchor = (
        state.initial_equity_cents if anchor is None else max(anchor, state.initial_equity_cents)
    )
    account = highest_anchor - policy.max_loss_limit_cents
    if state.retained_account_floor_cents is not None:
        account = max(account, state.retained_account_floor_cents)
    return daily, account, anchor is not None
