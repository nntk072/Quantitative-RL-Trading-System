"""Multi-strategy risk-parity capital allocation and cross-margin financing evaluation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class StrategyVolatilityProfile:
    """Risk-budget input for one strategy or instrument sleeve."""

    strategy_id: str
    symbol: str
    annualized_vol: float
    target_risk_budget: float = 1.0
    max_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate strategy identifiers, volatility, budget, and weight cap."""
        if not self.strategy_id.strip():
            raise ValueError("strategy_id must be non-empty")
        if not self.symbol.strip():
            raise ValueError("symbol must be non-empty")
        if not math.isfinite(self.annualized_vol) or self.annualized_vol <= 0.0:
            raise ValueError("annualized_vol must be finite and positive")
        if not math.isfinite(self.target_risk_budget) or self.target_risk_budget <= 0.0:
            raise ValueError("target_risk_budget must be finite and positive")
        if not math.isfinite(self.max_weight) or self.max_weight <= 0.0:
            raise ValueError("max_weight must be finite and positive")


@dataclass(frozen=True, slots=True)
class PositionMarginSpec:
    """Margin and overnight financing parameters for one open position."""

    symbol: str
    notional_usd: float
    initial_margin_rate: float
    maintenance_margin_rate: float
    daily_financing_rate: float = 0.0

    def __post_init__(self) -> None:
        """Validate position notional, margin rates, and financing rate."""
        if not self.symbol.strip():
            raise ValueError("symbol must be non-empty")
        if not math.isfinite(self.notional_usd) or self.notional_usd < 0.0:
            raise ValueError("notional_usd must be finite and non-negative")
        if not (0.0 <= self.initial_margin_rate <= 1.0):
            raise ValueError("initial_margin_rate must be in [0, 1]")
        if not (0.0 <= self.maintenance_margin_rate <= self.initial_margin_rate):
            raise ValueError("maintenance_margin_rate must be in [0, initial_margin_rate]")
        if not math.isfinite(self.daily_financing_rate):
            raise ValueError("daily_financing_rate must be finite")


@dataclass(frozen=True, slots=True)
class CrossMarginReport:
    """Portfolio-level cross-margin utilization and liquidation status."""

    equity_usd: float
    gross_notional_usd: float
    initial_margin_usd: float
    maintenance_margin_usd: float
    free_margin_usd: float
    financing_cost_usd: float
    margin_ratio: float
    liquidation_triggered: bool


def allocate_risk_parity(
    profiles: Sequence[StrategyVolatilityProfile],
    *,
    correlation_matrix: Mapping[tuple[str, str], float] | None = None,
    max_gross_leverage: float = 1.0,
) -> dict[str, float]:
    """Compute correlation-adjusted inverse-volatility portfolio weights.

    Each strategy starts with weight proportional to
    ``target_risk_budget / annualized_vol``. When ``correlation_matrix`` is
    supplied, weights are scaled down by each strategy's average positive
    pairwise correlation with the rest of the portfolio so clustered risk does
    not receive full unadjusted leverage. Weights are capped per strategy and
    normalized to ``max_gross_leverage`` (never exceeding it).

    Args:
        profiles: Non-empty sequence of unique strategy volatility profiles.
        correlation_matrix: Optional symmetric mapping of
            ``(strategy_i, strategy_j) -> corr`` values in ``[-1, 1]``.
        max_gross_leverage: Positive cap on the sum of allocated weights.

    Returns:
        Mapping from ``strategy_id`` to allocated non-negative weight.

    Raises:
        ValueError: If profiles are empty, contain duplicate IDs, leverage is
            non-positive, or any correlation falls outside ``[-1, 1]``.
    """
    if not profiles:
        raise ValueError("profiles must be non-empty")
    if not math.isfinite(max_gross_leverage) or max_gross_leverage <= 0.0:
        raise ValueError("max_gross_leverage must be finite and positive")

    ids = [profile.strategy_id for profile in profiles]
    if len(set(ids)) != len(ids):
        raise ValueError("profiles must have unique strategy_id values")

    raw_weights = np.array(
        [profile.target_risk_budget / profile.annualized_vol for profile in profiles],
        dtype=np.float64,
    )

    if correlation_matrix is not None and len(profiles) > 1:
        penalties = np.ones(len(profiles), dtype=np.float64)
        for i, left_id in enumerate(ids):
            pos_corrs: list[float] = []
            for j, right_id in enumerate(ids):
                if i == j:
                    continue
                corr = correlation_matrix.get(
                    (left_id, right_id),
                    correlation_matrix.get((right_id, left_id), 0.0),
                )
                if not math.isfinite(corr) or not (-1.0 <= corr <= 1.0):
                    raise ValueError(
                        f"invalid correlation for ({left_id!r}, {right_id!r}): {corr!r}"
                    )
                if corr > 0.0:
                    pos_corrs.append(corr)
            if pos_corrs:
                penalties[i] = 1.0 / (1.0 + float(np.mean(pos_corrs)))
        raw_weights = raw_weights * penalties

    total_raw = float(np.sum(raw_weights))
    if total_raw <= 0.0 or not math.isfinite(total_raw):
        raise ValueError("unable to compute finite positive portfolio weights")

    weights = raw_weights / total_raw * max_gross_leverage
    for i, profile in enumerate(profiles):
        if weights[i] > profile.max_weight:
            weights[i] = profile.max_weight

    return {profile.strategy_id: float(weights[i]) for i, profile in enumerate(profiles)}


def evaluate_cross_margin(
    equity_usd: float,
    positions: Sequence[PositionMarginSpec],
    *,
    overnight_days: int = 0,
) -> CrossMarginReport:
    """Evaluate portfolio cross-margin headroom, financing cost, and liquidation status.

    Args:
        equity_usd: Current account equity in USD.
        positions: Active position margin specifications.
        overnight_days: Non-negative number of overnight roll days accrued.

    Returns:
        Immutable :class:`CrossMarginReport` summarizing margin health.

    Raises:
        ValueError: If ``equity_usd`` is non-finite or ``overnight_days`` is negative.
    """
    if not math.isfinite(equity_usd):
        raise ValueError("equity_usd must be finite")
    if overnight_days < 0:
        raise ValueError("overnight_days must be non-negative")

    gross_notional = sum(pos.notional_usd for pos in positions)
    initial_margin = sum(pos.notional_usd * pos.initial_margin_rate for pos in positions)
    maintenance_margin = sum(pos.notional_usd * pos.maintenance_margin_rate for pos in positions)
    financing_cost = sum(
        pos.notional_usd * pos.daily_financing_rate * overnight_days for pos in positions
    )
    adjusted_equity = equity_usd - financing_cost
    free_margin = adjusted_equity - initial_margin
    margin_ratio = math.inf if maintenance_margin == 0.0 else adjusted_equity / maintenance_margin
    liquidation_triggered = maintenance_margin > 0.0 and adjusted_equity <= maintenance_margin

    return CrossMarginReport(
        equity_usd=adjusted_equity,
        gross_notional_usd=gross_notional,
        initial_margin_usd=initial_margin,
        maintenance_margin_usd=maintenance_margin,
        free_margin_usd=free_margin,
        financing_cost_usd=financing_cost,
        margin_ratio=margin_ratio,
        liquidation_triggered=liquidation_triggered,
    )
