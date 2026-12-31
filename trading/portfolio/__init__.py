"""Multi-instrument portfolio allocation and cross-margin financing models."""

from .allocator import (
    CrossMarginReport,
    PositionMarginSpec,
    StrategyVolatilityProfile,
    allocate_risk_parity,
    evaluate_cross_margin,
)

__all__ = [
    "CrossMarginReport",
    "PositionMarginSpec",
    "StrategyVolatilityProfile",
    "allocate_risk_parity",
    "evaluate_cross_margin",
]
