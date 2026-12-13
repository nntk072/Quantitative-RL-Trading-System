"""Transaction cost model: spread, slippage, commission."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

TRADE_CASHFLOW_SCHEMA_VERSION = "trade_fill_cashflow.v2"
FILL_COST_PROVENANCE_SCHEMA_VERSION = "fill_cost_provenance.v1"


@dataclass(frozen=True)
class CostModel:
    """Holds cost parameters and computes fill costs.

    Attributes:
        spread_points: Default bid/ask spread in price units (0.6 is the US100 default).
        slippage_points: Adverse slippage per fill in price units.
        commission_per_lot: Explicit commission per lot per side.
        point_value: Account currency per price unit per contract-size unit.
        point_size: Minimum price increment (0.01 for US100).
    """

    spread_points: float = 0.6
    slippage_points: float = 0.0
    commission_per_lot: float = 0.0
    point_value: float = 1.0
    point_size: float = 0.01

    def __post_init__(self) -> None:
        """Reject cost parameters that cannot describe valid quotes and fees.

        Raises:
            ValueError: If ``spread_points``, ``slippage_points`` or
                ``commission_per_lot`` is a bool, non-numeric, non-finite, or
                negative, or ``point_value`` or ``point_size`` is not finite
                and strictly positive.
        """
        for name in ("spread_points", "slippage_points", "commission_per_lot"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("point_value", "point_size"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")

    def total_cost(self, lots: float, direction: int | None = None) -> float:
        """Return the explicit transaction cost for one side of a trade.

        Spread and slippage are not part of this method. Spread is applied by the
        bid/ask quote (``bar_quote``), and slippage is applied to the quote on the
        tick and protective-level paths before :meth:`fill_price` selects a side.
        This method therefore includes only explicit broker fees (commission).

        Args:
            lots: Positive trade size in lots.
            direction: +1 = long, -1 = short (unused here but provided for extensibility).

        Returns:
            ``commission_per_lot * lots`` in account currency.
        """
        return self.commission_per_lot * lots

    def fill_price(self, bid: float, ask: float, direction: int) -> float:
        """Select the executable side of an already adjusted market quote.

        Direction mapping:
        - ``+1``: buy side (ask)
        - ``-1``: sell side (bid)

        The execution path applies spread and slippage to the quote before
        this side-selection step.

        Args:
            bid (float): Bid price
            ask (float): Ask price
            direction (int): +1 for long (buy at ask), -1 for short (sell at bid)

        Returns:
            Price from the selected quote side.

        Raises:
            ValueError: If ``direction`` is not ``-1`` or ``+1``.
        """
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or +1")
        if direction == 1:
            return ask
        if direction == -1:
            return bid
        # Fail closed: an invalid side must never be priced as a short fill (INV-OPS).
        raise ValueError(f"direction must be +1 or -1, got {direction!r}")

    def bar_quote(self, close: float, bar_spread: float | None = None) -> tuple[float, float]:
        """Derive bid/ask from close price using spread.

        In MT5 data, close is typically the bid price.
        Ask is derived as bid + spread.

        Args:
            close (float): Bar close price (MT5 close = bid)
            bar_spread (float | None): Spread in points from data, or use default

        Returns:
            tuple[float, float]: ``(bid, ask)`` prices; the spread is added to
            the close and no slippage is applied here.
        """
        sp = bar_spread if bar_spread is not None else self.spread_points
        bid = close
        ask = close + sp
        return bid, ask


def min_sl_points_floor(risk: Any, cost: CostModel) -> float:
    """Return the absolute minimum structural stop distance in price points.

    The floor is the larger of ``risk.min_sl_points`` and
    ``risk.min_sl_cost_mult`` round-trip costs, where a round-trip cost is
    ``spread_points + 2 * slippage_points``. A structural stop closer than the
    floor is filtered, so a farther stop is used or no trade is taken.

    Args:
        risk: Mapping-like ``risk`` config block.
        cost: Cost model of the run that will build the trade.

    Returns:
        Floor in price points; ``0.0`` when both keys are off.

    Raises:
        ValueError: If ``min_sl_cost_mult`` is negative or non-finite.
    """
    multiplier = float(risk.get("min_sl_cost_mult", 0.0))
    if not isfinite(multiplier) or multiplier < 0.0:
        raise ValueError("risk.min_sl_cost_mult must be finite and non-negative")
    round_trip_cost = cost.spread_points + 2.0 * cost.slippage_points
    return float(max(float(risk.get("min_sl_points", 0.0)), multiplier * round_trip_cost))


COST_US100 = CostModel(spread_points=0.6)
COST_US500 = CostModel(spread_points=1.53)


class TradingCostModel:
    """Model for computing trading costs with spread and slippage.

    This class provides explicit cost calculation for trading, including
    spread, slippage, and per-trade costs. It integrates with the sweep
    reward system.
    """

    def __init__(self, spread: float = 1.5, slippage_frac: float = 0.1):
        """Store the spread and the slippage fraction.

        Args:
            spread (float): Base spread in price units (default: 1.5)
            slippage_frac (float): Slippage as fraction of spread (default: 0.1 = 10%)
        """
        self.spread = spread
        self.slippage_frac = slippage_frac

    def compute_cost(self, position_size: float, price: float) -> float:
        """Compute cost for a trade.

        Args:
            position_size (float): Size of the position (in lots or contracts)
            price (float): Current price

        Returns:
            float: ``abs(position_size) * spread * (1 + slippage_frac)``, or 0.0
            for a zero position. ``price`` does not enter the result.
        """
        if position_size == 0:
            return 0.0

        cost = self.spread + (self.spread * self.slippage_frac)
        return cost * abs(position_size)

    def compute_spread(self) -> float:
        """Return the total effective spread including slippage.

        Returns:
            ``spread * (1 + slippage_frac)`` in price units.
        """
        return self.spread * (1 + self.slippage_frac)
