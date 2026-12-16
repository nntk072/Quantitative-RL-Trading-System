"""Order → fill broker model.

All execution methods accept a ``(bid, ask)`` quote tuple (the ``Quote``
alias) so that fills honour real bid/ask pricing:

* Long open  → fill at ask  (buy order)
* Long close → fill at bid  (sell order)
* Short open → fill at bid  (sell order)
* Short close→ fill at ask  (buy order)

Mark-to-market also uses the close-side price:
* Long MTM   → valued at bid
* Short MTM  → valued at ask
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from trading.account import AccountState

from .costs import CostModel

Direction = Literal[-1, 0, 1]
Quote = tuple[float, float]


def _validate_quote(quote: Quote) -> Quote:
    """Refuse impossible or non-finite executable prices before account mutation.

    Args:
        quote: ``(bid, ask)`` prices.

    Returns:
        The unchanged ``(bid, ask)`` pair.

    Raises:
        ValueError: If either price is non-finite, ``bid <= 0``, or ``ask < bid``
            (a locked quote with ``ask == bid`` is accepted).
    """
    bid, ask = quote
    if not isfinite(bid) or not isfinite(ask) or bid <= 0.0 or ask < bid:
        raise ValueError("Invalid bid/ask quote: prices must be finite, positive and ask >= bid")
    return bid, ask


@dataclass
class Position:
    """Open position state tracked by the broker adapter.

    Identifiers and quantities (``position_id``, ``initial_size``,
    ``filled_size``, ``fill_count``, ``position_net_pnl``) describe the
    original position and its fills; they stay stable as ``size`` shrinks
    through partial target execution.

    Attributes:
        direction: ``+1`` for long, ``-1`` for short.
        size: Remaining open size in lots; always non-negative, zero once closed.
        entry_price: Entry fill price for the open position.
        margin_used: Margin reserved for the remaining size, in account currency.
        mark_price: Last close-side mark (bid for long, ask for short), if marked.
        sl_price: Current stop-loss price level.
        tp_price: Current take-profit price level.
        risk_frac: Fraction of the account risked for sizing.
        rr_ratio: Reward-to-risk ratio used at entry.
    """

    direction: int
    size: float
    entry_price: float
    margin_used: float
    mark_price: float | None = None
    position_id: str = ""
    initial_size: float = 0.0
    filled_size: float = 0.0
    fill_count: int = 0
    position_net_pnl: float = 0.0
    sl_price: float | None = None
    tp_price: float | None = None
    risk_frac: float | None = None
    rr_ratio: float | None = None
    entry_timestamp: object | None = None
    entry_atr: float | None = None
    best_favorable: float = 0.0
    last_progress_favorable: float = 0.0
    stale_counter: int = 0
    mfe: float = 0.0
    mae: float = 0.0
    #: Planned loss at the structural stop in account currency, set at entry.
    planned_risk_usd: float | None = None
    #: Stop level as placed at entry; breakeven compares against it, not ``sl_price``.
    sl_initial_price: float | None = None
    #: True once the stop has been moved to the breakeven level.
    breakeven_done: bool = False
    sl_ref: str = ""
    tp_ref: str = ""
    #: Planned reward-to-risk at entry; empty for an EMA-21 exit, where ``rr_ratio`` is unused.
    planned_rr: float | None = None
    exit_mode: str = ""
    stop_distance: float = 0.0
    sl_buffer: float = 0.0
    manipulation: str = ""
    n_sl: int = 0
    n_tp: int = 0
    entry_sl_ref_price: float | None = None
    entry_last_swing_high: float | None = None
    entry_last_swing_low: float | None = None
    sl_mode: str = "fixed"
    sl_mode_overridden: bool = False
    tp_initial_size: float | None = None
    tp_mode: str = "fixed"
    tp_mode_overridden: bool = False
    tp_breakeven_done: bool = False
    tp_initial_price: float | None = None
    primary_idea: str = ""
    primary_setup_timeframe: str = ""
    trade_setup_candidate_id: int | None = None
    trade_setup_schema_version: str = ""
    trade_setup_decision_time: object | None = None
    origin_decision_id: str = ""
    tp1_price: float | None = None
    tp2_price: float | None = None
    tp3_price: float | None = None
    tp1_ref: str = ""
    tp2_ref: str = ""
    tp3_ref: str = ""
    tp_lot_fractions: tuple[float, ...] = ()
    tp_hit_mask: int = 0
    ema_runner_fraction: float = 0.0
    entry_tp_ref_price: float | None = None
    entry_setup_types: tuple[str, ...] = ()
    entry_origin_bar: int | None = None


@dataclass
class Broker:
    """Simple broker model used by the simulation execution layer.

    Attributes:
        leverage: Account leverage; not read by this class's margin calculation.
        margin_pct: Required margin fraction of notional (0.02 is 2%).
        contract_size: Units represented by one lot (multiplier per lot).
        cost_model: Fill-price and commission model; a default ``CostModel`` is
            created when ``None``.
    """

    leverage: int = 50
    margin_pct: float = 0.02
    contract_size: float = 1.0
    cost_model: CostModel = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Validate ``contract_size`` and create the default cost model if unset.

        Raises:
            ValueError: If ``contract_size`` is a bool, non-numeric, non-finite,
                or not positive.
        """
        if (
            isinstance(self.contract_size, bool)
            or not isinstance(self.contract_size, (int, float))
            or not isfinite(self.contract_size)
            or self.contract_size <= 0.0
        ):
            raise ValueError("contract_size must be finite and positive")
        if self.cost_model is None:
            self.cost_model = CostModel()

    def required_margin(self, price: float, lots: float) -> float:
        """Calculate margin required to open the requested position.

        Args:
            price: Current instrument price.
            lots: Absolute number of lots requested.

        Returns:
            Required margin in account currency.
        """
        return price * lots * self.contract_size * self.margin_pct

    def open_position(
        self,
        acc: AccountState,
        quote: Quote,
        lots: float,
        direction: int,
    ) -> Position | None:
        """Attempt to open a position.

        Long opens fill at ask; short opens fill at bid. Mutates ``acc`` in
        place: the opening cost is deducted from ``acc.balance`` only when a
        position is returned.

        Args:
            acc: Account charged for the opening cost; its equity is compared
                against the required margin.
            quote: ``(bid, ask)`` prices for the fill.
            lots: Requested size in lots; must be finite and positive.
            direction: Signed trade direction: 1 for long and -1 for short.

        Returns:
            The new ``Position``, or ``None`` if ``direction`` is not ``+1`` or
            ``-1`` (engine action codes such as an exit action must never open
            a position), ``lots`` is non-finite or not positive, or equity is
            strictly below the required margin.

        Raises:
            ValueError: If ``quote`` is invalid (see ``_validate_quote``).
        """
        if direction not in (1, -1) or not isfinite(lots) or lots <= 0.0:
            return None
        bid, ask = _validate_quote(quote)
        fill = self.cost_model.fill_price(bid, ask, direction)
        margin = self.required_margin(fill, lots)
        if acc.equity < margin:
            return None
        cost = self.cost_model.total_cost(lots)
        acc.balance -= cost
        return Position(
            direction=direction,
            size=lots,
            entry_price=fill,
            margin_used=margin,
            mark_price=fill,
            initial_size=lots,
        )

    def close_position(
        self,
        acc: AccountState,
        position: Position,
        quote: Quote,
        size: float | None = None,
    ) -> tuple[float, float]:
        """Close an open position (or part of it) and return (pnl, fill_price).

        Long closes fill at bid; short closes fill at ask.
        Commission is deducted from P&L before booking to the account.
        Mutates ``acc`` (realised P&L booked) and ``position`` (``size`` and
        ``margin_used`` reduced; a remainder is re-marked). A remaining size of
        ``1e-9`` or less is zeroed.

        Args:
            acc: Account that books the realised P&L.
            position: Position to close; reduced in place.
            quote: ``(bid, ask)`` prices for the fill.
            size: Lots to close; ``None`` closes everything, and a larger value
                is clamped to the remaining size.

        Returns:
            ``(realised_pnl, fill_price)``, with P&L net of commission.

        Raises:
            ValueError: If the position has no remaining quantity, ``size`` is
                non-finite or not positive, or ``quote`` is invalid.
        """
        if not isfinite(position.size) or position.size <= 0.0:
            raise ValueError("Cannot close a position with no remaining quantity")
        if size is not None and (not isfinite(float(size)) or float(size) <= 0.0):
            raise ValueError("Requested close quantity must be finite and positive")
        bid, ask = _validate_quote(quote)
        fill = self.cost_model.fill_price(bid, ask, -position.direction)
        close_size = position.size if size is None else min(float(size), position.size)
        cost = self.cost_model.total_cost(close_size)
        pnl = (
            (fill - position.entry_price)
            * position.direction
            * close_size
            * self.contract_size
            * self.cost_model.point_value
            - cost
        )
        remaining = position.size - close_size
        if remaining <= 1e-9:
            acc.close_trade(pnl)
            position.size = 0.0
            position.margin_used = 0.0
        else:
            exit_mark = bid if position.direction > 0 else ask
            remaining_open_pnl = (
                (exit_mark - position.entry_price)
                * position.direction
                * remaining
                * self.contract_size
                * self.cost_model.point_value
            )
            acc.close_partial(pnl, remaining_open_pnl)
            position.size = remaining
            position.mark_price = exit_mark
            position.margin_used = self.required_margin(position.entry_price, position.size)
        return pnl, fill

    def mark_to_market(
        self,
        acc: AccountState,
        position: Position,
        quote: Quote,
    ) -> float:
        """Recompute and record unrealised P&L using the close-side price.

        * Long positions are valued at bid (what you'd receive if you sold now).
        * Short positions are valued at ask (what you'd pay to buy back now).

        Mutates ``position.mark_price`` and sets ``acc`` equity from the result.

        Args:
            acc: Account whose equity is updated from the unrealised P&L.
            position: Position to value.
            quote: ``(bid, ask)`` prices.

        Returns:
            Unrealised P&L in account currency.

        Raises:
            ValueError: If ``quote`` is invalid or the resulting equity is not finite.
        """
        bid, ask = _validate_quote(quote)
        mtm_price = bid if position.direction == 1 else ask
        position.mark_price = float(mtm_price)
        unrealised = (
            (mtm_price - position.entry_price)
            * position.direction
            * position.size
            * self.contract_size
            * self.cost_model.point_value
        )
        acc.update_equity(unrealised)
        return unrealised
