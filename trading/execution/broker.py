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
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import isfinite
from typing import Literal

from trading.account import AccountState

from .costs import CostModel
from .futures_profile import FuturesExecutionProfile

Direction = Literal[-1, 0, 1]
Quote = tuple[float, float]


def _allocate_contract_fee_cents(
    remaining_fee_cents: int,
    contracts_to_close: int,
    contracts_remaining: int,
    fee_cents_per_contract: int,
    *,
    full_close: bool,
) -> int:
    """Allocate exact per-contract cents, giving any remainder to the final close.

    Args:
        remaining_fee_cents: Unallocated entry-side fee still held by the position.
        contracts_to_close: Contracts included in this partial or final close.
        contracts_remaining: Contracts held immediately before this close.
        fee_cents_per_contract: Exact policy fee assigned to each closed contract.
        full_close: Whether this close releases the entire remaining fee balance.

    Returns:
        Fee cents assigned to this close.
    """
    if full_close:
        return remaining_fee_cents
    if (
        type(contracts_to_close) is not int
        or type(contracts_remaining) is not int
        or type(fee_cents_per_contract) is not int
        or contracts_to_close <= 0
        or contracts_remaining <= 0
        or contracts_to_close > contracts_remaining
        or fee_cents_per_contract < 0
    ):
        raise ValueError("futures close quantity is outside the remaining position")
    allocation = contracts_to_close * fee_cents_per_contract
    if allocation > remaining_fee_cents:
        raise ValueError("futures close fee exceeds the remaining fee reservation")
    return allocation


def _validate_futures_fill_levels(
    fill_levels: tuple[tuple[int, int], ...],
    contracts: int,
    direction: int,
    top_bid_ticks: int,
    top_ask_ticks: int,
) -> None:
    """Require exact, price-priority fills that conserve the opened quantity.

    Args:
        fill_levels: Ordered ``(price_ticks, contracts)`` execution levels.
        contracts: Total exact contract count opened by the broker.
        direction: Long ``1`` or short ``-1`` execution direction.
        top_bid_ticks: Exact top bid ticks for sell-side executions.
        top_ask_ticks: Exact top ask ticks for buy-side executions.

    Raises:
        ValueError: If levels are missing, malformed, do not conserve quantity,
            or violate executable price priority.
    """
    if not isinstance(fill_levels, tuple) or not fill_levels:
        raise ValueError("futures entry requires exact fill levels")
    if any(
        not isinstance(level, tuple)
        or len(level) != 2
        or type(level[0]) is not int
        or type(level[1]) is not int
        or level[1] <= 0
        for level in fill_levels
    ):
        raise ValueError("futures fill levels require exact tick and contract integers")
    if sum(quantity for _, quantity in fill_levels) != contracts:
        raise ValueError("futures fill levels do not conserve the filled contract count")
    prices = tuple(price for price, _ in fill_levels)
    if len(set(prices)) != len(prices):
        raise ValueError("futures fill levels cannot repeat a price")
    expected_top = top_ask_ticks if direction == 1 else top_bid_ticks
    if prices[0] != expected_top:
        raise ValueError("futures fill levels do not start at the executable top of book")
    if direction == 1 and prices != tuple(sorted(prices)):
        raise ValueError("futures buy fills must use ascending ask prices")
    if direction == -1 and prices != tuple(sorted(prices, reverse=True)):
        raise ValueError("futures sell fills must use descending bid prices")


def _weighted_futures_entry_price(
    fill_levels: tuple[tuple[int, int], ...], tick_size: Fraction
) -> float:
    """Return the quantity-weighted entry price as a public float.

    Args:
        fill_levels: Exact entry prices and contract quantities.
        tick_size: Exact instrument price represented by one tick.

    Returns:
        Weighted entry price in instrument price units.
    """
    contracts = sum(quantity for _, quantity in fill_levels)
    ticks = Fraction(sum(price * quantity for price, quantity in fill_levels), contracts)
    return float(ticks * tick_size)


def _consume_futures_entry_basis(
    fill_levels: tuple[tuple[int, int], ...], contracts_to_close: int
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Allocate partial closes against entry fills in deterministic FIFO order.

    Args:
        fill_levels: Remaining entry levels ordered by their original fill time.
        contracts_to_close: Exact contracts to allocate to this exit.

    Returns:
        Closed levels followed by retained levels, both in FIFO order.

    Raises:
        ValueError: If entry basis does not cover the close quantity.
    """
    remaining = contracts_to_close
    closed: list[tuple[int, int]] = []
    retained: list[tuple[int, int]] = []
    for price_ticks, contracts in fill_levels:
        closed_here = min(remaining, contracts)
        if closed_here:
            closed.append((price_ticks, closed_here))
            remaining -= closed_here
        if contracts > closed_here:
            retained.append((price_ticks, contracts - closed_here))
    if remaining:
        raise ValueError("futures entry fill basis does not cover the close quantity")
    return tuple(closed), tuple(retained)


def _futures_pnl_cents(
    fill_levels: tuple[tuple[int, int], ...],
    exit_ticks: int,
    direction: int,
    tick_size: Fraction,
    multiplier: Fraction,
) -> int:
    """Settle exact futures fill-level PnL in whole cents.

    Args:
        fill_levels: Entry tick prices and exact contract quantities.
        exit_ticks: Exact exit price in instrument ticks.
        direction: Long ``1`` or short ``-1`` position direction.
        tick_size: Exact price represented by one instrument tick.
        multiplier: Exact contract dollar value per full price point.

    Returns:
        Realized PnL in integer cents.

    Raises:
        ValueError: If exact PnL is not an integral number of cents.
    """
    tick_contracts = sum(
        (exit_ticks - entry_ticks) * contracts * direction for entry_ticks, contracts in fill_levels
    )
    pnl_cents = Fraction(tick_contracts) * tick_size * multiplier * 100
    if pnl_cents.denominator != 1:
        raise ValueError("futures fill-level PnL does not settle to integral cents")
    return pnl_cents.numerator


def _futures_realized_pnl_cents(
    entry_levels: tuple[tuple[int, int], ...],
    exit_levels: tuple[tuple[int, int], ...],
    direction: int,
    tick_size: Fraction,
    multiplier: Fraction,
) -> int:
    """Settle FIFO entry contracts against each exact exit-book level.

    Args:
        entry_levels: FIFO entry ticks and quantities for the closed contracts.
        exit_levels: Price-priority exit ticks and quantities from the finite book.
        direction: Long ``1`` or short ``-1`` position direction.
        tick_size: Exact price represented by one instrument tick.
        multiplier: Exact contract dollar value per full price point.

    Returns:
        Exact realized P&L in whole cents.

    Raises:
        ValueError: If entry and exit quantities do not match or P&L is not
            an integral number of cents.
    """
    if sum(quantity for _, quantity in entry_levels) != sum(
        quantity for _, quantity in exit_levels
    ):
        raise ValueError("futures entry and exit fills do not conserve closed contracts")
    entry_index = 0
    exit_index = 0
    entry_remaining = entry_levels[0][1]
    exit_remaining = exit_levels[0][1]
    realized_cents = 0
    while entry_index < len(entry_levels) and exit_index < len(exit_levels):
        contracts = min(entry_remaining, exit_remaining)
        entry_ticks = entry_levels[entry_index][0]
        exit_ticks = exit_levels[exit_index][0]
        realized_cents += _futures_pnl_cents(
            ((entry_ticks, contracts),), exit_ticks, direction, tick_size, multiplier
        )
        entry_remaining -= contracts
        exit_remaining -= contracts
        if entry_remaining == 0:
            entry_index += 1
            if entry_index < len(entry_levels):
                entry_remaining = entry_levels[entry_index][1]
        if exit_remaining == 0:
            exit_index += 1
            if exit_index < len(exit_levels):
                exit_remaining = exit_levels[exit_index][1]
    return realized_cents


def _futures_price_ticks(price: float, tick_size: Fraction) -> int:
    """Convert a public quote price back to its exact instrument tick.

    Args:
        price: Public floating-point price that must lie on the tick grid.
        tick_size: Exact price represented by one instrument tick.

    Returns:
        Exact integer tick price.

    Raises:
        ValueError: If the price is not aligned to the instrument tick.
    """
    ticks = Fraction(Decimal(str(price))) / tick_size
    if ticks.denominator != 1:
        raise ValueError("futures execution price is not aligned to the instrument tick")
    return ticks.numerator


def validate_execution_asset_class(
    asset_class: str,
    *,
    futures_execution_profile: FuturesExecutionProfile | None = None,
) -> str:
    """Reject asset classes that lack a complete execution profile.

    The legacy broker models non-futures CFDs. Futures require a validated
    execution profile with exact contract units, effective fee and margin
    schedules, latency, depth, impact and stale-data policies; the account
    risk policy alone does not provide those execution semantics.

    Args:
        asset_class: Configured asset class.
        futures_execution_profile: Validated futures profile required for futures execution.

    Returns:
        The supported non-futures asset class.

    Raises:
        ValueError: If the value is invalid or no compatible execution profile
            is available for the requested asset class.
    """
    if not isinstance(asset_class, str) or not asset_class.strip():
        raise ValueError("data.asset_class must be a non-empty string")
    if asset_class == "non_futures":
        if futures_execution_profile is not None:
            raise ValueError("a futures execution profile cannot be used for non-futures")
        return asset_class
    if asset_class == "futures":
        if not isinstance(futures_execution_profile, FuturesExecutionProfile):
            raise ValueError(
                "futures runs require a validated execution profile with exact contract units, "
                "effective fee and margin schedules, latency, depth, impact, and stale-data policy"
            )
        return asset_class
    raise ValueError(f"unsupported data.asset_class: {asset_class!r}")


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
        futures_entry_fill_ticks: Remaining futures entry contracts and their exact
            FIFO price ticks, preserved for integer PnL through partial closes.
        futures_closed_entry_fill_ticks_last: FIFO entry levels allocated to the
            most recent futures close.
        futures_exit_fill_ticks_last: Exact price-priority exit levels consumed by
            the most recent futures close.
        futures_gross_pnl_cents_last: Exact gross realized P&L for that close.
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
    #: Exact contracts still open; reduced by each accepted futures close.
    futures_contracts: int = 0
    #: Original exact contract quantity at entry; stable across partial closes.
    futures_initial_contracts: int = 0
    futures_contracts_last_fill: int = 0
    futures_entry_fill_ticks: tuple[tuple[int, int], ...] = ()
    #: Exact entry and exit levels paired for the most recent futures close.
    futures_closed_entry_fill_ticks_last: tuple[tuple[int, int], ...] = ()
    futures_exit_fill_ticks_last: tuple[tuple[int, int], ...] = ()
    futures_gross_pnl_cents_last: int = 0
    futures_round_trip_fee_cents_per_contract: int = 0
    futures_entry_fee_cents_total: int = 0
    futures_entry_fee_cents_remaining: int = 0
    futures_exit_fee_cents_total: int = 0
    futures_exit_fee_cents_remaining: int = 0
    futures_entry_fee_cents_last_fill: int = 0
    futures_exit_fee_cents_last_fill: int = 0


@dataclass
class Broker:
    """Simple broker model used by the simulation execution layer.

    Attributes:
        leverage: Account leverage; not read by this class's margin calculation.
        margin_pct: Required margin fraction of notional (0.02 is 2%).
        contract_size: Units represented by one lot (multiplier per lot).
        asset_class: Asset class; the legacy broker only accepts ``non_futures``.
        cost_model: Fill-price and commission model; a default ``CostModel`` is
            created when ``None``.
    """

    leverage: int = 50
    margin_pct: float = 0.02
    contract_size: float = 1.0
    cost_model: CostModel = None  # type: ignore[assignment]
    asset_class: str = "non_futures"
    futures_execution_profile: FuturesExecutionProfile | None = None

    def __post_init__(self) -> None:
        """Validate ``contract_size`` and create the default cost model if unset.

        Raises:
            ValueError: If ``asset_class`` has no validated execution profile, or
                ``contract_size`` is a bool, non-numeric, non-finite, or not positive.
        """
        validate_execution_asset_class(
            self.asset_class, futures_execution_profile=self.futures_execution_profile
        )
        if (
            isinstance(self.contract_size, bool)
            or not isinstance(self.contract_size, (int, float))
            or not isfinite(self.contract_size)
            or self.contract_size <= 0.0
        ):
            raise ValueError("contract_size must be finite and positive")
        if self.cost_model is None:
            self.cost_model = CostModel()
        if self.futures_execution_profile is not None:
            configured_multiplier = Fraction(Decimal(str(self.contract_size))) * Fraction(
                Decimal(str(self.cost_model.point_value))
            )
            if configured_multiplier != self.futures_execution_profile.multiplier_per_lot:
                raise ValueError(
                    "broker per-lot multiplier differs from the futures instrument and lot profile"
                )

    def required_margin(self, price: float, lots: float) -> float:
        """Calculate margin required to open the requested position.

        Args:
            price: Current instrument price.
            lots: Absolute number of lots requested.

        Returns:
            Required margin in account currency.
        """
        if self.asset_class == "futures":
            raise ValueError("futures margin requires the exact mapped contract count")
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
        if self.asset_class == "futures":
            raise ValueError("futures opens require exact contract and tick inputs")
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

    def open_futures_position(
        self,
        acc: AccountState,
        direction: int,
        *,
        lots: str,
        contracts: int,
        decision_time_ns: int,
        fill_time_ns: int,
        available_contracts: int,
        fill_bid_ticks: int,
        fill_ask_ticks: int,
        fill_levels: tuple[tuple[int, int], ...],
    ) -> Position | None:
        """Open using exact filled contracts and charge their policy fee.

        Args:
            acc: Account state to update when the position opens.
            direction: Trade direction, either long (1) or short (-1).
            lots: Exact decimal lot quantity supplied as a string.
            contracts: Integer contracts filled. Under ``partial_ioc`` this may
                be smaller than the exact quantity represented by ``lots``.
            decision_time_ns: UTC nanoseconds when the order was decided.
            fill_time_ns: UTC nanoseconds when the fill occurred.
            available_contracts: Contracts available at the fill quote.
            fill_bid_ticks: Exact bid price in instrument ticks.
            fill_ask_ticks: Exact ask price in instrument ticks.
            fill_levels: Exact ``(price_ticks, contracts)`` pairs consumed in priority order.

        Returns:
            The opened position, or ``None`` when quantity or available depth is insufficient.
        """
        profile = self.futures_execution_profile
        if self.asset_class != "futures" or profile is None:
            raise ValueError("open_futures_position requires a validated futures profile")
        if not isinstance(lots, str):
            raise TypeError("futures lots must be an exact decimal string")
        try:
            lot_value = Decimal(lots)
        except InvalidOperation as exc:
            raise ValueError("futures lots must be an exact finite decimal value") from exc
        if (
            direction not in (1, -1)
            or not lot_value.is_finite()
            or lot_value <= 0
            or type(contracts) is not int
            or contracts <= 0
            or type(available_contracts) is not int
            or available_contracts <= 0
            or type(fill_time_ns) is not int
            or fill_time_ns < decision_time_ns
            or type(fill_bid_ticks) is not int
            or type(fill_ask_ticks) is not int
        ):
            return None
        if available_contracts < contracts:
            return None
        _validate_futures_fill_levels(
            fill_levels, contracts, direction, fill_bid_ticks, fill_ask_ticks
        )
        mapped_contracts = Fraction(lot_value) * Fraction(
            profile.mapping.contracts_per_lot_num, profile.mapping.contracts_per_lot_den
        )
        if mapped_contracts.denominator != 1 or contracts > mapped_contracts.numerator:
            raise ValueError("filled futures contracts exceed the exact mapped order quantity")
        if (
            profile.partial_fill_policy == "fill_or_kill"
            and contracts != mapped_contracts.numerator
        ):
            raise ValueError("fill_or_kill futures orders require the full mapped quantity")
        if not profile.policy.is_effective_at(decision_time_ns):
            raise ValueError("futures policy is not effective at the order decision")
        if (
            not profile.mapping.effective_from_ns
            <= decision_time_ns
            < profile.mapping.effective_until_ns
        ):
            raise ValueError("futures lot mapping is not effective at the order decision")
        if not profile.policy.is_effective_at(fill_time_ns):
            raise ValueError("futures policy is not effective at the fill time")
        if (
            not profile.mapping.effective_from_ns
            <= fill_time_ns
            < profile.mapping.effective_until_ns
        ):
            raise ValueError("futures lot mapping is not effective at the fill time")
        bid = float(Fraction(fill_bid_ticks) * profile.instrument.tick_size)
        ask = float(Fraction(fill_ask_ticks) * profile.instrument.tick_size)
        bid, ask = _validate_quote((bid, ask))
        fill = _weighted_futures_entry_price(fill_levels, profile.instrument.tick_size)
        margin = contracts * profile.policy.margin_per_contract_cents / 100.0
        if acc.equity < margin:
            return None
        round_trip_fee_cents = profile.policy.round_trip_fee_per_contract_cents
        entry_fee_cents_per_contract = round_trip_fee_cents // 2
        exit_fee_cents_per_contract = round_trip_fee_cents - entry_fee_cents_per_contract
        entry_fee_cents = contracts * entry_fee_cents_per_contract
        exit_fee_cents = contracts * exit_fee_cents_per_contract
        balance = acc.balance - entry_fee_cents / 100.0
        if not isfinite(balance):
            raise ValueError("account balance must remain finite")
        acc.balance = balance
        filled_lots = Fraction(contracts, 1) / Fraction(
            profile.mapping.contracts_per_lot_num, profile.mapping.contracts_per_lot_den
        )
        lot_size = float(filled_lots)
        return Position(
            direction=direction,
            size=lot_size,
            entry_price=fill,
            margin_used=margin,
            mark_price=fill,
            initial_size=lot_size,
            futures_contracts=contracts,
            futures_initial_contracts=contracts,
            futures_entry_fill_ticks=fill_levels,
            futures_round_trip_fee_cents_per_contract=round_trip_fee_cents,
            futures_entry_fee_cents_total=entry_fee_cents,
            futures_entry_fee_cents_remaining=entry_fee_cents,
            futures_exit_fee_cents_total=exit_fee_cents,
            futures_exit_fee_cents_remaining=exit_fee_cents,
        )

    def close_position(
        self,
        acc: AccountState,
        position: Position,
        quote: Quote,
        size: float | None = None,
        *,
        contracts: int | None = None,
        exit_fill_levels: tuple[tuple[int, int], ...] | None = None,
    ) -> tuple[float, float]:
        """Close an open position (or part of it) and return (pnl, fill_price).

        Long closes sell into bid depth; short closes buy from ask depth.
        Commission is deducted from P&L before booking to the account.
        Mutates ``acc`` (realised P&L booked) and ``position`` (``size`` and
        ``margin_used`` reduced; a remainder is re-marked). A remaining size of
        ``1e-9`` or less is zeroed.

        Args:
            acc: Account that books the realised P&L.
            position: Position to close; reduced in place.
            quote: ``(bid, ask)`` prices for the fill.
            size: Lots to close; ``None`` closes everything, and a larger value
                is clamped to the remaining size. For futures, the requested lots
                must map to an integer number of contracts.
            contracts: Exact futures contract count to close. Use this when the
                mapping cannot represent one contract as a finite decimal lot size.
            exit_fill_levels: Exact price-priority futures exit fills from one
                finite-depth book, represented as ``(price_ticks, contracts)``.
                Required for futures so realized P&L uses the actual levels.

        Returns:
            ``(realised_pnl, fill_price)``, with P&L net of commission. Futures
            return the volume-weighted price of the exact exit fill levels.

        Raises:
            ValueError: If the position has no remaining quantity, ``size`` is
                non-finite or not positive, an exact futures contract close is
                unavailable, or ``quote`` is invalid.
        """
        if not isfinite(position.size) or position.size <= 0.0:
            raise ValueError("Cannot close a position with no remaining quantity")
        if size is not None and (not isfinite(float(size)) or float(size) <= 0.0):
            raise ValueError("Requested close quantity must be finite and positive")
        if contracts is not None and size is not None:
            raise ValueError("provide either futures contracts or lot size, not both")
        bid, ask = _validate_quote(quote)
        fill = self.cost_model.fill_price(bid, ask, -position.direction)
        pnl_quantity: int | float
        remaining_pnl_quantity: int | float
        remaining_fill_levels: tuple[tuple[int, int], ...] = ()
        futures_exit_levels: tuple[tuple[int, int], ...] = ()
        if self.asset_class == "futures":
            profile = self.futures_execution_profile
            if profile is None or position.futures_contracts <= 0:
                raise ValueError("futures close is missing exact position fee state")
            if (
                not position.futures_entry_fill_ticks
                or sum(quantity for _, quantity in position.futures_entry_fill_ticks)
                != position.futures_contracts
                or position.entry_price
                != _weighted_futures_entry_price(
                    position.futures_entry_fill_ticks, profile.instrument.tick_size
                )
            ):
                raise ValueError("futures position entry basis differs from its exact fills")
            contracts_per_lot = Fraction(
                profile.mapping.contracts_per_lot_num,
                profile.mapping.contracts_per_lot_den,
            )
            expected_size = float(Fraction(position.futures_contracts, 1) / contracts_per_lot)
            if position.size != expected_size:
                raise ValueError("futures position size differs from its exact contract count")
            if position.futures_round_trip_fee_cents_per_contract != (
                profile.policy.round_trip_fee_per_contract_cents
            ):
                raise ValueError("futures position fee differs from its execution policy")
            entry_fee_per_contract = position.futures_round_trip_fee_cents_per_contract // 2
            exit_fee_per_contract = (
                position.futures_round_trip_fee_cents_per_contract - entry_fee_per_contract
            )
            if (
                position.futures_entry_fee_cents_remaining
                != position.futures_contracts * entry_fee_per_contract
                or position.futures_exit_fee_cents_remaining
                != position.futures_contracts * exit_fee_per_contract
            ):
                raise ValueError("futures position fee remainder differs from its contract count")
            close_contracts = self.requested_futures_close_contracts(
                position, size=size, contracts=contracts
            )
            if exit_fill_levels is None:
                raise ValueError("futures close requires exact finite-depth exit fill levels")
            futures_exit_levels = exit_fill_levels
            bid_ticks = _futures_price_ticks(bid, profile.instrument.tick_size)
            ask_ticks = _futures_price_ticks(ask, profile.instrument.tick_size)
            _validate_futures_fill_levels(
                futures_exit_levels,
                close_contracts,
                -position.direction,
                bid_ticks,
                ask_ticks,
            )
            fill = _weighted_futures_entry_price(futures_exit_levels, profile.instrument.tick_size)
            close_size_fraction = Fraction(close_contracts, 1) / contracts_per_lot
            close_size = float(close_size_fraction)
            remaining_contracts = position.futures_contracts - close_contracts
            remaining_size = float(Fraction(remaining_contracts, 1) / contracts_per_lot)
            full_close = remaining_contracts == 0
            entry_fee_cents = _allocate_contract_fee_cents(
                position.futures_entry_fee_cents_remaining,
                close_contracts,
                position.futures_contracts,
                entry_fee_per_contract,
                full_close=full_close,
            )
            exit_fee_cents = _allocate_contract_fee_cents(
                position.futures_exit_fee_cents_remaining,
                close_contracts,
                position.futures_contracts,
                exit_fee_per_contract,
                full_close=full_close,
            )
            closed_fill_levels, remaining_fill_levels = _consume_futures_entry_basis(
                position.futures_entry_fill_ticks, close_contracts
            )
            gross_pnl_cents = _futures_realized_pnl_cents(
                closed_fill_levels,
                futures_exit_levels,
                position.direction,
                profile.instrument.tick_size,
                profile.instrument.multiplier,
            )
            pnl = (gross_pnl_cents - exit_fee_cents) / 100.0
            pnl_quantity = close_contracts
            remaining_pnl_quantity = remaining_contracts
            point_multiplier = float(profile.instrument.multiplier)
            if not full_close:
                exit_mark = bid if position.direction > 0 else ask
                remaining_mark_ticks = _futures_price_ticks(exit_mark, profile.instrument.tick_size)
                remaining_open_pnl = (
                    _futures_pnl_cents(
                        remaining_fill_levels,
                        remaining_mark_ticks,
                        position.direction,
                        profile.instrument.tick_size,
                        profile.instrument.multiplier,
                    )
                    / 100.0
                )
        else:
            if contracts is not None:
                raise ValueError("contract-count close is only supported for futures")
            if exit_fill_levels is not None:
                raise ValueError("finite-depth exit fill levels are only supported for futures")
            close_size = position.size if size is None else min(float(size), position.size)
            remaining_size = position.size - close_size
            full_close = remaining_size <= 1e-9
            entry_fee_cents = 0
            exit_fee_cents = 0
            cost = self.cost_model.total_cost(close_size)
            pnl_quantity = close_size
            remaining_pnl_quantity = remaining_size
            point_multiplier = self.contract_size * self.cost_model.point_value
            pnl = (
                fill - position.entry_price
            ) * position.direction * pnl_quantity * point_multiplier - cost
        if full_close:
            acc.close_trade(pnl)
            position.size = 0.0
            position.margin_used = 0.0
            if self.asset_class == "futures":
                position.futures_contracts = 0
        else:
            exit_mark = bid if position.direction > 0 else ask
            if self.asset_class != "futures":
                remaining_open_pnl = (
                    (exit_mark - position.entry_price)
                    * position.direction
                    * remaining_pnl_quantity
                    * point_multiplier
                )
            elif self.futures_execution_profile is None:
                raise ValueError("futures close is missing its execution profile")
            acc.close_partial(pnl, remaining_open_pnl)
            position.size = remaining_size
            position.mark_price = exit_mark
            if self.asset_class != "futures":
                position.margin_used = self.required_margin(position.entry_price, position.size)
            else:
                profile = self.futures_execution_profile
                if profile is None:
                    raise ValueError("futures close is missing its execution profile")
                position.futures_entry_fill_ticks = remaining_fill_levels
                position.entry_price = _weighted_futures_entry_price(
                    remaining_fill_levels, profile.instrument.tick_size
                )
        if self.asset_class == "futures":
            position.futures_closed_entry_fill_ticks_last = closed_fill_levels
            position.futures_exit_fill_ticks_last = futures_exit_levels
            position.futures_gross_pnl_cents_last = gross_pnl_cents
            position.futures_entry_fee_cents_remaining -= entry_fee_cents
            position.futures_exit_fee_cents_remaining -= exit_fee_cents
            position.futures_entry_fee_cents_last_fill = entry_fee_cents
            position.futures_exit_fee_cents_last_fill = exit_fee_cents
            position.futures_contracts_last_fill = close_contracts
            if not full_close:
                position.futures_contracts -= close_contracts
            else:
                position.futures_entry_fill_ticks = ()
        return pnl, fill

    def requested_futures_close_contracts(
        self,
        position: Position,
        *,
        size: float | None = None,
        contracts: int | None = None,
    ) -> int:
        """Resolve a requested futures close to an exact bounded contract count.

        The simulator uses this before sweeping its finite exit book so the
        sweep quantity and the later broker mutation share one contract rule.

        Args:
            position: Exact open futures position to close.
            size: Optional lot quantity requested by a target or other caller.
            contracts: Optional exact contract quantity.

        Returns:
            Requested close contracts clamped to the remaining position.

        Raises:
            ValueError: If inputs are invalid or cannot map to whole contracts.
        """
        profile = self.futures_execution_profile
        if self.asset_class != "futures" or profile is None:
            raise ValueError("exact futures close quantity requires a futures execution profile")
        if not isfinite(position.size) or position.size <= 0.0:
            raise ValueError("Cannot close a position with no remaining quantity")
        if size is not None and (not isfinite(float(size)) or float(size) <= 0.0):
            raise ValueError("Requested close quantity must be finite and positive")
        if contracts is not None and size is not None:
            raise ValueError("provide either futures contracts or lot size, not both")
        contracts_per_lot = Fraction(
            profile.mapping.contracts_per_lot_num,
            profile.mapping.contracts_per_lot_den,
        )
        if contracts is None:
            if size is None:
                requested_contracts = position.futures_contracts
            else:
                mapped_contracts = Fraction(Decimal(str(size))) * contracts_per_lot
                if mapped_contracts.denominator != 1:
                    raise ValueError(
                        "futures close quantity must map to an integer number of "
                        "mapped futures contracts"
                    )
                requested_contracts = mapped_contracts.numerator
        else:
            if type(contracts) is not int or contracts <= 0:
                raise ValueError("futures contract close quantity must be a positive integer")
            requested_contracts = contracts
        close_contracts = min(requested_contracts, position.futures_contracts)
        if close_contracts <= 0:
            raise ValueError("futures close quantity is outside the remaining position")
        return close_contracts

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
        if self.asset_class == "futures":
            profile = self.futures_execution_profile
            if (
                profile is None
                or sum(quantity for _, quantity in position.futures_entry_fill_ticks)
                != position.futures_contracts
            ):
                raise ValueError("futures mark is missing exact entry fill basis")
            mark_ticks = _futures_price_ticks(mtm_price, profile.instrument.tick_size)
            unrealised = (
                _futures_pnl_cents(
                    position.futures_entry_fill_ticks,
                    mark_ticks,
                    position.direction,
                    profile.instrument.tick_size,
                    profile.instrument.multiplier,
                )
                / 100.0
            )
        else:
            unrealised = (
                (mtm_price - position.entry_price)
                * position.direction
                * position.size
                * self.contract_size
                * self.cost_model.point_value
            )
        acc.update_equity(unrealised)
        return unrealised
