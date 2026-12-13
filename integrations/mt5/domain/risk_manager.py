import math
from decimal import Decimal
from typing import Any

import MetaTrader5 as mt5
from loguru import logger

from integrations.mt5.risk_configuration import DEFAULT_MAX_TOTAL_RISK, DEFAULT_RISK_PER_SYMBOL


class RiskManager:
    """Size MT5 positions from stop distance and risk budget, and gate entries on portfolio risk.

    Sizing divides the risk budget by the per-lot stop risk plus a modeled
    execution reserve. Entry checks compare the proposed risk, plus the reserve,
    with per-symbol and aggregate limits. Open positions count at their broker
    stop risk. A position without a usable stop counts as unknown, and any
    unknown position makes the entry check refuse.
    """

    @property
    def supports_training_account_loss_guardrails(self) -> bool:
        """Whether this manager enforces the training daily and max-loss limits.

        The MT5 implementation checks broker-stop risk plus modeled execution
        reserve, but lacks a trusted, restart-safe account/session state for the
        training daily and maximum-loss guardrails.

        Returns:
            ``False`` because this manager lacks restart-safe training account state.
        """
        return False

    @staticmethod
    def _is_boolean_number(value: Any) -> bool:
        """Reject bool values where Python's numeric type hierarchy accepts them.

        Args:
            value: Candidate numeric value.

        Returns:
            Whether the value is a Python or NumPy boolean scalar.
        """
        return isinstance(value, bool) or type(value).__name__ == "bool_"

    def __init__(
        self,
        risk_per_symbol: float = DEFAULT_RISK_PER_SYMBOL,
        max_total_risk: float = DEFAULT_MAX_TOTAL_RISK,
        risk_per_symbol_usd_cap: float | None = None,
        execution_slippage_points: float = 0.0,
        commission_per_lot: float = 0.0,
    ):
        """Store the risk limits and execution-cost model.

        Args:
            risk_per_symbol: Per-symbol risk budget as a fraction of account balance.
                The default ``0.01`` is 1%.
            max_total_risk: Aggregate stop risk plus reserve as a fraction of balance.
                The default ``0.02`` is 2%.
            risk_per_symbol_usd_cap: Optional absolute per-symbol ceiling in account currency.
            execution_slippage_points: Adverse stop-slippage reserve in price points.
            commission_per_lot: Commission in account currency per lot per side.
        """
        self.risk_per_symbol = risk_per_symbol
        self.max_total_risk = max_total_risk
        self.risk_per_symbol_usd_cap = risk_per_symbol_usd_cap
        self.execution_slippage_points = execution_slippage_points
        self.commission_per_lot = commission_per_lot

    def _execution_reserve_per_lot(
        self, symbol_info: Any, *, include_entry_costs: bool = False
    ) -> float:
        """Convert remaining modeled execution costs to account currency.

        New market orders reserve both the unknown entry fill and the future
        protective-stop fill, plus entry and exit commissions. Existing positions
        reserve only the remaining protective-stop slippage and exit commission;
        the entry commission is already reflected in the account balance.

        Args:
            symbol_info: Broker symbol metadata containing tick size and value.
            include_entry_costs: Whether entry slippage and commission remain unpaid.

        Returns:
            Remaining modeled execution costs per lot in account currency.

        Raises:
            ValueError: If the tick size or tick value is not a positive finite number,
                if a cost input is negative or non-finite, or if a cost input is boolean.
        """
        tick_size = float(getattr(symbol_info, "trade_tick_size", 0.0))
        tick_value = float(getattr(symbol_info, "trade_tick_value", 0.0))
        slippage = float(self.execution_slippage_points)
        commission = float(self.commission_per_lot)
        if (
            self._is_boolean_number(getattr(symbol_info, "trade_tick_size", 0.0))
            or self._is_boolean_number(getattr(symbol_info, "trade_tick_value", 0.0))
            or self._is_boolean_number(self.execution_slippage_points)
            or self._is_boolean_number(self.commission_per_lot)
            or not all(
                math.isfinite(value) for value in (tick_size, tick_value, slippage, commission)
            )
            or tick_size <= 0.0
            or tick_value <= 0.0
            or slippage < 0.0
            or commission < 0.0
        ):
            raise ValueError("invalid execution-cost or symbol tick data")
        remaining_fills = 2.0 if include_entry_costs else 1.0
        per_fill_reserve = slippage / tick_size * tick_value + commission
        return remaining_fills * per_fill_reserve

    def _position_execution_reserve(self, position: Any) -> float | None:
        """Estimate stop-slippage and exit-fee reserves for an open position.

        Args:
            position: Broker position with symbol and volume fields.

        Returns:
            Remaining execution reserve in account currency, or ``None`` if unavailable.
        """
        symbol = self._position_value(position, "symbol")
        volume = self._position_value(position, "volume")
        if not symbol or volume is None or self._is_boolean_number(volume):
            return None
        info = mt5.symbol_info(str(symbol))
        if info is None:
            return None
        try:
            lots = float(volume)
            reserve = self._execution_reserve_per_lot(info) * lots
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return None
        if not math.isfinite(lots) or lots <= 0.0 or not math.isfinite(reserve) or reserve < 0.0:
            return None
        return reserve

    def get_account_balance(self) -> float:
        """Read the account balance from the terminal.

        Returns:
            Balance in account currency. ``0.0`` when the account info is missing,
            non-numeric, or the call raises. Callers treat zero as unavailable.
        """
        try:
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("Failed to get account info")
                return 0.0
            balance = account_info.balance
            if self._is_boolean_number(balance):
                logger.error("Account balance is not numeric account data")
                return 0.0
            return float(balance)
        except Exception as e:
            logger.error(f"Error getting account balance: {e}")
            return 0.0

    def get_account_equity(self) -> float:
        """Read the account equity (balance plus floating P/L) from the terminal.

        Returns:
            Equity in account currency. ``0.0`` when the account info is missing,
            non-numeric, or the call raises.
        """
        try:
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("Failed to get account info")
                return 0.0
            equity = account_info.equity
            if self._is_boolean_number(equity):
                logger.error("Account equity is not numeric account data")
                return 0.0
            return float(equity)
        except Exception as e:
            logger.error(f"Error getting account equity: {e}")
            return 0.0

    @staticmethod
    def _position_value(position: Any, name: str, default: Any = None) -> Any:
        """Read a field from a position given as a dict, a named tuple, or an object.

        Args:
            position: Position record to read from.
            name: Field name, such as ``symbol``, ``volume``, or ``sl``.
            default: Value returned when the field is missing.

        Returns:
            The field value, or ``default``.
        """
        if isinstance(position, dict):
            return position.get(name, default)
        as_dict = getattr(position, "_asdict", None)
        if callable(as_dict):
            return as_dict().get(name, default)
        return getattr(position, name, default)

    @staticmethod
    def _symbol_risk_units(symbol_info: Any, stop_loss_pips: float) -> tuple[float, float, float]:
        """Convert the configured stop distance into a price distance and tick units.

        One pip is ``10`` ticks for symbols with 3 or 5 digits and one tick
        otherwise. The price distance is ``stop_loss_pips * tick_size * pip_ticks``.
        Every caller that sizes, checks, or places a stop must use this conversion
        so the broker stop matches the sized risk.

        Args:
            symbol_info: Broker symbol metadata with ``trade_tick_size``,
                ``trade_tick_value``, and ``digits``.
            stop_loss_pips: Stop distance in pips. Must be positive.

        Returns:
            Tuple of (price_distance, tick_size, tick_value).

        Raises:
            ValueError: If the tick size, tick value, or stop distance is boolean,
                non-finite, or non-positive, if ``digits`` is boolean, or if ``digits``
                is negative.
        """
        tick_size = float(getattr(symbol_info, "trade_tick_size", 0.0))
        tick_value = float(getattr(symbol_info, "trade_tick_value", 0.0))
        digits = int(getattr(symbol_info, "digits", -1))
        pips = float(stop_loss_pips)
        if (
            RiskManager._is_boolean_number(getattr(symbol_info, "trade_tick_size", 0.0))
            or RiskManager._is_boolean_number(getattr(symbol_info, "trade_tick_value", 0.0))
            or RiskManager._is_boolean_number(getattr(symbol_info, "digits", -1))
            or RiskManager._is_boolean_number(stop_loss_pips)
            or not math.isfinite(tick_size)
            or not math.isfinite(tick_value)
            or not math.isfinite(pips)
            or tick_size <= 0.0
            or tick_value <= 0.0
            or pips <= 0.0
            or digits < 0
        ):
            raise ValueError("invalid symbol tick data or stop distance")
        pip_ticks = 10.0 if digits in (3, 5) else 1.0
        return pips * tick_size * pip_ticks, tick_size, tick_value

    @staticmethod
    def _position_stop_risk(position: Any) -> float | None:
        """Estimate an open position's account-currency risk to its broker-side stop.

        The risk is ``|open_price - sl| / tick_size * tick_value * volume``. A missing
        stop or incomplete broker metadata is unknown risk. Callers must fail
        closed instead of substituting floating P/L for stop risk.

        Args:
            position: Position record with ``symbol``, ``volume``, ``price_open``,
                and ``sl`` fields.

        Returns:
            Stop risk in account currency, or ``None`` when it cannot be determined.
        """
        symbol = RiskManager._position_value(position, "symbol")
        volume = RiskManager._position_value(position, "volume")
        open_price = RiskManager._position_value(position, "price_open")
        stop_price = RiskManager._position_value(position, "sl")
        if not symbol or volume is None or open_price is None or stop_price in (None, 0):
            return None
        if any(RiskManager._is_boolean_number(value) for value in (volume, open_price, stop_price)):
            return None
        info = mt5.symbol_info(str(symbol))
        if info is None:
            return None
        try:
            tick_size = float(info.trade_tick_size)
            tick_value = float(info.trade_tick_value)
            size = float(volume)
            distance = abs(float(open_price) - float(stop_price))
            if RiskManager._is_boolean_number(
                info.trade_tick_size
            ) or RiskManager._is_boolean_number(info.trade_tick_value):
                return None
            risk = distance / tick_size * tick_value * size
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return None
        if (
            not all(math.isfinite(value) for value in (tick_size, tick_value, size, distance, risk))
            or tick_size <= 0.0
            or tick_value <= 0.0
            or size <= 0.0
            or distance <= 0.0
            or risk < 0.0
        ):
            return None
        return risk

    def calculate_position_size(
        self,
        symbol: str,
        stop_loss_pips: float,
        risk_amount: float | None = None,
        volatility_multiplier: float = 1.0,
    ) -> float:
        """Size a position in lots so its stop risk plus execution reserve fits the budget.

        The budget is ``risk_amount`` (default: ``risk_per_symbol * balance``),
        capped by ``risk_per_symbol_usd_cap`` when set, then divided by
        ``volatility_multiplier``. The per-lot cost is the stop risk plus the
        entry and exit reserve. The raw size is rounded down to the symbol's
        volume step and clamped to its maximum. Returns ``0.0`` on any validation
        failure, on a missing terminal response, or on an exception. Errors are
        logged, not raised. A raw size below the minimum volume also returns ``0.0``.

        Args:
            symbol: Trading symbol.
            stop_loss_pips: Stop distance in pips. See ``_symbol_risk_units``.
            risk_amount: Account-currency budget. ``None`` uses the default above.
            volatility_multiplier: Divisor for the budget. Values above 1 reduce size.

        Returns:
            Position size in lots, aligned to the symbol's volume step.
        """
        try:
            if (
                self._is_boolean_number(stop_loss_pips)
                or self._is_boolean_number(volatility_multiplier)
                or (risk_amount is not None and self._is_boolean_number(risk_amount))
                or self._is_boolean_number(self.risk_per_symbol)
                or self._is_boolean_number(self.max_total_risk)
            ):
                logger.warning("Boolean value supplied to numeric sizing input for %s", symbol)
                return 0.0
            if (
                not math.isfinite(self.risk_per_symbol)
                or self.risk_per_symbol <= 0.0
                or not math.isfinite(self.max_total_risk)
                or self.max_total_risk <= 0.0
            ):
                logger.warning("Invalid configured risk limits for %s", symbol)
                return 0.0
            if not mt5.symbol_select(symbol, True):
                logger.error(f"Symbol {symbol} not available")
                return 0.0

            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Failed to get symbol info for {symbol}")
                return 0.0

            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                logger.error(f"Failed to get tick for {symbol}")
                return 0.0

            if risk_amount is None:
                balance = self.get_account_balance()
                risk_amount = balance * self.risk_per_symbol
            if self.risk_per_symbol_usd_cap is not None:
                if self._is_boolean_number(self.risk_per_symbol_usd_cap):
                    logger.warning("Invalid absolute per-symbol risk cap for %s", symbol)
                    return 0.0
                cap = float(self.risk_per_symbol_usd_cap)
                if not math.isfinite(cap) or cap <= 0.0:
                    logger.warning("Invalid absolute per-symbol risk cap for %s", symbol)
                    return 0.0
            if (
                risk_amount is None
                or not math.isfinite(float(risk_amount))
                or float(risk_amount) <= 0.0
                or not math.isfinite(float(volatility_multiplier))
                or float(volatility_multiplier) <= 0.0
            ):
                logger.warning(f"Invalid risk amount or volatility multiplier for {symbol}")
                return 0.0

            # Invariant: the stop distance must come from _symbol_risk_units, the same conversion
            # used by calculate_stop_loss_price and check_risk_limits, so sizing matches the stop.
            adjusted_risk = float(risk_amount) / float(volatility_multiplier)
            if self.risk_per_symbol_usd_cap is not None:
                adjusted_risk = min(adjusted_risk, float(self.risk_per_symbol_usd_cap))
            price_diff, tick_size, tick_value = self._symbol_risk_units(symbol_info, stop_loss_pips)

            stop_risk_per_lot = (price_diff / tick_size) * tick_value
            reserve_per_lot = self._execution_reserve_per_lot(symbol_info, include_entry_costs=True)
            risk_per_lot = stop_risk_per_lot + reserve_per_lot
            raw_size = adjusted_risk / risk_per_lot

            volume_min = symbol_info.volume_min
            volume_max = symbol_info.volume_max
            volume_step = symbol_info.volume_step
            if any(
                self._is_boolean_number(value) for value in (volume_min, volume_max, volume_step)
            ):
                logger.warning("Invalid boolean volume metadata for %s", symbol)
                return 0.0
            min_lot = float(volume_min)
            max_lot = float(volume_max)
            lot_step = float(volume_step)
            if (
                not all(math.isfinite(value) for value in (min_lot, max_lot, lot_step, raw_size))
                or min_lot <= 0.0
                or max_lot < min_lot
                or lot_step <= 0.0
                or raw_size < min_lot
            ):
                logger.warning(f"Risk budget cannot support minimum volume for {symbol}")
                return 0.0

            # Warning: round down, never to nearest. Rounding up would let volume quantization
            # push the planned stop risk above the configured cash budget.
            capped_size = min(raw_size, max_lot)
            min_volume = Decimal(str(min_lot))
            volume_step = Decimal(str(lot_step))
            steps = (Decimal(str(capped_size)) - min_volume) // volume_step
            position_size = float(min_volume + steps * volume_step)

            logger.info(
                f"Calculated position size for {symbol}: {position_size} lots "
                f"(risk: ${adjusted_risk:.2f}, SL: {stop_loss_pips} pips, "
                f"volatility_mult: {volatility_multiplier:.2f})"
            )

            return float(position_size)

        except Exception as e:
            logger.error(f"Error calculating position size for {symbol}: {e}")
            return 0.0

    def calculate_stop_loss_price(
        self, symbol: str, position_type: int, stop_loss_pips: float
    ) -> float:
        """Return the broker-side stop price, using the same distance as sizing.

        A BUY stop is the current ask minus the distance. A SELL stop is the
        current bid plus the distance. The price is rounded to the symbol's digits.

        Args:
            symbol: Trading symbol.
            position_type: ``mt5.ORDER_TYPE_BUY`` or ``mt5.ORDER_TYPE_SELL``.
            stop_loss_pips: Stop distance in pips. See ``_symbol_risk_units``.

        Returns:
            Stop price in the symbol's quote currency.

        Raises:
            ValueError: If the symbol is not selectable, the symbol or quote is missing,
                a boolean value appears in the metadata or quote, the order type is
                unsupported, or the resulting stop price is not positive and finite.
        """
        if not mt5.symbol_select(symbol, True):
            raise ValueError(f"Symbol {symbol} not available")
        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if info is None or tick is None:
            raise ValueError(f"Missing symbol or quote data for {symbol}")
        if self._is_boolean_number(position_type) or self._is_boolean_number(info.digits):
            raise ValueError(f"Invalid boolean order or precision metadata for {symbol}")
        distance, _, _ = self._symbol_risk_units(info, stop_loss_pips)
        if position_type == mt5.ORDER_TYPE_BUY:
            raw_entry_price = tick.ask
            if self._is_boolean_number(raw_entry_price):
                raise ValueError(f"Invalid ask quote for {symbol}")
            entry_price = float(raw_entry_price)
            stop_price = entry_price - distance
        elif position_type == mt5.ORDER_TYPE_SELL:
            raw_entry_price = tick.bid
            if self._is_boolean_number(raw_entry_price):
                raise ValueError(f"Invalid bid quote for {symbol}")
            entry_price = float(raw_entry_price)
            stop_price = entry_price + distance
        else:
            raise ValueError(f"Unsupported order type for stop calculation: {position_type}")
        digits = int(info.digits)
        if not math.isfinite(stop_price) or stop_price <= 0.0:
            raise ValueError(f"Invalid stop price for {symbol}: {stop_price}")
        return float(round(stop_price, digits))

    def get_total_exposure(self, symbols: list[str] | None = None) -> dict[str, Any]:
        """Summarize open-position stop risk, execution reserve, and P/L.

        Stop risk and reserve are summed only over positions whose both values
        are known. Each position with an unknown value adds 1 to
        ``risk_unknown_positions`` and is left out of the risk totals. Volume and
        profit are summed over all selected positions.

        A failed ``positions_get``, or any exception while reading the positions,
        returns zeroed totals with ``query_failed`` set to True and
        ``risk_unknown_positions`` set to 1. Callers must treat that as unknown
        risk, not as zero.

        Args:
            symbols: Optional symbol filter. ``None`` or an empty list selects all positions.

        Returns:
            Dictionary with ``total_positions``, ``total_volume``, ``total_profit``,
            ``total_open_risk``, ``total_open_execution_reserve``,
            ``total_open_risk_with_reserve``, ``risk_unknown_positions``,
            ``query_failed``, and ``symbols``. ``symbols`` maps each symbol to its
            ``positions``, ``volume``, ``profit``, ``open_risk``,
            ``execution_reserve``, and ``risk_with_reserve``.

        Raises:
            ValueError: Raised internally when a position's volume or profit is a boolean. The
                method's handler catches it and returns the ``query_failed`` result, so callers do
                not receive this exception.
        """
        try:
            positions = mt5.positions_get()
            if positions is None:
                logger.error("Failed to query open MT5 positions; aggregate risk is unknown")
                return {
                    "total_positions": 0,
                    "total_volume": 0.0,
                    "total_profit": 0.0,
                    "total_open_risk": 0.0,
                    "total_open_execution_reserve": 0.0,
                    "total_open_risk_with_reserve": 0.0,
                    "risk_unknown_positions": 1,
                    "query_failed": True,
                    "symbols": {},
                }
            if len(positions) == 0:
                return {
                    "total_positions": 0,
                    "total_volume": 0.0,
                    "total_profit": 0.0,
                    "total_open_risk": 0.0,
                    "total_open_execution_reserve": 0.0,
                    "total_open_risk_with_reserve": 0.0,
                    "risk_unknown_positions": 0,
                    "query_failed": False,
                    "symbols": {},
                }

            selected = [
                position
                for position in positions
                if not symbols or self._position_value(position, "symbol") in symbols
            ]
            symbol_exposure: dict[str, dict[str, float | int]] = {}
            total_volume = total_profit = total_open_risk = 0.0
            total_open_execution_reserve = 0.0
            unknown = 0
            for position in selected:
                symbol = str(self._position_value(position, "symbol", ""))
                raw_volume = self._position_value(position, "volume", 0.0)
                raw_profit = self._position_value(position, "profit", 0.0)
                if self._is_boolean_number(raw_volume) or self._is_boolean_number(raw_profit):
                    raise ValueError("boolean position volume or PnL metadata")
                volume = float(raw_volume or 0.0)
                profit = float(raw_profit or 0.0)
                position_risk = self._position_stop_risk(position)
                execution_reserve = self._position_execution_reserve(position)
                total_volume += volume
                total_profit += profit
                if position_risk is None or execution_reserve is None:
                    unknown += 1
                else:
                    total_open_risk += position_risk
                    total_open_execution_reserve += execution_reserve
                row = symbol_exposure.setdefault(
                    symbol,
                    {
                        "positions": 0,
                        "volume": 0.0,
                        "profit": 0.0,
                        "open_risk": 0.0,
                        "execution_reserve": 0.0,
                        "risk_with_reserve": 0.0,
                    },
                )
                row["positions"] = int(row["positions"]) + 1
                row["volume"] = float(row["volume"]) + volume
                row["profit"] = float(row["profit"]) + profit
                if position_risk is not None:
                    row["open_risk"] = float(row["open_risk"]) + position_risk
                if execution_reserve is not None:
                    row["execution_reserve"] = float(row["execution_reserve"]) + execution_reserve
                if position_risk is not None and execution_reserve is not None:
                    row["risk_with_reserve"] = (
                        float(row["risk_with_reserve"]) + position_risk + execution_reserve
                    )

            return {
                "total_positions": len(selected),
                "total_volume": total_volume,
                "total_profit": total_profit,
                "total_open_risk": total_open_risk,
                "total_open_execution_reserve": total_open_execution_reserve,
                "total_open_risk_with_reserve": total_open_risk + total_open_execution_reserve,
                "risk_unknown_positions": unknown,
                "query_failed": False,
                "symbols": symbol_exposure,
            }
        except Exception as e:
            logger.error(f"Error getting total exposure: {e}")
            return {
                "total_positions": 0,
                "total_volume": 0.0,
                "total_profit": 0.0,
                "total_open_risk": 0.0,
                "total_open_execution_reserve": 0.0,
                "total_open_risk_with_reserve": 0.0,
                "risk_unknown_positions": 1,
                "query_failed": True,
                "symbols": {},
            }

    def check_risk_limits(
        self, symbol: str, proposed_position_size: float, stop_loss_pips: float
    ) -> tuple[bool, str]:
        """Decide whether a proposed entry fits the per-symbol and aggregate risk limits.

        Checks run in this order, and the first failure decides the result:

        1. Balance is positive and finite. Configured limits and the proposed
           size are valid.
        2. Proposed stop risk plus reserve is at most ``risk_per_symbol`` of
           balance, or at most the USD cap when that is lower.
        3. No open position has unknown stop risk, and the existing risk plus
           the proposed risk is at most ``max_total_risk`` of balance.

        Any exception returns ``(False, message)``. The method never raises.

        Args:
            symbol: Trading symbol.
            proposed_position_size: Proposed volume in lots.
            stop_loss_pips: Stop distance in pips. See ``_symbol_risk_units``.

        Returns:
            Tuple of (is_allowed, reason_message).
        """
        try:
            balance = self.get_account_balance()
            if not math.isfinite(balance) or balance <= 0.0:
                return False, "Account balance is unavailable or nonpositive"
            if (
                self._is_boolean_number(proposed_position_size)
                or self._is_boolean_number(stop_loss_pips)
                or self._is_boolean_number(self.risk_per_symbol)
                or self._is_boolean_number(self.max_total_risk)
            ):
                return False, "Boolean value supplied to numeric risk input"
            if not math.isfinite(proposed_position_size) or proposed_position_size <= 0.0:
                return False, "Proposed position size is unavailable or nonpositive"
            if (
                not math.isfinite(self.risk_per_symbol)
                or self.risk_per_symbol <= 0.0
                or not math.isfinite(self.max_total_risk)
                or self.max_total_risk <= 0.0
            ):
                return False, "Configured per-symbol or aggregate risk limit is invalid"
            if self.risk_per_symbol_usd_cap is not None and (
                self._is_boolean_number(self.risk_per_symbol_usd_cap)
                or not math.isfinite(float(self.risk_per_symbol_usd_cap))
                or float(self.risk_per_symbol_usd_cap) <= 0.0
            ):
                return False, "Configured absolute per-symbol risk cap is invalid"

            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return False, f"Symbol {symbol} not found"

            price_diff, tick_size, tick_value = self._symbol_risk_units(symbol_info, stop_loss_pips)
            position_risk = (price_diff / tick_size) * tick_value * proposed_position_size
            position_reserve = (
                self._execution_reserve_per_lot(symbol_info, include_entry_costs=True)
                * proposed_position_size
            )
            position_risk_with_reserve = position_risk + position_reserve
            position_risk_percent = position_risk_with_reserve / balance
            position_limit_usd = balance * self.risk_per_symbol
            if self.risk_per_symbol_usd_cap is not None:
                position_limit_usd = min(position_limit_usd, float(self.risk_per_symbol_usd_cap))

            if position_risk_with_reserve > position_limit_usd:
                return (
                    False,
                    f"Position risk including execution reserve "
                    f"(${position_risk_with_reserve:.2f}) "
                    f"exceeds per-symbol limit "
                    f"(${position_limit_usd:.2f}; {position_risk_percent:.2%} of balance)",
                )

            exposure = self.get_total_exposure()
            if exposure.get("query_failed") or exposure.get("risk_unknown_positions", 0):
                return False, "Existing position stop risk is unknown; refusing additional exposure"
            new_total_risk = (
                float(exposure["total_open_risk_with_reserve"]) + position_risk_with_reserve
            )
            new_total_risk_percent = new_total_risk / balance

            if new_total_risk_percent > self.max_total_risk:
                return (
                    False,
                    f"Total stop risk plus execution reserve ({new_total_risk_percent:.2%}) "
                    f"would exceed maximum limit ({self.max_total_risk:.2%})",
                )

            return (
                True,
                f"Risk check passed (position risk plus reserve: {position_risk_percent:.2%}, "
                f"total stop risk plus reserve: {new_total_risk_percent:.2%})",
            )

        except Exception as e:
            logger.error(f"Error checking risk limits: {e}")
            return False, f"Error checking risk limits: {e}"

    def get_volatility_multiplier(self, atr_percentage: float, base_atr: float = 1.0) -> float:
        """Return the sizing multiplier for an ATR percentage, clamped to 0.5 through 2.0.

        The raw value is ``base_atr / max(atr_percentage, 0.1)``. A higher ATR gives
        a smaller multiplier, which divides the risk budget and so shrinks the
        position. A zero ``base_atr`` is replaced by 1.0. The 0.1 floor and the
        0.5 and 2.0 clamp bounds are hard-coded and belong in configuration.

        Args:
            atr_percentage: ATR as a percentage of price, in percent units.
            base_atr: Reference ATR percentage. The default ``1.0`` is 1%.

        Returns:
            Multiplier from 0.5 to 2.0. Returns ``0.0`` for boolean, non-numeric,
            non-finite, or negative input, which makes sizing fail closed.
        """
        if self._is_boolean_number(atr_percentage) or self._is_boolean_number(base_atr):
            logger.warning("Boolean ATR input cannot determine a safe position-size multiplier")
            return 0.0
        try:
            atr_value = float(atr_percentage)
            base_value = float(base_atr)
        except (TypeError, ValueError):
            logger.warning("Invalid ATR input cannot determine a safe position-size multiplier")
            return 0.0
        if (
            not math.isfinite(atr_value)
            or not math.isfinite(base_value)
            or atr_value < 0.0
            or base_value < 0.0
        ):
            logger.warning("Nonfinite or negative ATR input cannot size a position")
            return 0.0
        if base_value == 0.0:
            base_value = 1.0

        multiplier = base_value / max(atr_value, 0.1)

        multiplier = max(0.5, min(2.0, multiplier))

        return multiplier
