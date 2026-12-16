import MetaTrader5 as mt5
import pandas as pd
from loguru import logger

from integrations.mt5.adapters import Trader
from integrations.mt5.domain.symbol_rules import (
    filling_type,
    symbol_allows_open,
    volume_matches_symbol,
)


class MT5Trader(Trader):
    """Execution adapter for submitting and managing MetaTrader positions."""

    def open_position(
        self,
        symbol: str,
        volume: float,
        position_type: int,
        comment: str,
        magic_number: int,
        sl: float | None = None,
        tp: float | None = None,
    ) -> object | None:
        """Send a market order, attaching the stop and target when given.

        The order is refused, without calling ``order_send``, when the symbol is
        unknown, the volume violates the live symbol constraints, the symbol does
        not allow an entry of this type with the requested stop and target, or
        no supported fill policy exists. A broker result with retcode 10027
        (AutoTrading disabled) is logged with instructions and also returned as
        ``None``.

        Args:
            symbol: Broker symbol to trade.
            volume: Requested position size in lots.
            position_type: MetaTrader ``ORDER_TYPE_BUY`` or ``ORDER_TYPE_SELL`` code.
            comment: Broker-visible order comment.
            magic_number: Strategy identifier stored with the order.
            sl: Optional stop-loss price.
            tp: Optional take-profit price.

        Returns:
            The ``order_send`` result, which may carry a non-success retcode, or
            ``None`` when the order was refused or AutoTrading is disabled.
        """
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None or not volume_matches_symbol(symbol_info, volume):
            logger.error(
                "Refusing order for {}: volume does not match live symbol constraints", symbol
            )
            return None
        if not symbol_allows_open(symbol_info, position_type, sl=sl, tp=tp):
            logger.error(
                "Refusing order for {}: live symbol trading rules reject this entry", symbol
            )
            return None
        fill_policy = filling_type(symbol_info)
        if fill_policy is None:
            logger.error("Refusing order for {}: no supported market fill policy", symbol)
            return None
        order = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": position_type,
            "magic": magic_number,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": fill_policy,
        }

        if sl is not None:
            order["sl"] = sl
        if tp is not None:
            order["tp"] = tp

        result = mt5.order_send(order)

        if result and result.retcode == 10027:  # AutoTrading disabled error code
            logger.error("AutoTrading is disabled in MetaTrader 5")
            logger.error(
                "Please enable AutoTrading: Tools -> Options -> Expert Advisors -> Allow Automated Trading"
            )
            return None

        return result  # type: ignore[no-any-return]

    def close_positions(
        self,
        robot_name: str,
        symbol: str | None = None,
        position_type: int | None = None,
        *,
        magic_number: int,
    ) -> None:
        """Send a market close for each open position that matches the filters.

        Positions are first filtered to ``magic_number``. Each remaining ticket
        is closed with an opposite-side deal: a short is bought at the ask and a
        long is sold at the bid. A position is skipped and logged when its symbol
        metadata, volume, fill policy, or quote is unavailable. Close results are
        logged by ``_log_close_result``, and the method does not re-query positions.

        ``position_type`` without ``symbol`` matches nothing, so no position is
        closed and nothing is logged. Pass ``symbol`` whenever ``position_type``
        is used.

        Args:
            robot_name: Strategy name that is placed in each close comment.
            symbol: Optional broker symbol filter.
            position_type: Optional MetaTrader position type filter.
            magic_number: Only positions with this magic number are closed.

        Raises:
            ValueError: If open positions are returned without a ``magic`` column,
                so ownership cannot be verified.
        """
        df_open_positions = self.get_all_positions()

        if not df_open_positions.empty:
            if "magic" not in df_open_positions.columns:
                raise ValueError("cannot verify MT5 position ownership without magic metadata")
            df_open_positions = df_open_positions[df_open_positions["magic"] == magic_number]
            if not symbol and position_type is None:
                position_list = df_open_positions["ticket"].unique().tolist()
            elif symbol and position_type is None:
                df_open_positions = df_open_positions[df_open_positions["symbol"] == symbol]
                position_list = df_open_positions["ticket"].unique().tolist()
            else:
                df_open_positions = df_open_positions[
                    (df_open_positions["symbol"] == symbol)
                    & (df_open_positions["type"] == position_type)
                ]
                position_list = df_open_positions["ticket"].unique().tolist()

            for position in position_list:
                df_position = df_open_positions[df_open_positions["ticket"] == position]
                type_position = df_position["type"].item()
                symbol_position = df_position["symbol"].item()
                volume_position = df_position["volume"].item()
                symbol_info = mt5.symbol_info(symbol_position)
                if symbol_info is None or not volume_matches_symbol(
                    symbol_info, float(volume_position)
                ):
                    logger.error(
                        "Cannot close position {}: invalid broker volume metadata", position
                    )
                    continue
                fill_policy = filling_type(symbol_info)
                if fill_policy is None:
                    logger.error("Cannot close position {}: no supported fill policy", position)
                    continue
                tick = mt5.symbol_info_tick(symbol_position)
                if tick is None:
                    logger.error("Cannot close position {}: quote unavailable", position)
                    continue

                if type_position == mt5.ORDER_TYPE_SELL:
                    price_close = tick.ask
                    close_request = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": symbol_position,
                        "volume": volume_position,
                        "type": mt5.ORDER_TYPE_BUY,
                        "position": position,
                        "magic": magic_number,
                        "price": price_close,
                        "comment": f"{robot_name} closed position",
                        "type_filling": fill_policy,
                    }
                    self._log_close_result(position, mt5.order_send(close_request))

                if type_position == mt5.ORDER_TYPE_BUY:
                    price_close = tick.bid
                    close_request = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": symbol_position,
                        "volume": volume_position,
                        "type": mt5.ORDER_TYPE_SELL,
                        "position": position,
                        "magic": magic_number,
                        "price": price_close,
                        "comment": f"{robot_name} closed position",
                        "type_filling": fill_policy,
                    }
                    self._log_close_result(position, mt5.order_send(close_request))

    def get_opened_positions(
        self,
        symbol: str | None = None,
        position_type: int | None = None,
        *,
        magic_number: int | None = None,
    ) -> tuple[int, pd.DataFrame]:
        """Return the number of open positions that match the filters, with their rows.

        Filters apply in this order: ``magic_number``, then ``symbol``, then
        ``position_type``. Each filter is skipped when its argument is ``None``.

        Args:
            symbol: Optional broker symbol filter.
            position_type: Optional MetaTrader position type filter.
            magic_number: Optional strategy ownership filter. When given, the
                positions must carry a ``magic`` column.

        Returns:
            Pair of the count of matching positions and the filtered position frame.
            The count is ``0`` when the terminal reports no positions.

        Raises:
            RuntimeError: If ``positions_get`` raises or returns ``None``.
            ValueError: If ``magic_number`` is given and the positions have no ``magic`` column.
        """
        try:
            opened_positions = mt5.positions_get()
        except Exception as exc:
            raise RuntimeError("MT5 positions_get failed") from exc
        if opened_positions is None:
            last_error = getattr(mt5, "last_error", lambda: "unavailable")()
            raise RuntimeError(f"MT5 positions_get failed: {last_error}")
        df = pd.DataFrame.from_records(position._asdict() for position in opened_positions)
        if df.empty:
            return 0, df
        if magic_number is not None:
            if "magic" not in df.columns:
                raise ValueError("cannot verify MT5 position ownership without magic metadata")
            if "magic" in df.columns:
                df = df[df["magic"] == magic_number]
        if symbol is not None:
            df = df[df["symbol"] == symbol]
        if position_type is not None:
            df = df[df["type"] == position_type]
        return len(df), df

    def get_all_positions(self) -> pd.DataFrame:
        """Return every open position as a frame, or an empty frame when none can be read.

        Any exception, including a failed ``positions_get``, is swallowed and
        returns an empty frame without logging. Callers therefore cannot tell
        "no positions" from "query failed". ``close_positions`` relies on this
        method, so a failed query closes nothing and reports nothing.

        Returns:
            DataFrame with one row per open position and one column per position
            field, or an empty DataFrame.
        """
        try:
            opened_positions = mt5.positions_get()
            df_opened_positions = pd.DataFrame(
                list(opened_positions), columns=opened_positions[0]._asdict().keys()
            )
        except Exception as exc:
            logger.warning("Failed to query MT5 positions in get_all_positions: {}", exc)
            df_opened_positions = pd.DataFrame()
        return df_opened_positions

    def send_to_break_even(self, df: pd.DataFrame, percentage: float) -> None:
        """Move a position's stop-loss to its open price when its trigger condition holds.

        Only the first row for each symbol in ``df`` is considered. The trigger
        depends on the position type:

        - Type ``1`` (SELL) fires when ``current_price <= open_price -
          percentage * (open_price - current_price)``. For ``percentage`` below 1
          this is true whenever the price is at or below the open price, whatever
          the percentage is.
        - Type ``0`` (BUY) fires when ``current_price >= open_price +
          percentage * (tp - open_price)``, which measures progress toward the
          target. With ``tp == 0`` the level is ``open_price * (1 - percentage)``,
          so the trigger fires for almost any price.

        A trigger sends a ``TRADE_ACTION_SLTP`` request with the open price as the
        stop and the existing ``tp`` as the target. The request's ``type`` is the
        opposite of the position's side. Broker results are not checked, and
        nothing is logged.

        Args:
            df: Open-position rows with ``symbol``, ``ticket``, ``price_open``,
                ``tp``, ``type``, and ``price_current`` columns.
            percentage: Fraction of the reference distance that must be covered
                before the stop moves.
        """
        if not df.empty:
            for symbol in df["symbol"].unique().tolist():
                df_symbol = df[df["symbol"] == symbol]
                if not df_symbol.empty:
                    ticket = df_symbol["ticket"].iloc[0]
                    open_price = df_symbol["price_open"].iloc[0]
                    current_tp = df_symbol["tp"].iloc[0]
                    type_position = df_symbol["type"].iloc[0]
                    current_price = df_symbol["price_current"].iloc[0]

                    if type_position == 1 and current_tp > 0 and current_tp < open_price:
                        distance = open_price - current_tp
                        limit_price = open_price - percentage * distance
                        if current_price <= limit_price:
                            modify_order_request = {
                                "action": mt5.TRADE_ACTION_SLTP,
                                "symbol": symbol,
                                "position": ticket.item(),
                                "type": mt5.ORDER_TYPE_BUY,
                                "sl": open_price.item(),
                                "tp": current_tp,
                                "type_time": mt5.ORDER_TIME_GTC,
                                "type_filling": mt5.ORDER_FILLING_IOC,
                            }
                            result = mt5.order_send(modify_order_request)
                            if result is None or getattr(result, "retcode", None) != getattr(
                                mt5, "TRADE_RETCODE_DONE", 10009
                            ):
                                logger.warning(
                                    "Break-even SL update failed for {} {}: {}",
                                    symbol,
                                    ticket,
                                    result,
                                )

                    if type_position == 0 and current_tp > open_price:
                        distance = current_tp - open_price
                        limit_price = open_price + percentage * distance
                        if current_price >= limit_price:
                            modify_order_request = {
                                "action": mt5.TRADE_ACTION_SLTP,
                                "symbol": symbol,
                                "position": ticket.item(),
                                "type": mt5.ORDER_TYPE_SELL,
                                "sl": open_price.item(),
                                "tp": current_tp,
                                "type_time": mt5.ORDER_TIME_GTC,
                                "type_filling": mt5.ORDER_FILLING_IOC,
                            }
                            result = mt5.order_send(modify_order_request)
                            if result is None or getattr(result, "retcode", None) != getattr(
                                mt5, "TRADE_RETCODE_DONE", 10009
                            ):
                                logger.warning(
                                    "Break-even SL update failed for {} {}: {}",
                                    symbol,
                                    ticket,
                                    result,
                                )

    @staticmethod
    def _log_close_result(position: int, result: object | None) -> None:
        """Log a close result that is missing, partial, or not done.

        Callers must re-query position state, because a partial or failed close
        leaves the position open.

        Args:
            position: Position ticket submitted for close.
            result: Broker response, or ``None`` if no response was received.
        """
        if result is None:
            logger.error("Close request for position {} returned no broker result", position)
            return
        retcode = getattr(result, "retcode", None)
        if retcode == mt5.TRADE_RETCODE_DONE_PARTIAL:
            logger.warning("Close request for position {} filled only part of its volume", position)
        elif retcode != mt5.TRADE_RETCODE_DONE:
            logger.error("Close request for position {} failed with retcode {}", position, retcode)

    def calculate_position_size(self, symbol: str, stop_loss: float, per_to_risk: float) -> float:
        """Size a position so that the stop distance risks a fraction of the account balance.

        The stop distance is ``|mid price - stop_loss|`` in ticks. The lot size
        is ``balance * per_to_risk / (ticks_at_risk * tick_value)``, rounded to two
        decimals. The result is not clamped to the symbol's volume limits, so
        ``open_position`` may still refuse it.

        Args:
            symbol: Broker symbol whose tick size and tick value determine sizing.
            stop_loss: Stop-loss price level, not a distance.
            per_to_risk: Fraction of the account balance to risk, such as ``0.01``.

        Returns:
            Position size in lots, rounded to two decimals.

        Raises:
            ZeroDivisionError: If the stop is at the mid price, or the tick size
                or tick value is zero.
            AttributeError: If the terminal returns ``None`` for the tick, symbol
                info, or account info, because those values are read without checks.
        """
        mt5.symbol_select(symbol, True)
        symbol_info_tick = mt5.symbol_info_tick(symbol)
        symbol_info = mt5.symbol_info(symbol)

        current_price = (symbol_info_tick.bid + symbol_info_tick.ask) / 2
        tick_size = symbol_info.trade_tick_size

        balance = mt5.account_info().balance
        risk_per_trade = per_to_risk
        ticks_at_risk = abs(current_price - stop_loss) / tick_size
        tick_value = symbol_info.trade_tick_value

        position_size = round((balance * risk_per_trade) / (ticks_at_risk * tick_value), 2)
        return float(position_size)
