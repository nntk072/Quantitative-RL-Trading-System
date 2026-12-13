from typing import Any

import MetaTrader5 as mt5
from loguru import logger

from integrations.mt5.adapters import Trader, TradingStrategy
from integrations.mt5.domain.multi_symbol_manager import MultiSymbolManager
from integrations.mt5.domain.risk_manager import RiskManager
from integrations.mt5.domain.signal import Signal


class MultiSymbolRobot:
    """Trade multiple symbols through configured strategies and adapters.

    Each symbol has its own strategy. Orders go through a ``Trader`` adapter.
    Paper mode, the default, only logs what it would do.
    """

    def __init__(
        self,
        symbol_manager: MultiSymbolManager,
        trader: Trader,
        strategies: dict[str, TradingStrategy],
        risk_manager: RiskManager,
        stop_loss_pips: float = 50.0,
        paper_trading: bool = True,
    ):
        """Store the collaborators and validate the trading mode.

        Args:
            symbol_manager: Manager that supplies volatility metrics per symbol.
            trader: Trader adapter used to query and change positions.
            strategies: Mapping from broker symbol to the strategy that trades it.
            risk_manager: Risk manager used for sizing and pre-trade checks.
            stop_loss_pips: Stop-loss distance passed to sizing and stop-price calculation.
            paper_trading: When True (the safe default), every signal and intended
                order is logged but no orders are placed with the broker.

        Raises:
            ValueError: If ``paper_trading`` is False and the risk manager does not
                report training-equivalent account-loss guardrails.
        """
        if not paper_trading and not bool(
            getattr(risk_manager, "supports_training_account_loss_guardrails", False)
        ):
            raise ValueError(
                "real-order mode requires a risk manager with training-equivalent daily and "
                "maximum account-loss guardrails"
            )
        self.symbol_manager = symbol_manager
        self.trader = trader
        self.strategies = strategies
        self.risk_manager = risk_manager
        self.stop_loss_pips = stop_loss_pips
        self.paper_trading = paper_trading
        self.magic_number = 20240101
        self.name = "Multi-Symbol Robot"

        logger.info(
            f"Initialized {self.name} with {len(strategies)} symbols (paper_trading={paper_trading})"
        )

    def calculate_position_size(self, symbol: str, volatility_multiplier: float = 1.0) -> float:
        """Size a position from the risk manager, scaled by the symbol's volatility.

        When ``volatility_multiplier`` equals ``1.0`` and volatility metrics exist
        for ``symbol``, the multiplier is replaced by the value derived from the
        metrics' ``atr_percentage``. Otherwise the supplied value is used as given.

        Args:
            symbol: Trading symbol.
            volatility_multiplier: Divisor applied to the risk budget. Values above
                1.0 reduce size. The default ``1.0`` also means "derive it from volatility".

        Returns:
            Position size in lots, or ``0.0`` when sizing fails or is not positive.
            Errors are logged, not raised.
        """
        try:
            volatility_metrics = self.symbol_manager.get_volatility_metrics(symbol)

            if volatility_metrics:
                atr_percentage = volatility_metrics.get("atr_percentage", 1.0)
                # Warning: 1.0 is the sentinel for "derive from volatility" and also the default.
                # An explicit 1.0 is replaced by the ATR-derived multiplier whenever metrics exist.
                if volatility_multiplier == 1.0:
                    volatility_multiplier = self.risk_manager.get_volatility_multiplier(
                        atr_percentage
                    )

            position_size = self.risk_manager.calculate_position_size(
                symbol=symbol,
                stop_loss_pips=self.stop_loss_pips,
                volatility_multiplier=volatility_multiplier,
            )

            return float(position_size) if position_size > 0.0 else 0.0

        except Exception as e:
            logger.error(f"Error calculating position size for {symbol}: {e}")
            return 0.0

    def check_risk_before_trade(self, symbol: str, position_size: float) -> tuple[bool, str]:
        """Check the proposed entry against the risk manager's limits.

        Args:
            symbol: Trading symbol.
            position_size: Proposed position size in lots.

        Returns:
            Tuple of (is_allowed, reason_message) from ``RiskManager.check_risk_limits``.
        """
        return self.risk_manager.check_risk_limits(symbol, position_size, self.stop_loss_pips)

    def trade_symbol(self, symbol: str) -> None:
        """Evaluate one symbol's strategy and close or open positions as the signal requires.

        A BUY closes open sells, refuses the entry if any sell remains open
        after a live close, and opens a long only when no long is open. SELL
        mirrors this. NONE changes nothing. Live entries are refused unless the
        risk manager reports the training-equivalent guardrails. Any exception
        is logged and the method returns.

        Args:
            symbol: Trading symbol to trade. It must be a key of ``strategies``,
                otherwise the call logs a warning and returns.
        """
        try:
            strategy = self.strategies.get(symbol)
            if strategy is None:
                logger.warning(f"No strategy found for {symbol}")
                return

            logger.info(f"Checking signals for {symbol}")
            signal_symbol, signal = strategy.signal()

            if signal_symbol != symbol:
                logger.warning(f"Strategy returned different symbol: {signal_symbol} vs {symbol}")

            if signal == Signal.BUY:
                total_sell, _ = self.trader.get_opened_positions(
                    symbol, mt5.ORDER_TYPE_SELL, magic_number=self.magic_number
                )
                if total_sell > 0:
                    logger.info(f"Closing existing sell positions for {symbol}")
                    if self.paper_trading:
                        logger.info(f"[PAPER] Would close existing sell positions for {symbol}")
                    else:
                        self.trader.close_positions(
                            self.name,
                            symbol,
                            mt5.ORDER_TYPE_SELL,
                            magic_number=self.magic_number,
                        )
                        total_sell, _ = self.trader.get_opened_positions(
                            symbol, mt5.ORDER_TYPE_SELL, magic_number=self.magic_number
                        )
                        if total_sell > 0:
                            logger.warning(
                                f"Refusing to open {symbol}: opposite sell positions remain open"
                            )
                            return

                total_buy, _ = self.trader.get_opened_positions(
                    symbol, mt5.ORDER_TYPE_BUY, magic_number=self.magic_number
                )

                if total_buy == 0:
                    if not self.paper_trading and not bool(
                        getattr(
                            self.risk_manager,
                            "supports_training_account_loss_guardrails",
                            False,
                        )
                    ):
                        logger.error(
                            "Refusing live entry for {}: risk manager does not enforce training "
                            "daily and maximum account-loss guardrails",
                            symbol,
                        )
                        return

                    position_size = self.calculate_position_size(symbol)
                    if position_size <= 0.0:
                        logger.warning(
                            f"Refusing to open {symbol}: risk sizing did not produce a valid volume"
                        )
                        return
                    stop_price = self.risk_manager.calculate_stop_loss_price(
                        symbol, mt5.ORDER_TYPE_BUY, self.stop_loss_pips
                    )

                    is_allowed, reason = self.check_risk_before_trade(symbol, position_size)
                    if not is_allowed:
                        logger.warning(f"Trade not allowed for {symbol}: {reason}")
                        return

                    logger.info(f"Buy signal detected for {symbol}, opening position")
                    if self.paper_trading:
                        logger.info(
                            f"[PAPER] Would open buy position for {symbol}: "
                            f"Volume: {position_size}, Price: current market, SL: {stop_price}"
                        )
                        return
                    result = self.trader.open_position(
                        symbol,
                        position_size,
                        mt5.ORDER_TYPE_BUY,
                        f"{self.name} buy position",
                        self.magic_number,
                        sl=stop_price,
                        tp=None,
                    )

                    if result is None:
                        return  # AutoTrading disabled or error

                    if result.retcode == mt5.TRADE_RETCODE_DONE:
                        logger.info(
                            f"Buy position opened for {symbol}: "
                            f"Order #{result.order}, Volume: {result.volume}, Price: {result.price}"
                        )
                    elif result.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL:
                        logger.warning(
                            f"Buy position partially filled for {symbol}: "
                            f"Order #{result.order}, Volume: {result.volume}, Price: {result.price}"
                        )
                    else:
                        logger.error(f"Failed to open buy position for {symbol}: {result.retcode}")
                else:
                    logger.info(f"Buy position already exists for {symbol}")

            elif signal == Signal.SELL:
                total_buy, _ = self.trader.get_opened_positions(
                    symbol, mt5.ORDER_TYPE_BUY, magic_number=self.magic_number
                )
                if total_buy > 0:
                    logger.info(f"Closing existing buy positions for {symbol}")
                    if self.paper_trading:
                        logger.info(f"[PAPER] Would close existing buy positions for {symbol}")
                    else:
                        self.trader.close_positions(
                            self.name,
                            symbol,
                            mt5.ORDER_TYPE_BUY,
                            magic_number=self.magic_number,
                        )
                        total_buy, _ = self.trader.get_opened_positions(
                            symbol, mt5.ORDER_TYPE_BUY, magic_number=self.magic_number
                        )
                        if total_buy > 0:
                            logger.warning(
                                f"Refusing to open {symbol}: opposite buy positions remain open"
                            )
                            return

                total_sell, _ = self.trader.get_opened_positions(
                    symbol, mt5.ORDER_TYPE_SELL, magic_number=self.magic_number
                )

                if total_sell == 0:
                    if not self.paper_trading and not bool(
                        getattr(
                            self.risk_manager,
                            "supports_training_account_loss_guardrails",
                            False,
                        )
                    ):
                        logger.error(
                            "Refusing live entry for {}: risk manager does not enforce training "
                            "daily and maximum account-loss guardrails",
                            symbol,
                        )
                        return

                    position_size = self.calculate_position_size(symbol)
                    if position_size <= 0.0:
                        logger.warning(
                            f"Refusing to open {symbol}: risk sizing did not produce a valid volume"
                        )
                        return
                    stop_price = self.risk_manager.calculate_stop_loss_price(
                        symbol, mt5.ORDER_TYPE_SELL, self.stop_loss_pips
                    )

                    is_allowed, reason = self.check_risk_before_trade(symbol, position_size)
                    if not is_allowed:
                        logger.warning(f"Trade not allowed for {symbol}: {reason}")
                        return

                    logger.info(f"Sell signal detected for {symbol}, opening position")
                    if self.paper_trading:
                        logger.info(
                            f"[PAPER] Would open sell position for {symbol}: "
                            f"Volume: {position_size}, Price: current market, SL: {stop_price}"
                        )
                        return
                    result = self.trader.open_position(
                        symbol,
                        position_size,
                        mt5.ORDER_TYPE_SELL,
                        f"{self.name} sell position",
                        self.magic_number,
                        sl=stop_price,
                        tp=None,
                    )

                    if result is None:
                        return  # AutoTrading disabled or error

                    if result.retcode == mt5.TRADE_RETCODE_DONE:
                        logger.info(
                            f"Sell position opened for {symbol}: "
                            f"Order #{result.order}, Volume: {result.volume}, Price: {result.price}"
                        )
                    elif result.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL:
                        logger.warning(
                            f"Sell position partially filled for {symbol}: "
                            f"Order #{result.order}, Volume: {result.volume}, Price: {result.price}"
                        )
                    else:
                        logger.error(f"Failed to open sell position for {symbol}: {result.retcode}")
                else:
                    logger.info(f"Sell position already exists for {symbol}")

            elif signal == Signal.NONE:
                logger.info(f"No trading signal for {symbol}")

        except Exception as e:
            logger.exception(f"Error trading {symbol}: {e}")

    def trade(self) -> None:
        """Log account and exposure, then run ``trade_symbol`` for every configured symbol.

        Failures in one symbol are logged and do not stop the remaining symbols.
        Account and exposure data are logged only when the terminal returns them.
        """
        logger.info("=" * 80)
        logger.info(f"Starting trading cycle for {len(self.strategies)} symbols")
        logger.info("=" * 80)

        account_info = mt5.account_info()
        if account_info:
            logger.info(
                f"Account Balance: ${account_info.balance:.2f}, "
                f"Equity: ${account_info.equity:.2f}, "
                f"Margin: ${account_info.margin:.2f}"
            )

        exposure = self.risk_manager.get_total_exposure()
        logger.info(
            f"Current exposure: {exposure['total_positions']} positions, "
            f"Total volume: {exposure['total_volume']:.2f} lots, "
            f"Floating P/L: ${exposure['total_profit']:.2f}"
        )

        for symbol in self.strategies:
            try:
                self.trade_symbol(symbol)
            except Exception as e:
                logger.exception(f"Error in trading cycle for {symbol}: {e}")

        logger.info("=" * 80)
        logger.info("Trading cycle completed")
        logger.info("=" * 80)
        logger.info("")

    def get_status(self) -> dict[str, Any]:
        """Return the symbol list, exposure totals, and account figures.

        Returns:
            Dictionary with ``symbols``, ``total_positions``, ``total_volume``,
            ``total_profit``, ``symbol_exposure``, ``account_balance``, and
            ``account_equity``. Balance and equity are ``0.0`` when the terminal
            returns no account information.
        """
        exposure = self.risk_manager.get_total_exposure()
        account_info = mt5.account_info()

        status = {
            "symbols": list(self.strategies.keys()),
            "total_positions": exposure["total_positions"],
            "total_volume": exposure["total_volume"],
            "total_profit": exposure["total_profit"],
            "symbol_exposure": exposure["symbols"],
            "account_balance": account_info.balance if account_info else 0.0,
            "account_equity": account_info.equity if account_info else 0.0,
        }

        return status
