import MetaTrader5 as mt5
from loguru import logger

from integrations.mt5.adapters import Trader, TradingStrategy


class CrossOverRobot:
    """Log crossover strategy signals as paper orders through a MetaTrader trader adapter.

    The demo has no training-equivalent account guardrail provider, so it is
    available only in paper mode. The trade path reads positions and logs the
    intended orders, but it never calls ``open_position`` or ``close_positions``.

    Args:
        volume: Position size to report in the paper-order log lines.
        trader: Adapter that reads broker positions.
        strategy: Signal-producing strategy.
        paper_trading: Must be True. ``False`` is rejected by the constructor.
    """

    def __init__(
        self, volume: float, trader: Trader, strategy: TradingStrategy, paper_trading: bool = True
    ):
        """Store the sizing, adapter, strategy, and mode.

        Args:
            volume: Position size reported in paper-order log lines.
            trader: Adapter used to read open positions.
            strategy: Strategy that supplies the signal on each cycle.
            paper_trading: Must be True. Live mode is not available for this demo.

        Raises:
            ValueError: If ``paper_trading`` is False.
        """
        if not paper_trading:
            raise ValueError(
                "crossover demo requires paper trading until training-equivalent "
                "account-loss guardrails are available"
            )
        self.volume = volume
        self.trader = trader
        self.strategy = strategy
        self.paper_trading = paper_trading
        self.magic_number = 20240100
        self.name = "Cross Over"
        logger.info(f"Starting CrossOver Robot (paper_trading={paper_trading})")

    def trade(self) -> None:
        """Read the strategy's signal and log the paper orders it implies.

        A BUY logs an open-buy line when no buy is open and a close-sell line when
        a sell is open. A SELL mirrors this. NONE logs that there is no signal.
        Nothing is sent to the broker.
        """
        logger.info("Searching for trading signal")
        symbol, signal = self.strategy.signal()

        if signal == signal.BUY:
            total_buy, _ = self.trader.get_opened_positions(symbol, mt5.ORDER_TYPE_BUY)
            if total_buy == 0:
                logger.info(f"Buying signal detected for {symbol}")
                logger.info(f"[PAPER] Would open buy position for {symbol}: Volume: {self.volume}")

            total, _ = self.trader.get_opened_positions(symbol, mt5.ORDER_TYPE_SELL)
            if total > 0:
                logger.info(f"Closing existing sell positions for {symbol}")
                logger.info(f"[PAPER] Would close existing sell positions for {symbol}")

        elif signal == signal.SELL:
            total_sell, _ = self.trader.get_opened_positions(symbol, mt5.ORDER_TYPE_SELL)
            if total_sell == 0:
                logger.info(f"Selling signal detected for {symbol}")
                logger.info(f"[PAPER] Would open sell position for {symbol}: Volume: {self.volume}")

            total, _ = self.trader.get_opened_positions(symbol, mt5.ORDER_TYPE_BUY)
            if total > 0:
                logger.info(f"Closing existing buy positions for {symbol}")
                logger.info(f"[PAPER] Would close existing buy positions for {symbol}")

        elif signal == signal.NONE:
            logger.info("No trading signal found.")

        logger.info("Waiting for the next trading signal")
        logger.info("\n")
