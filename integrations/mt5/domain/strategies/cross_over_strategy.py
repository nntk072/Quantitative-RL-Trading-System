import pandas as pd
from loguru import logger

from integrations.mt5.adapters import TradingData, TradingStrategy
from integrations.mt5.domain.signal import Signal


class CrossOverStrategy(TradingStrategy):
    """Moving-average trend-state strategy built on a 20-bar and a 50-bar simple average.

    The signal is the current ordering of the two averages, not an event on the
    bar where they cross. The 20 and 50 windows are fixed in code.
    """

    def __init__(self, trading_data: TradingData) -> None:
        """Store the data source that supplies the bars.

        Args:
            trading_data: Data source whose ``get_data`` returns bars with a ``close`` column.
        """
        self.data = trading_data

    def signal(self) -> tuple[str, Signal]:
        """Return BUY while the 20-bar average is above the 50-bar average, SELL when below.

        The comparison uses the last row of the frame from ``get_data``. With
        MetaTrader data that row is the bar still forming, see ``MT5Data.get_data``.
        Signal is NONE while either average is unavailable (fewer than 50 bars)
        or when the two averages are equal.

        Returns:
            Pair of broker symbol and the BUY, SELL, or NONE signal.
        """
        df: pd.DataFrame = self.data.get_data()
        symbol = self.data.get_symbol()
        if df.empty:
            logger.warning(f"No data available for symbol {symbol}")
            return self.data.get_symbol(), Signal.NONE
        df["MA20"] = df["close"].rolling(window=20).mean()
        df["MA50"] = df["close"].rolling(window=50).mean()

        buy_condition = df["MA20"] > df["MA50"]
        sell_condition = df["MA20"] < df["MA50"]

        last_buy = bool(buy_condition.iloc[-1])
        last_sell = bool(sell_condition.iloc[-1])

        if last_buy and not last_sell:
            return symbol, Signal.BUY
        if last_sell and not last_buy:
            return symbol, Signal.SELL
        return symbol, Signal.NONE
