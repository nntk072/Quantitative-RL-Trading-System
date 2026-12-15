import MetaTrader5 as mt5
import pandas as pd

from integrations.mt5.adapters import TradingData


class MT5Data(TradingData):
    """Market-data source that reads recent rates from the MetaTrader terminal.

    Attributes:
        symbol: Broker symbol to query.
        time_frame: MetaTrader timeframe identifier.
    """

    def __init__(self, symbol: str, time_frame: int) -> None:
        """Store the broker symbol and MetaTrader timeframe to read.

        Args:
            symbol: Broker symbol name as known to the terminal.
            time_frame: MetaTrader ``TIMEFRAME_*`` constant.
        """
        self.symbol = symbol
        self.time_frame = time_frame

    def get_data(self) -> pd.DataFrame:
        """Fetch up to 1000 most recent rates for the configured symbol and timeframe.

        Requests start at MetaTrader position 0, which is the bar still forming
        at the time of the call. The last row is therefore an incomplete bar,
        not a closed one. ``time`` is converted from epoch seconds to datetimes.
        The frame is empty when the terminal returns no rates.

        Returns:
            Bar frame in terminal order, oldest first, with the MetaTrader rate columns.
        """
        rates = mt5.copy_rates_from_pos(self.symbol, self.time_frame, 0, 1000)
        rates_frame = pd.DataFrame(rates)
        if not rates_frame.empty:
            rates_frame["time"] = pd.to_datetime(rates_frame["time"], unit="s")
        return rates_frame

    def get_symbol(self) -> str:
        """Return the broker symbol this source reads.

        Returns:
            Broker symbol name passed at construction.
        """
        return self.symbol
