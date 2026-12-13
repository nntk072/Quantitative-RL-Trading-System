from typing import Any

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from loguru import logger

from integrations.mt5.domain.mt5_connection import ensure_mt5_logged_in


class VolatilityAnalyzer:
    """Rank MetaTrader symbols by ATR-based and return-based volatility.

    Each symbol gets a composite score that ``select_top_volatile_symbols`` uses
    to pick the most volatile candidates.
    """

    def __init__(
        self,
        login: str,
        server: str,
        password: str,
        terminal_path: str,
        atr_period: int = 14,
        lookback_period: int = 20,
    ):
        """Log in to the terminal and store the ATR and lookback settings.

        Args:
            login: MT5 account login.
            server: MT5 server name.
            password: MT5 account password.
            terminal_path: Path to the MetaTrader terminal executable.
            atr_period: Number of true-range values averaged into each ATR value.
            lookback_period: Number of trailing ATR values averaged into the reported ATR.

        Raises:
            ValueError: If ``login`` is not an integer account number.
            RuntimeError: If the terminal fails to initialize or the login is rejected.
        """
        self.login = login
        self.server = server
        self.password = password
        self.terminal_path = terminal_path
        self.atr_period = atr_period
        self.lookback_period = lookback_period

        ensure_mt5_logged_in(
            login=login,
            password=password,
            server=server,
            terminal_path=terminal_path,
        )

    def calculate_atr(self, df: pd.DataFrame) -> float:
        """Compute the average true range over the trailing lookback window.

        True range is the maximum of ``high - low``, ``|high - previous close|``,
        and ``|low - previous close|``. Each ATR value is a simple moving average
        of ``atr_period`` true-range values, not Wilder smoothing. The result is
        the mean of the last ``lookback_period`` ATR values, or of all of them
        when fewer exist.

        Args:
            df: Bar frame with ``high``, ``low``, and ``close`` columns, oldest first.

        Returns:
            Mean ATR in price units. ``0.0`` when ``df`` has fewer than
            ``atr_period + 1`` rows.
        """
        if len(df) < self.atr_period + 1:
            return 0.0

        high = df["high"].values
        low = df["low"].values
        close = df["close"].values

        tr_list = []
        for i in range(1, len(df)):
            tr1 = high[i] - low[i]
            tr2 = abs(high[i] - close[i - 1])
            tr3 = abs(low[i] - close[i - 1])
            tr = max(tr1, tr2, tr3)
            tr_list.append(tr)

        atr_values = []
        for i in range(self.atr_period - 1, len(tr_list)):
            atr = np.mean(tr_list[i - self.atr_period + 1 : i + 1])
            atr_values.append(atr)

        return float(
            np.mean(atr_values[-self.lookback_period :])
            if len(atr_values) >= self.lookback_period
            else np.mean(atr_values)
        )

    def calculate_volatility_metrics(
        self, symbol: str, timeframe: int = mt5.TIMEFRAME_H1
    ) -> dict[str, Any] | None:
        """Fetch recent bars for one symbol and compute its volatility metrics.

        Reads 1000 bars from MetaTrader position 0, which is the bar still
        forming, so the newest bar is incomplete. Returns ``None`` when the
        symbol cannot be selected, has no data, has fewer than
        ``atr_period + lookback_period`` bars, or any step raises. Failures are
        logged, not raised.

        The returned dictionary has these keys:

        - ``symbol``: the input symbol.
        - ``atr``: the ATR from ``calculate_atr``, in price units.
        - ``atr_percentage``: ``atr`` as a percentage of the current price.
        - ``volatility``: sample standard deviation of simple close-to-close
          returns, multiplied by ``sqrt(252)``. The 252 assumes daily returns, so
          on intraday timeframes this is not an annualized volatility.
        - ``price_range``: ``(max high - min low)`` over the bars, as a percentage
          of the mean close.
        - ``current_price``: mid of bid and ask, or the last close when no tick is available.
        - ``score``: ``atr_percentage * 0.6 + volatility * 0.4``. The weights are
          hard-coded and belong in configuration. ``volatility`` is a return
          fraction while ``atr_percentage`` is in percent, so the second term
          contributes little to the score.

        Args:
            symbol: Trading symbol.
            timeframe: MetaTrader ``TIMEFRAME_*`` constant for the bars.

        Returns:
            Dictionary of the metrics above, or ``None`` when no metrics can be computed.
        """
        try:
            if not mt5.symbol_select(symbol, True):
                logger.warning(f"Symbol {symbol} not available")
                return None

            # Warning: position 0 is the bar still forming, so ATR and returns include it.
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 1000)
            if rates is None or len(rates) == 0:
                logger.warning(f"No data available for {symbol}")
                return None

            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s")

            if len(df) < self.atr_period + self.lookback_period:
                logger.warning(f"Insufficient data for {symbol}")
                return None

            atr = self.calculate_atr(df)

            returns = df["close"].pct_change().dropna()
            # Warning: sqrt(252) assumes one return per day. Intraday bars understate the scale.
            volatility = returns.std() * np.sqrt(252) if len(returns) > 0 else 0.0

            price_range = (df["high"].max() - df["low"].min()) / df["close"].mean() * 100

            tick = mt5.symbol_info_tick(symbol)
            current_price = (tick.bid + tick.ask) / 2 if tick else df["close"].iloc[-1]

            atr_percentage = (atr / current_price * 100) if current_price > 0 else 0.0

            return {
                "symbol": symbol,
                "atr": atr,
                "atr_percentage": atr_percentage,
                "volatility": volatility,
                "price_range": price_range,
                "current_price": current_price,
                # Warning: 0.6/0.4 are hard-coded weights and belong in configuration.
                "score": atr_percentage * 0.6 + volatility * 0.4,
            }
        except Exception as e:
            logger.error(f"Error calculating volatility for {symbol}: {e}")
            return None

    def rank_symbols_by_volatility(
        self, symbols: list[str], timeframe: int = mt5.TIMEFRAME_H1
    ) -> list[dict[str, Any]]:
        """Compute metrics for each symbol and sort by score, highest first.

        Symbols whose metrics are ``None`` are left out of the result.

        Args:
            symbols: Symbols to analyze.
            timeframe: MetaTrader ``TIMEFRAME_*`` constant used for every symbol.

        Returns:
            Metric dictionaries from ``calculate_volatility_metrics``, sorted by
            ``score`` in descending order.
        """
        results = []

        for symbol in symbols:
            metrics = self.calculate_volatility_metrics(symbol, timeframe)
            if metrics:
                results.append(metrics)

        results.sort(key=lambda x: x["score"], reverse=True)

        return results

    def select_top_volatile_symbols(
        self,
        symbols: list[str],
        max_symbols: int = 3,
        min_volatility_threshold: float = 0.0,
        timeframe: int = mt5.TIMEFRAME_H1,
    ) -> list[str]:
        """Return up to ``max_symbols`` symbols whose score meets the threshold, highest first.

        Logs the selection and the top metrics at INFO level.

        Args:
            symbols: Symbols to analyze.
            max_symbols: Maximum number of symbols to return.
            min_volatility_threshold: Minimum ``score`` a symbol needs to be selected.
            timeframe: MetaTrader ``TIMEFRAME_*`` constant used for the analysis.

        Returns:
            Selected symbol names, possibly fewer than ``max_symbols`` or empty.
        """
        ranked = self.rank_symbols_by_volatility(symbols, timeframe)

        filtered = [r["symbol"] for r in ranked if r["score"] >= min_volatility_threshold]
        selected = filtered[:max_symbols]

        logger.info(f"Selected {len(selected)} symbols: {selected}")
        for symbol_info in ranked[:max_symbols]:
            logger.info(
                f"  {symbol_info['symbol']}: ATR%={symbol_info['atr_percentage']:.2f}, "
                f"Volatility={symbol_info['volatility']:.4f}, Score={symbol_info['score']:.4f}"
            )

        return selected

    def get_symbol_info(self, symbol: str) -> dict[str, Any] | None:
        """Return the broker metadata for a symbol.

        Args:
            symbol: Trading symbol.

        Returns:
            Dictionary with ``symbol``, ``name``, ``description``, ``currency_base``,
            ``currency_profit``, ``trade_mode``, ``visible``, and ``select``, or
            ``None`` when the symbol is unknown or the lookup raises.
        """
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return None

            return {
                "symbol": symbol,
                "name": symbol_info.name,
                "description": symbol_info.description,
                "currency_base": symbol_info.currency_base,
                "currency_profit": symbol_info.currency_profit,
                "trade_mode": symbol_info.trade_mode,
                "visible": symbol_info.visible,
                "select": symbol_info.select,
            }
        except Exception as e:
            logger.error(f"Error getting symbol info for {symbol}: {e}")
            return None

    def __del__(self) -> None:
        """Call ``mt5.shutdown()`` when the analyzer is garbage collected.

        Warning: ``mt5.shutdown()`` closes the terminal connection for the whole
        process. Other analyzers and managers that share it are affected when
        this object is collected.
        """
        mt5.shutdown()
