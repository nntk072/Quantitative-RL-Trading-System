import pandas as pd

from integrations.mt5.adapters import TradingData, TradingStrategy
from integrations.mt5.domain.signal import Signal


class SMCStrategy(TradingStrategy):
    """Smart Money Concepts strategy built on order blocks, fair value gaps, and swing structure.

    Implemented components:

    - Order blocks: a large-bodied candle whose next bar has a small range.
    - Fair value gaps (FVG): a three-bar price gap.
    - Market structure: a count of higher or lower highs and lows over recent rolling windows.
    - EMA confirmation: 9- and 21-period exponential averages of the close.

    Liquidity zones are not implemented.
    """

    def __init__(
        self, trading_data: TradingData, order_block_periods: int = 20, fvg_lookback: int = 3
    ) -> None:
        """Store the data source and the lookback windows used by the signal rules.

        Args:
            trading_data: Data source that supplies the bars.
            order_block_periods: Number of trailing bars that count as recent order blocks.
                Also the first bar index scanned for order blocks.
            fvg_lookback: Number of trailing bars that count as recent fair value gaps.
        """
        self.data = trading_data
        self.order_block_periods = order_block_periods
        self.fvg_lookback = fvg_lookback

    def identify_order_blocks(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Flag bullish and bearish order-block candles.

        A bullish block is a bullish candle (close above open) whose body is more
        than 60% of its high-low range, and whose next bar has a range below 50%
        of that candle's range. A bearish block is the mirror image with a bearish
        candle. Bars with a zero range are never flagged. The scan starts at
        index ``order_block_periods``, and the last bar is never flagged because
        it has no next bar.

        Args:
            df: Bar frame with ``open``, ``high``, ``low``, and ``close`` columns.

        Returns:
            Tuple of (bullish_blocks, bearish_blocks) as boolean series aligned to ``df.index``.
        """
        bullish_blocks = pd.Series([False] * len(df), index=df.index)
        bearish_blocks = pd.Series([False] * len(df), index=df.index)

        for i in range(self.order_block_periods, len(df)):
            if df.iloc[i]["close"] > df.iloc[i]["open"]:
                body_size = abs(df.iloc[i]["close"] - df.iloc[i]["open"])
                candle_range = df.iloc[i]["high"] - df.iloc[i]["low"]

                if (body_size > 0.6 * candle_range and candle_range > 0) and i < len(df) - 1:
                    next_candle_range = df.iloc[i + 1]["high"] - df.iloc[i + 1]["low"]
                    if next_candle_range < 0.5 * candle_range:
                        bullish_blocks.iloc[i] = True

            if df.iloc[i]["close"] < df.iloc[i]["open"]:
                body_size = abs(df.iloc[i]["close"] - df.iloc[i]["open"])
                candle_range = df.iloc[i]["high"] - df.iloc[i]["low"]

                if (body_size > 0.6 * candle_range and candle_range > 0) and i < len(df) - 1:
                    next_candle_range = df.iloc[i + 1]["high"] - df.iloc[i + 1]["low"]
                    if next_candle_range < 0.5 * candle_range:
                        bearish_blocks.iloc[i] = True

        return bullish_blocks, bearish_blocks

    def identify_fair_value_gaps(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Flag bullish and bearish three-bar fair value gaps.

        For the middle bar at index ``i``, a bullish FVG requires both the middle
        bar's low and the next bar's low to sit above the previous bar's high.
        That leaves an empty price band between the previous high and the next low.
        A bearish FVG is the mirror image, using the previous low and the next high.
        The flag is set on the middle bar. The scan covers indices 1 through
        ``len(df) - 2``, so the first and last bars are never flagged.

        Args:
            df: Bar frame with ``high`` and ``low`` columns.

        Returns:
            Tuple of (bullish_fvg, bearish_fvg) as boolean series aligned to ``df.index``.
        """
        bullish_fvg = pd.Series([False] * len(df), index=df.index)
        bearish_fvg = pd.Series([False] * len(df), index=df.index)

        for i in range(1, len(df) - 1):
            prev_high = df.iloc[i - 1]["high"]
            prev_low = df.iloc[i - 1]["low"]
            curr_high = df.iloc[i]["high"]
            curr_low = df.iloc[i]["low"]
            next_high = df.iloc[i + 1]["high"]
            next_low = df.iloc[i + 1]["low"]

            if next_low > prev_high and curr_low > prev_high:
                bullish_fvg.iloc[i] = True

            if next_high < prev_low and curr_high < prev_low:
                bearish_fvg.iloc[i] = True

        return bullish_fvg, bearish_fvg

    def identify_market_structure(self, df: pd.DataFrame) -> str:
        """Classify recent swing structure as bullish, bearish, or neutral.

        The high and low series are each smoothed with a 5-bar rolling max and
        min. Over the last 10 smoothed values, bullish needs at least 3 higher
        highs and at least 3 higher lows among the 9 consecutive comparisons.
        Bearish needs the same count of lower highs and lower lows. Anything else
        is neutral. The check is a count of comparisons. It does not detect
        confirmed structure breaks.

        Args:
            df: Bar frame with ``high`` and ``low`` columns.

        Returns:
            ``"bullish"``, ``"bearish"``, or ``"neutral"``. Frames shorter than 20 bars
            are neutral.
        """
        if len(df) < 20:
            return "neutral"

        highs = df["high"].rolling(window=5).max()
        lows = df["low"].rolling(window=5).min()

        recent_highs = highs.iloc[-10:].values
        recent_lows = lows.iloc[-10:].values

        higher_highs = sum(
            recent_highs[i] > recent_highs[i - 1] for i in range(1, len(recent_highs))
        )
        higher_lows = sum(recent_lows[i] > recent_lows[i - 1] for i in range(1, len(recent_lows)))

        lower_highs = sum(
            recent_highs[i] < recent_highs[i - 1] for i in range(1, len(recent_highs))
        )
        lower_lows = sum(recent_lows[i] < recent_lows[i - 1] for i in range(1, len(recent_lows)))

        if higher_highs >= 3 and higher_lows >= 3:
            return "bullish"
        elif lower_highs >= 3 and lower_lows >= 3:
            return "bearish"
        else:
            return "neutral"

    def signal(self) -> tuple[str, Signal]:
        """Return BUY or SELL from order blocks or FVGs, structure, and EMA position.

        Evaluated in this order on the last bar of the frame from ``get_data``
        (see ``MT5Data.get_data``, where that bar is still forming):

        1. BUY when structure is bullish, a bullish block or FVG falls in the recent
           windows, and the close is above the 9-period EMA. Only the fast EMA is
           checked, not the 21-period EMA.
        2. SELL when structure is bearish, a bearish block or FVG falls in the recent
           windows, and the close is not above the 9-period EMA.
        3. BUY when the 9-period EMA crosses above the 21-period EMA on the last bar and
           a bullish block or FVG is recent.
        4. SELL when the 9-period EMA crosses below the 21-period EMA on the last bar and
           a bearish block or FVG is recent.

        Returns:
            Tuple of (symbol, signal). NONE when the frame has fewer than
            ``order_block_periods + 5`` bars or no rule matches.
        """
        df: pd.DataFrame = self.data.get_data()

        if len(df) < self.order_block_periods + 5:
            symbol = self.data.get_symbol()
            return symbol, Signal.NONE

        bullish_blocks, bearish_blocks = self.identify_order_blocks(df)

        bullish_fvg, bearish_fvg = self.identify_fair_value_gaps(df)

        market_structure = self.identify_market_structure(df)

        ema_fast = df["close"].ewm(span=9, adjust=False).mean()
        ema_slow = df["close"].ewm(span=21, adjust=False).mean()

        recent_bullish_blocks = bullish_blocks.iloc[-self.order_block_periods :].any()
        recent_bearish_blocks = bearish_blocks.iloc[-self.order_block_periods :].any()
        recent_bullish_fvg = bullish_fvg.iloc[-self.fvg_lookback :].any()
        recent_bearish_fvg = bearish_fvg.iloc[-self.fvg_lookback :].any()

        current_price = df["close"].iloc[-1]
        price_above_ema_fast = current_price > ema_fast.iloc[-1]

        symbol = self.data.get_symbol()

        if market_structure == "bullish" and (
            (recent_bullish_blocks or recent_bullish_fvg) and price_above_ema_fast
        ):
            return symbol, Signal.BUY

        if market_structure == "bearish" and (
            (recent_bearish_blocks or recent_bearish_fvg) and not price_above_ema_fast
        ):
            return symbol, Signal.SELL

        if (ema_fast.iloc[-1] > ema_slow.iloc[-1] and ema_fast.iloc[-2] <= ema_slow.iloc[-2]) and (
            recent_bullish_blocks or recent_bullish_fvg
        ):
            return symbol, Signal.BUY

        if (ema_fast.iloc[-1] < ema_slow.iloc[-1] and ema_fast.iloc[-2] >= ema_slow.iloc[-2]) and (
            recent_bearish_blocks or recent_bearish_fvg
        ):
            return symbol, Signal.SELL

        return symbol, Signal.NONE
