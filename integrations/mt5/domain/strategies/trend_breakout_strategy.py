import numpy as np
import pandas as pd

from features.technical.indicators import adx as calculate_adx
from integrations.mt5.adapters import TradingData, TradingStrategy
from integrations.mt5.domain.signal import Signal


class TrendBreakoutStrategy(TradingStrategy):
    """Trend strategy that trades breakouts of the lookback high or low and trend continuations.

    The strategy computes:

    - Support and resistance as the lowest low and highest high of the lookback window.
    - An ADX trend-strength reading, with 14 periods.
    - A cumulative price-weighted average used as a VWAP stand-in (see
      ``calculate_volume_profile``).

    ``identify_consolidation`` is available but ``signal`` does not call it.
    Volume is used only inside the VWAP stand-in. The strategy has no separate
    volume-confirmation rule.
    """

    def __init__(
        self,
        trading_data: TradingData,
        lookback_period: int = 20,
        breakout_threshold: float = 0.001,
    ) -> None:
        """Store the data source and the lookback and breakout settings.

        Args:
            trading_data: Data source that supplies the bars.
            lookback_period: Number of trailing bars that define support and resistance.
            breakout_threshold: Minimum breakout distance as a fraction of the level.
                The default ``0.001`` is 0.1%.
        """
        self.data = trading_data
        self.lookback_period = lookback_period
        self.breakout_threshold = breakout_threshold

    def identify_support_resistance(self, df: pd.DataFrame) -> tuple[float, float]:
        """Return the lowest low and highest high of the trailing lookback window.

        The window includes the last bar of ``df``.

        Args:
            df: Bar frame with ``high`` and ``low`` columns.

        Returns:
            Tuple of (support_level, resistance_level). Both are ``0.0`` when ``df``
            has fewer rows than ``lookback_period``.
        """
        if len(df) < self.lookback_period:
            return 0.0, 0.0

        recent_data = df.iloc[-self.lookback_period :]

        support_level = recent_data["low"].min()

        resistance_level = recent_data["high"].max()

        return support_level, resistance_level

    def identify_consolidation(self, df: pd.DataFrame) -> bool:
        """Test whether the lookback window is a narrow range.

        The range is the window's highest high minus its lowest low, as a
        percentage of the window's mean close. A range below 1.0% counts as
        consolidation. The 1.0% limit is fixed in code.

        Args:
            df: Bar frame with ``high``, ``low``, and ``close`` columns.

        Returns:
            ``False`` when ``df`` has fewer rows than ``lookback_period``. Otherwise
            ``True`` if the range is below 1.0% of the mean close. A non-positive
            mean close is treated as a 0% range and returns ``True``.
        """
        if len(df) < self.lookback_period:
            return False

        recent_data = df.iloc[-self.lookback_period :]

        price_range = recent_data["high"].max() - recent_data["low"].min()
        avg_price = recent_data["close"].mean()

        range_percentage = (price_range / avg_price) * 100 if avg_price > 0 else 0

        return range_percentage < 1.0

    def calculate_volume_profile(self, df: pd.DataFrame) -> pd.Series:
        """Compute a cumulative VWAP-style average of the typical price.

        The weight on each bar is ``tick_volume`` when that column exists,
        otherwise ``real_volume``, otherwise the bar's typical price. The typical
        price is ``(high + low + close) / 3``. Without any volume column the weight
        equals the typical price, so the result is a price-weighted average, not a
        volume-weighted one. The sums run from the first row of ``df``, not from a
        session open. Cumulative weight of zero gives NaN or infinity in the output.

        Args:
            df: Bar frame with ``high``, ``low``, and ``close`` columns and optionally
                ``tick_volume`` or ``real_volume``.

        Returns:
            Series of the cumulative average, aligned to ``df.index``.
        """
        if "tick_volume" in df.columns:
            volume = df["tick_volume"]
        elif "real_volume" in df.columns:
            volume = df["real_volume"]
        else:
            volume = (df["high"] + df["low"] + df["close"]) / 3

        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        vwap = (typical_price * volume).cumsum() / volume.cumsum()

        return vwap

    def detect_breakout(
        self, df: pd.DataFrame, support: float, resistance: float
    ) -> tuple[bool, str]:
        """Test whether the last bar breaks a level by at least ``breakout_threshold``.

        A bullish breakout needs the last high above ``resistance`` by at least
        the threshold, as a fraction of the level. A bearish breakout needs the
        last low below ``support`` by the same margin. The bullish test is checked
        first.

        Known limitation: when ``support`` and ``resistance`` come from
        ``identify_support_resistance`` on the same frame, the window already
        contains the last bar. The last high can then never exceed the resistance,
        and the last low can never fall below the support, so neither branch fires.
        The branches only work with levels computed from bars that exclude the
        last bar.

        Args:
            df: Bar frame with ``high`` and ``low`` columns.
            support: Support level to test the last low against.
            resistance: Resistance level to test the last high against.

        Returns:
            Tuple of (is_breakout, direction), where direction is ``"bullish"``,
            ``"bearish"``, or ``""`` when there is no breakout or ``df`` has fewer than
            two rows.
        """
        if len(df) < 2:
            return False, ""

        current_high = df["high"].iloc[-1]
        current_low = df["low"].iloc[-1]

        if current_high > resistance:
            breakout_amount = (current_high - resistance) / resistance if resistance > 0 else 0
            if breakout_amount >= self.breakout_threshold:
                return True, "bullish"

        if current_low < support:
            breakout_amount = (support - current_low) / support if support > 0 else 0
            if breakout_amount >= self.breakout_threshold:
                return True, "bearish"

        return False, ""

    def calculate_trend_strength(self, df: pd.DataFrame) -> float:
        """Return the 14-period ADX of the last bar.

        Args:
            df: Bar frame accepted by ``features.technical.indicators.adx``.

        Returns:
            ADX value from 0 to 100, where higher means a stronger trend. Returns
            ``0.0`` when ``df`` has fewer than 27 rows, when the ADX value is NaN,
            or when the indicator raises. The exception is not logged.
        """
        if len(df) < 27:
            return 0.0

        try:
            value = calculate_adx(df, period=14)["adx"].iloc[-1]
            return float(value) if not np.isnan(value) else 0.0
        except Exception:
            return 0.0

    def signal(self) -> tuple[str, Signal]:
        """Return BUY or SELL from a breakout or a trend continuation, otherwise NONE.

        The frame comes from ``get_data``. Its last row is the bar still forming
        when the data comes from MetaTrader (see ``MT5Data.get_data``). Rules, in
        order:

        1. BUY on a bullish breakout, ADX above 25, and a close above both the
           9-period and 21-period simple averages. SELL is the mirror image.
        2. If ADX is above 30, BUY when the close is above both averages, the
           averages are in bullish order (9 above 21), the close is above the
           cumulative VWAP stand-in, and the close is within 0.5% above the
           support. SELL is the mirror image against the resistance.

        Returns:
            Tuple of (symbol, signal). NONE when the frame has fewer than
            ``lookback_period + 5`` rows, when support or resistance is zero, or
            when no rule matches.
        """
        df: pd.DataFrame = self.data.get_data()

        if len(df) < self.lookback_period + 5:
            symbol = self.data.get_symbol()
            return symbol, Signal.NONE

        support, resistance = self.identify_support_resistance(df)

        if support == 0.0 or resistance == 0.0:
            symbol = self.data.get_symbol()
            return symbol, Signal.NONE

        is_breakout, direction = self.detect_breakout(df, support, resistance)

        trend_strength = self.calculate_trend_strength(df)

        sma_fast = df["close"].rolling(window=9).mean()
        sma_slow = df["close"].rolling(window=21).mean()

        current_price = df["close"].iloc[-1]
        price_above_sma_fast = current_price > sma_fast.iloc[-1]
        price_above_sma_slow = current_price > sma_slow.iloc[-1]

        vwap = self.calculate_volume_profile(df)
        price_above_vwap = current_price > vwap.iloc[-1]

        symbol = self.data.get_symbol()

        if (is_breakout and direction == "bullish") and (
            trend_strength > 25 and (price_above_sma_fast and price_above_sma_slow)
        ):
            return symbol, Signal.BUY

        if (is_breakout and direction == "bearish") and (
            trend_strength > 25 and (not price_above_sma_fast and not price_above_sma_slow)
        ):
            return symbol, Signal.SELL

        if trend_strength > 30:
            if (
                price_above_sma_fast and price_above_sma_slow and price_above_vwap
            ) and sma_fast.iloc[-1] > sma_slow.iloc[-1]:
                distance_to_support = (current_price - support) / support if support > 0 else 0
                if 0 < distance_to_support < 0.005:
                    return symbol, Signal.BUY

            if (
                not price_above_sma_fast and not price_above_sma_slow and not price_above_vwap
            ) and sma_fast.iloc[-1] < sma_slow.iloc[-1]:
                distance_to_resistance = (
                    (resistance - current_price) / current_price if current_price > 0 else 0
                )
                if 0 < distance_to_resistance < 0.005:
                    return symbol, Signal.SELL

        return symbol, Signal.NONE
