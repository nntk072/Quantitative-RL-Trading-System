"""MACD strategy for backtrader to match the project baselines."""

import backtrader as bt


class MACDStrategy(bt.Strategy):
    """Backtrader implementation of the MACD baseline strategy.

    Matches the logic in trading.baselines.macd_baseline:
    - Long when MACD histogram > 0
    - Short when MACD histogram < 0
    - Flat when MACD histogram == 0
    """

    params = (
        ("fast", 12),
        ("slow", 26),
        ("signal_period", 9),
        ("printlog", False),
    )

    def __init__(self) -> None:
        """Create the close-price line and the MACD indicator from the strategy parameters."""
        self.dataclose = self.datas[0].close

        self.fast = self.p.fast
        self.slow = self.p.slow
        self.signal_period = self.p.signal_period

        self.macd = bt.indicators.MACD(
            self.dataclose,
            period_me1=self.fast,
            period_me2=self.slow,
            period_signal=self.signal_period,
        )

        self.order = None
        self.buyprice = None
        self.buycomm = None

    def log(self, txt: str, dt: object | None = None, doprint: bool = False) -> None:
        """Print ``txt`` prefixed by the date when printing is enabled.

        Args:
            txt: Message to print.
            dt: Date or datetime shown before the message; defaults to the current bar's date.
            doprint: Print even when the ``printlog`` parameter is false.
        """
        if self.p.printlog or doprint:  # noqa: SLF001
            dt = dt or self.datas[0].datetime.date(0)
            print(f"{dt.isoformat() if hasattr(dt, 'isoformat') else str(dt)} {txt}")

    def notify_order(self, order) -> None:
        """Update the pending-order marker and logged fills when the broker reports a status.

        Args:
            order: Backtrader order whose status changed; ``Submitted`` and ``Accepted`` are ignored.
        """
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(
                    f"BUY EXECUTED, Price: {order.executed.price:.2f}, "
                    f"Cost: {order.executed.value:.2f}, "
                    f"Comm: {order.executed.comm:.2f}"
                )
                self.buyprice = order.executed.price
                self.buycomm = order.executed.comm
            else:
                self.log(
                    f"SELL EXECUTED, Price: {order.executed.price:.2f}, "
                    f"Cost: {order.executed.value:.2f}, "
                    f"Comm: {order.executed.comm:.2f}"
                )

        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log("Order Canceled/Margin/Rejected")

        self.order = None

    def notify_trade(self, trade) -> None:
        """Log gross and net profit when a trade closes.

        Args:
            trade: Backtrader trade; ignored until ``isclosed`` is true.
        """
        if not trade.isclosed:
            return

        self.log(f"OPERATION PROFIT, GROSS: {trade.pnl:.2f}, NET: {trade.pnlcomm:.2f}")

    def next(self) -> None:
        """Evaluate the current MACD signal and submit an order when eligible."""
        self.log(f"Close: {self.dataclose[0]:.2f}")

        if self.order:
            return

        if not self.position:
            macd_hist = self.macd.macd - self.macd.signal
            if macd_hist[0] > 0:
                self.log(f"BUY CREATE, {self.dataclose[0]:.2f}")
                self.order = self.buy()
        else:
            macd_hist = self.macd.macd - self.macd.signal
            if macd_hist[0] < 0:
                self.log(f"SELL CREATE, {self.dataclose[0]:.2f}")
                self.order = self.sell()

    def stop(self) -> None:
        """Report strategy state when the backtest finishes."""
        self.log(
            f"MACD Fast: {self.p.fast}, Slow: {self.p.slow}, Signal: {self.p.signal_period}",
            doprint=True,
        )
        self.log(f"(MACD Strategy) Ending Value: {self.broker.getvalue():.2f}", doprint=True)


class EMAMACDStrategy(bt.Strategy):
    """Backtrader implementation of the MACD + EMA50 baseline strategy.

    Matches the logic in trading.baselines.macd_ema50_baseline:
    - Long entry: close > EMA50 AND bullish MACD cross
    - Long exit: bearish MACD cross
    - Short entry: close < EMA50 AND bearish MACD cross
    - Short exit: bullish MACD cross
    - Cooldown: wait >= 5 bars after any exit before next entry

    The tracked ``position`` attribute is ``0`` when flat, ``1`` when long and ``-1`` when
    short.
    """

    params = (
        ("fast", 12),
        ("slow", 26),
        ("signal_period", 9),
        ("ema50_period", 50),
        ("cooldown_bars", 5),
        ("printlog", False),
    )

    def __init__(self) -> None:
        """Create the close-price line, MACD and EMA indicators, and the cooldown settings."""
        self.dataclose = self.datas[0].close

        self.fast = self.p.fast
        self.slow = self.p.slow
        self.signal_period = self.p.signal_period
        self.ema50_period = self.p.ema50_period
        self.cooldown_bars = self.p.cooldown_bars

        self.fast_ema = bt.indicators.ExponentialMovingAverage(self.dataclose, period=self.fast)
        self.slow_ema = bt.indicators.ExponentialMovingAverage(self.dataclose, period=self.slow)
        self.ema50 = bt.indicators.ExponentialMovingAverage(
            self.dataclose, period=self.ema50_period
        )

        self.macd_line = self.fast_ema - self.slow_ema
        self.signal_line = bt.indicators.SimpleMovingAverage(
            self.macd_line, period=self.signal_period
        )

        self.order = None
        self.position = 0
        self.cooldown_counter = 0

    def log(self, txt: str, dt: object | None = None, doprint: bool = False) -> None:
        """Print ``txt`` prefixed by the date when printing is enabled.

        Args:
            txt: Message to print.
            dt: Date or datetime shown before the message; defaults to the current bar's date.
            doprint: Print even when the ``printlog`` parameter is false.
        """
        if self.p.printlog or doprint:  # noqa: SLF001
            dt = dt or self.datas[0].datetime.date(0)
            print(f"{dt.isoformat() if hasattr(dt, 'isoformat') else str(dt)} {txt}")

    def notify_order(self, order) -> None:
        """Update the pending-order marker and tracked position when the broker reports a status.

        Args:
            order: Backtrader order whose status changed; ``Submitted`` and ``Accepted`` are ignored.
        """
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(
                    f"BUY EXECUTED, Price: {order.executed.price:.2f}, "
                    f"Cost: {order.executed.value:.2f}, "
                    f"Comm: {order.executed.comm:.2f}"
                )
                self.position = 1
            else:
                self.log(
                    f"SELL EXECUTED, Price: {order.executed.price:.2f}, "
                    f"Cost: {order.executed.value:.2f}, "
                    f"Comm: {order.executed.comm:.2f}"
                )
                self.position = 0

        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log("Order Canceled/Margin/Rejected")

        self.order = None

    def next(self) -> None:
        """Evaluate the EMA and MACD crossover on the current bar and trade when eligible."""
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        if self.order:
            return

        bullish_cross = (
            self.macd_line[-1] <= self.signal_line[-1] and self.macd_line[0] > self.signal_line[0]
        )
        bearish_cross = (
            self.macd_line[-1] >= self.signal_line[-1] and self.macd_line[0] < self.signal_line[0]
        )

        if self.position == 0:
            if self.cooldown_counter == 0:
                if self.dataclose[0] > self.ema50[0] and bullish_cross:
                    self.log(f"BUY CREATE, {self.dataclose[0]:.2f}")
                    self.order = self.buy()
                    self.position = 1
                elif self.dataclose[0] < self.ema50[0] and bearish_cross:
                    self.log(f"SELL CREATE, {self.dataclose[0]:.2f}")
                    self.order = self.sell()
                    self.position = -1

        elif self.position == 1 and bearish_cross:
            self.log(f"EXIT LONG CREATE, {self.dataclose[0]:.2f}")
            self.order = self.close()
            self.position = 0
            self.cooldown_counter = self.cooldown_bars

        if self.position == -1 and bullish_cross:
            self.log(f"EXIT SHORT CREATE, {self.dataclose[0]:.2f}")
            self.order = self.close()
            self.position = 0
            self.cooldown_counter = self.cooldown_bars
