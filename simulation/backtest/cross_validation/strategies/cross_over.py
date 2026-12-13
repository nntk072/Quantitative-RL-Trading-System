import backtrader as bt


class CrossOverStrategy(bt.Strategy):
    """A Backtrader implementation of the CrossOver strategy.

    This strategy generates buy signals when the 20-period moving average crosses above
    the 50-period moving average, and sell signals when the 20-period moving average
    crosses below the 50-period moving average.
    """

    params = (
        ("ma_short_period", 20),
        ("ma_long_period", 50),
        ("printlog", False),
    )

    def __init__(self) -> None:
        """Create the close line, the two moving averages with their crossover, and a MACD."""
        self.dataclose = self.datas[0].close

        self.ma_short = bt.indicators.SimpleMovingAverage(
            self.dataclose,
            period=self.p.ma_short_period,
        )
        self.ma_long = bt.indicators.SimpleMovingAverage(
            self.dataclose,
            period=self.p.ma_long_period,
        )

        self.macd = bt.indicators.MACD(
            self.dataclose, period_me1=12, period_me2=26, period_signal=9
        )

        self.order = None
        self.buyprice = None
        self.buycomm = None

        self.crossover = bt.indicators.CrossOver(self.ma_short, self.ma_long)

    def log(self, txt: str, dt: object | None = None, doprint: bool = False) -> None:
        """Print ``txt`` prefixed by the date when printing is enabled.

        Args:
            txt: Message to print.
            dt: Date or datetime shown before the message; defaults to the current bar's date.
            doprint: Print even when the ``printlog`` parameter is false.
        """
        if self.params.printlog or doprint:  # type: ignore[attr-defined]
            dt = dt or self.datas[0].datetime.date(0)
            print(f"{dt.isoformat() if hasattr(dt, 'isoformat') else str(dt)} {txt}")

    def notify_order(self, order) -> None:
        """Log fills and clear the pending order when the broker reports a final status.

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
        """Evaluate the latest bar and submit a crossover order when eligible."""
        self.log(f"Close: {self.dataclose[0]:.2f}")

        if self.order:
            return

        if not self.position:
            if self.crossover > 0:
                self.log(f"BUY CREATE, {self.dataclose[0]:.2f}")
                self.order = self.buy()

        else:
            if self.crossover < 0:
                self.log(f"SELL CREATE, {self.dataclose[0]:.2f}")
                self.order = self.sell()

    def stop(self) -> None:
        """Report final strategy state after the backtest ends."""
        self.log(
            f"MA Short Period: {self.p.ma_short_period}, MA Long Period: {self.p.ma_long_period}",
            doprint=True,
        )
        self.log(f"(MA Strategy) Ending Value: {self.broker.getvalue():.2f}", doprint=True)
