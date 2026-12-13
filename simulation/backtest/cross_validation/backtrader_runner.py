"""Standalone Backtrader runner using the cross-validation strategies.

This module exposes ``run_backtest`` for ad-hoc use, but the recommended
entrypoint is ``python -m simulation.backtest.cross_validation.run`` which
runs both engines and compares them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import backtrader as bt
import pandas as pd

from .strategies.cross_over import CrossOverStrategy
from .strategies.signal_following import SignalFollowingStrategy
from .utils.data_loader import load_data_from_csv


def run_backtest(
    data_feed: bt.feeds.DataBase,
    strategy: type[bt.Strategy] = CrossOverStrategy,
    **kwargs: Any,
) -> bt.Cerebro:
    """Run ``strategy`` on ``data_feed`` in Backtrader and print summary statistics.

    Uses 100,000 starting cash and 0.1% commission, attaches Sharpe, drawdown, returns and
    trade analyzers, prints their results, and opens a candlestick plot.

    Args:
        data_feed: Backtrader data feed to add to the engine.
        strategy: Strategy class to run.
        **kwargs: Parameters forwarded to ``cerebro.addstrategy``.

    Returns:
        The ``bt.Cerebro`` instance after the run, for inspecting analyzers or portfolio value.
    """
    cerebro = bt.Cerebro()
    cerebro.adddata(data_feed)
    cerebro.addstrategy(strategy, **kwargs)
    cerebro.broker.setcash(100_000.0)
    cerebro.broker.setcommission(commission=0.001)
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

    print(f"Starting Portfolio Value: {cerebro.broker.getvalue():.2f}")
    results = cerebro.run()
    print(f"Final Portfolio Value: {cerebro.broker.getvalue():.2f}")

    strat = results[0]
    print("Sharpe Ratio:", strat.analyzers.sharpe.get_analysis().get("sharperatio"))
    print("DrawDown:", strat.analyzers.drawdown.get_analysis().get("max", {}).get("drawdown"))
    print("Return:", strat.analyzers.returns.get_analysis().get("rtot"))

    trade_analysis = strat.analyzers.trades.get_analysis()
    print("==== Trade Analysis ====")
    print(f"Total Trades: {trade_analysis.get('total', {}).get('total', 0)}")
    print(f"Won: {trade_analysis.get('won', {}).get('total', 0)}")
    print(f"Lost: {trade_analysis.get('lost', {}).get('total', 0)}")
    won = trade_analysis.get("won", {}).get("total", 0)
    total = trade_analysis.get("total", {}).get("total", 0)
    if won and total:
        print(f"Win Rate: {won / total * 100:.2f}%")

    cerebro.plot(style="candlestick")
    return cerebro


def main(argv: list[str] | None = None) -> int:
    """Run a single Backtrader backtest from a local CSV file.

    The ``macd`` and ``ema_macd`` choices both run the signal-following strategy with
    actions from ``trading.baselines.macd_ema50_baseline``; ``crossover`` uses the
    moving-average crossover strategy.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        Process exit code, always ``0`` on success.

    Raises:
        SystemExit: If the file given by ``--data-path`` does not exist.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Run a single backtrader backtest.")
    parser.add_argument("--data-path", required=True, help="Path to a local CSV data file")
    parser.add_argument(
        "--strategy",
        default="crossover",
        choices=["crossover", "macd", "ema_macd"],
        help="Strategy to run",
    )
    parser.add_argument("--ma-short", type=int, default=20)
    parser.add_argument("--ma-long", type=int, default=50)
    args = parser.parse_args(argv)

    path = Path(args.data_path)
    if not path.exists():
        raise SystemExit(f"Data file not found: {path}")

    data_feed = load_data_from_csv(path)

    strategy_map: dict[str, type[bt.Strategy]] = {
        "crossover": CrossOverStrategy,
        "macd": SignalFollowingStrategy,
        "ema_macd": SignalFollowingStrategy,
    }
    strategy_cls = strategy_map[args.strategy]

    if args.strategy in ("macd", "ema_macd"):
        from trading.baselines import macd_ema50_baseline

        bars = pd.DataFrame(data_feed.dataname)
        if not isinstance(bars.index, pd.DatetimeIndex):
            bars.index = pd.to_datetime(bars.index)
        actions = macd_ema50_baseline(bars)
        run_backtest(
            data_feed,
            strategy=strategy_cls,
            actions=actions,
            printlog=True,
        )
    else:
        run_backtest(
            data_feed,
            strategy=strategy_cls,
            ma_short_period=args.ma_short,
            ma_long_period=args.ma_long,
            printlog=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
