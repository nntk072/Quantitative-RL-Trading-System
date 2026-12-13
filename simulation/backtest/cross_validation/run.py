"""CLI entrypoint for engine cross-validation.

Runs the custom event-driven engine (simulation.backtest) and
backtrader on identical data/signals and prints a diff report.

Usage:
    python -m simulation.backtest.cross_validation.run [--data-path DATA_PATH] [--tolerance TOLERANCE]
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import backtrader as bt
import pandas as pd

from simulation.backtest import run_backtest
from trading.execution import CostModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class _SignalFeed(bt.feeds.PandasData):
    """Pandas feed that exposes the precomputed ``signal`` column as a Backtrader line."""

    lines = ("signal",)
    params = (("signal", "signal"),)


class _DelayedSignalStrategy(bt.Strategy):
    """Execute a precomputed action at the custom engine's next bar open."""

    params = (("last_bar", 0),)

    def __init__(self) -> None:
        """Start with no pending order."""
        self.order = None

    def notify_order(self, order: bt.Order) -> None:
        """Release the pending-order marker when Backtrader finishes an order.

        Args:
            order: Order whose latest broker status was delivered.
        """
        if order.status not in (order.Submitted, order.Accepted):
            self.order = None

    def next(self) -> None:
        """Apply the close-observed signal and reserve final-close liquidation."""
        if self.order is not None:
            return
        if len(self) > self.p.last_bar:
            return
        if len(self) == self.p.last_bar:
            if self.position:
                self.order = self.close()
            return
        if len(self) < 2:
            return
        # The custom runner's observation at decision bar ``i`` ends at
        # ``i - 1``. Read the same causal signal in Backtrader before its
        # next-open market order; using signal[0] here advances the action by
        # one bar relative to the custom path.
        action = int(self.data.signal[-1])
        if action == 2 and self.position:
            self.order = self.close()
        elif action == 1 and not self.position:
            self.order = self.buy(size=1)
        elif action == -1 and not self.position:
            self.order = self.sell(size=1)
        elif len(self) == self.p.last_bar and self.position:
            self.order = self.close()


def _crossover_actions(close: pd.Series) -> pd.Series:
    """Encode 20/50-bar SMA crossovers as discrete actions.

    Args:
        close: Close prices indexed by bar time.

    Returns:
        Integer series aligned to ``close``: ``1`` where the short SMA crosses above the long
        SMA (previous difference ``<= 0``, current ``> 0``), ``2`` where it crosses below
        (previous ``>= 0``, current ``< 0``), otherwise ``0``. Bars before both SMAs
        have 50 observations are ``0``.
    """
    short = close.rolling(20, min_periods=20).mean()
    long = close.rolling(50, min_periods=50).mean()
    previous_difference = (short - long).shift(1)
    difference = short - long
    actions = pd.Series(0, index=close.index, dtype="int64")
    actions.loc[(difference > 0) & (previous_difference <= 0)] = 1
    actions.loc[(difference < 0) & (previous_difference >= 0)] = 2
    return actions


def load_data(data_path: str | Path) -> pd.DataFrame:
    """Load an OHLCV CSV into a DataFrame through the Backtrader data loader.

    Args:
        data_path: CSV file path.

    Returns:
        Frame indexed by datetime with at least ``open``, ``high``, ``low``, ``close`` and
        ``volume`` columns.

    Raises:
        FileNotFoundError: If ``data_path`` does not exist.
        ValueError: If the loaded frame is empty or lacks a required column.
    """
    from .utils.data_loader import load_data_from_csv

    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data_feed = load_data_from_csv(path)
    df = pd.DataFrame(data_feed.dataname)
    if df.empty:
        raise ValueError(f"No data loaded from {data_path}")

    required_cols = ["open", "high", "low", "close", "volume"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in data")

    return df


def run_backtrader_engine(
    df: pd.DataFrame,
    tolerance: float = 0.01,
    *,
    actions: pd.Series | None = None,
) -> dict[str, Any]:
    """Run Backtrader on the same precomputed action trace as the custom engine.

    Appends three copies of the final close as extra quote bars so a position opened on the
    last source bar can be closed and filled at that close, matching the custom engine's
    data-end liquidation. Market orders execute at the next bar open (close-on-close
    disabled); the strategy reads ``signal[-1]``, the prior bar's action, to match the
    custom runner's observation lag.

    Args:
        df: OHLCV frame indexed by bar time.
        tolerance: Unused; kept for call compatibility with the CLI.
        actions: Action series aligned exactly to ``df.index``; ``None`` derives SMA
            crossover actions from ``df["close"]``.

    Returns:
        Dict with ``engine``, ``trade_count`` (closed trades), ``trade_count_opened``,
        ``open_position_size``, ``total_pnl`` (final value minus 100,000) and
        ``max_drawdown`` as a fraction.

    Raises:
        ValueError: If ``actions`` does not align exactly with ``df.index``.
    """
    del tolerance  # Kept for call compatibility with the CLI.
    action_series = _crossover_actions(df["close"]) if actions is None else actions
    if not action_series.index.equals(df.index):
        raise ValueError("Cross-validation actions must align exactly with bar timestamps")
    # Duplicate the final close as the next bar's open so a terminal liquidation
    # can execute at the same price the custom engine uses at data end.
    final_quote = df.iloc[[-1]].copy()
    final_price = float(df.iloc[-1]["close"])
    final_quote.loc[:, ["open", "high", "low", "close"]] = final_price
    final_quote.loc[:, "signal"] = 0
    index = pd.DatetimeIndex(df.index)
    median_interval = index.to_series().diff().dropna().median()
    interval = (
        pd.Timedelta(minutes=1)
        if pd.isna(median_interval) or pd.Timedelta(median_interval) <= pd.Timedelta(0)
        else pd.Timedelta(median_interval)
    )
    liquidation_quotes = []
    for offset in range(1, 4):
        quote = final_quote.copy()
        quote.index = pd.DatetimeIndex([df.index[-1] + offset * interval])
        liquidation_quotes.append(quote)
    feed_bars = pd.concat([df.assign(signal=action_series), *liquidation_quotes])

    cerebro = bt.Cerebro()
    cerebro.adddata(_SignalFeed(dataname=feed_bars))
    # Backtrader updates market orders after the strategy callback. Two
    # additional callbacks let it observe a position opened on the final
    # source bar, submit its close, and execute that close on the next quote.
    cerebro.addstrategy(_DelayedSignalStrategy, last_bar=len(df) + 2)
    cerebro.broker.setcash(100000.0)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.broker.set_coc(False)
    results = cerebro.run()
    strat = results[0]

    trade_analysis = strat.analyzers.trades.get_analysis()
    trade_totals = trade_analysis.get("total", {})
    total_trades = trade_totals.get("closed", 0)
    dd_analysis = strat.analyzers.drawdown.get_analysis()
    max_drawdown = dd_analysis.get("max", {}).get("drawdown", 0.0) / 100.0

    return {
        "engine": "backtrader",
        "trade_count": int(total_trades),
        "trade_count_opened": int(trade_totals.get("total", 0)),
        "open_position_size": float(strat.position.size),
        "total_pnl": float(cerebro.broker.getvalue() - 100000.0),
        "max_drawdown": float(max_drawdown),
    }


def run_custom_engine(
    df: pd.DataFrame,
    tolerance: float = 0.01,
    *,
    actions: pd.Series | None = None,
) -> dict[str, Any]:
    """Run the event-driven backtest on the shared precomputed action trace.

    Uses zero spread and slippage, one lot, 100,000 initial balance, one-bar observation
    window, hold on zero, exit action ``2``, and overnight blocking disabled.

    Args:
        df: OHLCV frame indexed by bar time.
        tolerance: Unused; kept for call compatibility with the CLI.
        actions: Action series aligned exactly to ``df.index``; ``None`` derives SMA
            crossover actions from ``df["close"]``.

    Returns:
        Dict with ``engine``, ``trade_count`` (completed positions), ``total_pnl`` (final
        equity minus 100,000) and ``max_drawdown`` as a fraction of running peak equity.

    Raises:
        ValueError: If ``actions`` does not align exactly with ``df.index``.
    """
    del tolerance  # Kept for call compatibility with the CLI.
    action_series = _crossover_actions(df["close"]) if actions is None else actions
    if not action_series.index.equals(df.index):
        raise ValueError("Cross-validation actions must align exactly with bar timestamps")
    features = pd.DataFrame({"signal": action_series}, index=df.index)
    result = run_backtest(
        bars=df,
        features=features,
        policy=lambda observation: (
            int(observation["sequence"][-1, 0])
            if isinstance(observation, dict)
            else int(observation[-1, 0])
        ),
        obs_window=1,
        cost_model=CostModel(spread_points=0.0, slippage_points=0.0),
        initial_balance=100000.0,
        lots=1.0,
        hold_on_zero=True,
        exit_action=2,
        block_overnight=False,
    )
    trade_count = int(result["trades"].get("position_complete", pd.Series(dtype=bool)).sum())
    equity = result["equity"]
    max_drawdown = 0.0 if equity.empty else float((1.0 - equity / equity.cummax()).max())
    return {
        "engine": "custom",
        "trade_count": trade_count,
        "total_pnl": float(result["account"].equity - 100000.0),
        "max_drawdown": max_drawdown,
    }


def compare_results(
    backtrader_result: dict[str, Any], custom_result: dict[str, Any], tolerance: float = 0.01
) -> dict[str, Any]:
    """Compare the two engines' trade count, PnL and drawdown.

    Trade counts must match exactly. PnL and drawdown pass when their absolute difference is
    at most ``tolerance`` times the Backtrader value plus a small absolute epsilon (1e-6 for
    PnL, 1e-10 for drawdown); the comparison is inclusive.

    Args:
        backtrader_result: Result dict from :func:`run_backtrader_engine`.
        custom_result: Result dict from :func:`run_custom_engine`.
        tolerance: Relative tolerance applied to PnL and drawdown.

    Returns:
        Dict with the two inputs under ``backtrader`` and ``custom`` and an ``agreement``
        dict of match flags, differences, tolerances and ``overall_pass``.
    """
    comparison = {
        "backtrader": backtrader_result,
        "custom": custom_result,
        "agreement": {},
    }

    trade_count_match = backtrader_result["trade_count"] == custom_result["trade_count"]
    comparison["agreement"]["trade_count_match"] = trade_count_match
    comparison["agreement"]["trade_count_diff"] = (
        backtrader_result["trade_count"] - custom_result["trade_count"]
    )

    pnl_diff = abs(backtrader_result["total_pnl"] - custom_result["total_pnl"])
    pnl_tolerance = tolerance * abs(backtrader_result["total_pnl"])
    pnl_within_tolerance = pnl_diff <= pnl_tolerance + 1e-6
    comparison["agreement"]["pnl_within_tolerance"] = pnl_within_tolerance
    comparison["agreement"]["pnl_diff"] = pnl_diff
    comparison["agreement"]["pnl_tolerance"] = pnl_tolerance

    dd_diff = abs(backtrader_result["max_drawdown"] - custom_result["max_drawdown"])
    dd_tolerance = tolerance * abs(backtrader_result["max_drawdown"])
    dd_within_tolerance = dd_diff <= dd_tolerance + 1e-10
    comparison["agreement"]["max_drawdown_within_tolerance"] = dd_within_tolerance
    comparison["agreement"]["max_drawdown_diff"] = dd_diff
    comparison["agreement"]["max_drawdown_tolerance"] = dd_tolerance

    overall_pass = trade_count_match and pnl_within_tolerance and dd_within_tolerance
    comparison["agreement"]["overall_pass"] = overall_pass

    return comparison


def print_report(comparison: dict[str, Any]) -> None:
    """Print the engine comparison to standard output.

    Args:
        comparison: Result of :func:`compare_results`.
    """
    print("=" * 60)
    print("ENGINE CROSS-VALIDATION REPORT")
    print("=" * 60)

    bt = comparison["backtrader"]
    custom = comparison["custom"]
    agree = comparison["agreement"]

    print("\nBacktrader Engine:")
    print(f"  Trade Count: {bt['trade_count']}")
    print(f"  Total PnL: ${bt['total_pnl']:.2f}")
    print(f"  Max Drawdown: {bt['max_drawdown']:.2%}")

    print("\nCustom Engine:")
    print(f"  Trade Count: {custom['trade_count']}")
    print(f"  Total PnL: ${custom['total_pnl']:.2f}")
    print(f"  Max Drawdown: {custom['max_drawdown']:.2%}")

    print("\nAgreement Analysis:")
    print(f"  Trade Count Match: {'✓ PASS' if agree['trade_count_match'] else '✗ FAIL'}")
    if not agree["trade_count_match"]:
        print(f"    Difference: {agree['trade_count_diff']}")

    print(f"  PnL within tolerance: {'✓ PASS' if agree['pnl_within_tolerance'] else '✗ FAIL'}")
    if not agree["pnl_within_tolerance"]:
        print(
            f"    Difference: ${agree['pnl_diff']:.2f} (tolerance: ${agree['pnl_tolerance']:.2f})"
        )

    print(
        f"  Max Drawdown within tolerance: {'✓ PASS' if agree['max_drawdown_within_tolerance'] else '✗ FAIL'}"
    )
    if not agree["max_drawdown_within_tolerance"]:
        print(
            f"    Difference: {agree['max_drawdown_diff']:.2%} (tolerance: {agree['max_drawdown_tolerance']:.2%})"
        )

    print(f"\n{'✓ OVERALL PASS' if agree['overall_pass'] else '✗ OVERALL FAIL'}")
    print("=" * 60)


def main() -> None:
    """Run the Backtrader/custom-engine crossover comparison CLI."""
    parser = argparse.ArgumentParser(
        description="Run engine cross-validation comparing backtrader and custom engines"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/US100.cash_M1_202412300105_202610162349.csv",
        help="Path to CSV data file (default: US100 M1 data)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        help="Tolerance for PnL and drawdown comparison (default: 0.01, 1 percent)",
    )
    parser.add_argument("--json-output", type=str, default=None, help="Path to save JSON report")

    args = parser.parse_args()

    try:
        log.info(f"Loading data from: {args.data_path}")
        df = load_data(args.data_path)
        log.info(f"Loaded {len(df)} bars")

        actions = _crossover_actions(df["close"])
        log.info("Running backtrader engine...")
        bt_result = run_backtrader_engine(df, args.tolerance, actions=actions)

        log.info("Running custom engine...")
        custom_result = run_custom_engine(df, args.tolerance, actions=actions)

        comparison = compare_results(bt_result, custom_result, args.tolerance)

        print_report(comparison)

        if args.json_output:
            with open(args.json_output, "w") as f:
                json.dump(comparison, f, indent=2)
            log.info(f"Report saved to: {args.json_output}")

        if comparison["agreement"]["overall_pass"]:
            sys.exit(0)
        else:
            sys.exit(1)

    except Exception as e:
        log.exception(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
