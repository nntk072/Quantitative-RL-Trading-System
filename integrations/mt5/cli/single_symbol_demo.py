"""Single-symbol MT5 demo application.

This script provides the fastest path to see a first signal from the trading system.
It is designed for onboarding and quick testing with a single symbol.

Usage:
    # Paper trading mode (default) - logs signals only, no orders
    DEMO_SYMBOL=EURUSD PAPER_TRADING=true python demo_trading.py

    # With custom parameters
    DEMO_SYMBOL=US100.cash DEMO_LOT_SIZE=0.5 PAPER_TRADING=true python demo_trading.py

The single-symbol crossover demo has no training-equivalent account guardrails;
``PAPER_TRADING=false`` is rejected before connecting to MT5.
"""

import argparse
import os
import sched
import threading
import time

import MetaTrader5 as mt5
from dotenv import load_dotenv
from loguru import logger

from integrations.mt5.domain import CrossOverStrategy, MT5Data, MT5Trader
from integrations.mt5.domain.mt5_connection import ensure_mt5_logged_in
from integrations.mt5.logging_config import configure_logging
from integrations.mt5.robot.cross_over_robot import CrossOverRobot

load_dotenv()
configure_logging()

terminal_path = os.getenv("MT5_TERMINAL_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")
login = os.getenv("LOGIN", "")
password = os.getenv("PASSWORD", "")
server = os.getenv("SERVER", "")
symbol = os.getenv("DEMO_SYMBOL", "EURUSD")
lot_size = float(os.getenv("DEMO_LOT_SIZE", "0.1"))
paper_trading = os.getenv("PAPER_TRADING", "true").strip().lower() != "false"

logger.info("=" * 60)
logger.info("DEMO TRADING SYSTEM - Quickstart")
logger.info("=" * 60)
logger.info(f"Symbol: {symbol}")
logger.info(f"Lot size: {lot_size}")
logger.info(f"Paper trading: {paper_trading}")
logger.info("=" * 60)

_cross_over_robot: CrossOverRobot | None = None


def get_robot() -> CrossOverRobot:
    """Return the shared robot, creating it on first call after logging in to MT5.

    Creation logs in through ``ensure_mt5_logged_in``, builds an H1 ``MT5Data``
    for ``symbol``, a ``CrossOverStrategy`` on that data, an ``MT5Trader``, and
    the ``CrossOverRobot``. Later calls return the same instance.

    Returns:
        The shared ``CrossOverRobot``.

    Raises:
        RuntimeError: If ``PAPER_TRADING`` is false. The check runs before any MT5 call.
        RuntimeError: Raised by ``ensure_mt5_logged_in`` if the terminal fails to
            initialize or the login is rejected.
        ValueError: Raised by ``ensure_mt5_logged_in`` if ``LOGIN`` is not an integer.
    """
    global _cross_over_robot

    if _cross_over_robot is None:
        if not paper_trading:
            raise RuntimeError(
                "single-symbol crossover demo is paper-only until training-equivalent "
                "account-loss guardrails are available"
            )
        ensure_mt5_logged_in(
            login=login,
            password=password,
            server=server,
            terminal_path=terminal_path,
        )

        eurusd_h1_data = MT5Data(symbol, mt5.TIMEFRAME_H1)
        cross_over_strategy = CrossOverStrategy(eurusd_h1_data)
        mt5_trader = MT5Trader()
        _cross_over_robot = CrossOverRobot(
            lot_size, mt5_trader, cross_over_strategy, paper_trading=paper_trading
        )

    return _cross_over_robot


scheduler = sched.scheduler(time.time, time.sleep)


def run_job() -> None:
    """Run one scheduled robot cycle and log failures without stopping the scheduler."""
    try:
        logger.info("Running scheduled trade cycle...")
        robot = get_robot()
        robot.trade()
        logger.info("Trade cycle completed.")
    except Exception as e:
        logger.exception(f"Scheduled job failed: {e}")


def schedule_hourly() -> None:
    """Run a trade cycle and schedule the next one after sixty minutes."""
    run_job()
    scheduler.enter(60 * 60, 1, schedule_hourly)


def start_scheduler() -> None:
    """Start the hourly scheduler in a daemon thread.

    The first cycle is queued at zero delay. The thread does not keep the process alive.

    Returns:
        The started daemon thread. The annotation is ``None``, so callers should
        not depend on the value.
    """
    scheduler.enter(0, 1, schedule_hourly)
    t = threading.Thread(target=scheduler.run, daemon=True)
    t.start()
    return t  # type: ignore[return-value]


def main() -> None:
    """Run one cycle and exit with ``--once``. Otherwise run one cycle, then schedule hourly cycles.

    Without ``--once``, the process blocks until Ctrl+C.
    """
    parser = argparse.ArgumentParser(description="Run the single-symbol MT5 demo.")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit.")
    args = parser.parse_args()

    if args.once:
        logger.info("Running one trade cycle...")
        run_job()
        return

    logger.info("Starting scheduler (every 60 minutes)...")
    logger.info("Press Ctrl+C to stop.")

    logger.info("Running initial trade cycle...")
    run_job()
    start_scheduler()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down scheduler...")


if __name__ == "__main__":
    main()
