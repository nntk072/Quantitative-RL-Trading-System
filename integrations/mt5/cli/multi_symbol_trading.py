"""Multi-symbol MetaTrader application: select volatile symbols and run the robot on a schedule.

Importing this module runs ``load_dotenv()`` and ``configure_logging()``, and
reads the environment variables below into module constants. Configuration
comes from the environment: ``MT5_TERMINAL_PATH``, ``LOGIN``, ``PASSWORD``,
``SERVER``, ``TRADING_INTERVAL_MINUTES`` (default 60), ``MAX_SYMBOLS`` (default
2), ``STRATEGY_TYPE`` (``crossover``, ``smc``, ``trend_breakout``, or
``combined``; the default is ``combined``), and ``PAPER_TRADING`` (anything but
``false`` means paper). Symbols and volatility settings come from
``config/symbols_config.yaml``.

Only paper trading is allowed. ``initialize_trading_system`` raises when
``PAPER_TRADING`` is false.
"""

import argparse
import os
import sched
import threading
import time
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5
import yaml
from dotenv import load_dotenv
from loguru import logger

from integrations.mt5.adapters import TradingStrategy
from integrations.mt5.domain import MT5Trader
from integrations.mt5.domain.data_sources.mt5_data import MT5Data
from integrations.mt5.domain.multi_symbol_manager import MultiSymbolManager
from integrations.mt5.domain.risk_manager import RiskManager
from integrations.mt5.domain.strategies.combined_strategy import CombinedStrategy
from integrations.mt5.domain.strategies.cross_over_strategy import CrossOverStrategy
from integrations.mt5.domain.strategies.smc_strategy import SMCStrategy
from integrations.mt5.domain.strategies.trend_breakout_strategy import TrendBreakoutStrategy
from integrations.mt5.domain.volatility_analyzer import VolatilityAnalyzer
from integrations.mt5.logging_config import configure_logging
from integrations.mt5.robot.multi_symbol_robot import MultiSymbolRobot

load_dotenv()
configure_logging()

TERMINAL_PATH = os.getenv("MT5_TERMINAL_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")
LOGIN = os.getenv("LOGIN", "")
PASSWORD = os.getenv("PASSWORD", "")
SERVER = os.getenv("SERVER", "")

TRADING_INTERVAL_MINUTES = int(os.getenv("TRADING_INTERVAL_MINUTES", "60"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "2"))
STRATEGY_TYPE = os.getenv("STRATEGY_TYPE", "combined")
PAPER_TRADING = os.getenv("PAPER_TRADING", "true").strip().lower() != "false"


def load_config() -> dict[str, Any]:
    """Load ``config/symbols_config.yaml`` from the repository root.

    Returns:
        Parsed YAML mapping. Empty when the file is missing or empty.
    """
    repository_root = Path(__file__).resolve().parents[3]
    config_path = repository_root / "config" / "symbols_config.yaml"

    if not config_path.exists():
        logger.warning(f"Config file not found: {config_path}")
        return {}

    with open(config_path) as f:
        config = yaml.safe_load(f) or {}

    return config


def get_symbol_candidates(config: dict[str, Any]) -> list[str]:
    """Collect the unique symbols from every list-valued ``symbol_categories`` entry.

    Non-list category values are ignored. The first occurrence of each symbol
    sets its position, so the order follows the category order in the config.

    Args:
        config: Parsed symbols configuration.

    Returns:
        De-duplicated symbol names, in first-seen order. Empty when the config
        has no ``symbol_categories``.
    """
    candidates = []

    if "symbol_categories" in config:
        categories = config["symbol_categories"]

        for _, symbols in categories.items():
            if isinstance(symbols, list):
                candidates.extend(symbols)

    candidates = list(dict.fromkeys(candidates))

    return candidates


def select_volatile_symbols(candidates: list[str], max_symbols: int = 3) -> list[str]:
    """Pick the most volatile candidates, or fall back to the first candidates on error.

    Reads ``volatility_config.min_volatility_threshold`` (default 0.5) from the
    config, then calls ``VolatilityAnalyzer.select_top_volatile_symbols``. If the
    analysis raises, the error is logged and the first ``max_symbols`` candidates
    are returned unranked, with no volatility check. The robot then trades them.

    Args:
        candidates: Candidate symbols, in preference order.
        max_symbols: Maximum number of symbols to return.

    Returns:
        Selected symbols. The list is empty when no candidate meets the threshold,
        and ``initialize_trading_system`` then raises.
    """
    logger.info(f"Analyzing volatility for {len(candidates)} symbol candidates...")

    try:
        analyzer = VolatilityAnalyzer(
            login=LOGIN, server=SERVER, password=PASSWORD, terminal_path=TERMINAL_PATH
        )

        config = load_config()
        volatility_config = config.get("volatility_config", {})
        min_threshold = volatility_config.get("min_volatility_threshold", 0.5)

        selected = analyzer.select_top_volatile_symbols(
            symbols=candidates, max_symbols=max_symbols, min_volatility_threshold=min_threshold
        )

        return selected

    except Exception as e:
        logger.exception(f"Error selecting volatile symbols: {e}")
        return candidates[:max_symbols]


def create_strategy(data_source: MT5Data, strategy_type: str) -> TradingStrategy:
    """Instantiate the strategy named by ``strategy_type`` for one data source.

    Args:
        data_source: Data source the strategy reads.
        strategy_type: One of ``"crossover"``, ``"smc"``, ``"trend_breakout"``, or
            ``"combined"``. Any other value logs a warning and selects ``combined``.

    Returns:
        A strategy instance.
    """
    if strategy_type == "crossover":
        return CrossOverStrategy(data_source)
    elif strategy_type == "smc":
        return SMCStrategy(data_source)
    elif strategy_type == "trend_breakout":
        return TrendBreakoutStrategy(data_source)
    elif strategy_type == "combined":
        return CombinedStrategy(data_source)
    else:
        logger.warning(f"Unknown strategy type: {strategy_type}, using combined")
        return CombinedStrategy(data_source)


def initialize_trading_system() -> MultiSymbolRobot:
    """Build the symbol manager, strategies, risk manager, trader, and robot from configuration.

    Steps: read the candidates, select volatile symbols, create the symbol
    manager on the configured timeframe, refresh volatility metrics, create one
    strategy per symbol that has a data source, then build the risk manager
    (``trading_config`` keys ``risk_per_symbol`` and ``max_total_risk``, with
    fallbacks of 0.02 and 0.05) and the robot in the ``PAPER_TRADING`` mode.

    Returns:
        A configured ``MultiSymbolRobot`` in paper mode.

    Raises:
        RuntimeError: If ``PAPER_TRADING`` is false. Live trading is not available
            until training-equivalent account-loss guardrails exist.
        ValueError: If the config lists no symbol candidates, or no symbols are selected.
    """
    if not PAPER_TRADING:
        raise RuntimeError(
            "multi-symbol trading is paper-only until training-equivalent "
            "account-loss guardrails are available"
        )

    logger.info("=" * 80)
    logger.info("INITIALIZING LIVE TRADING SYSTEM")
    logger.info("=" * 80)

    config = load_config()

    candidates = get_symbol_candidates(config)
    if not candidates:
        logger.error("No symbol candidates found in config")
        raise ValueError("No symbols configured")

    logger.info(f"Found {len(candidates)} symbol candidates")

    selected_symbols = select_volatile_symbols(candidates, MAX_SYMBOLS)
    if not selected_symbols:
        logger.error("No symbols selected")
        raise ValueError("Failed to select symbols")

    logger.info(f"Selected {len(selected_symbols)} symbols: {selected_symbols}")

    volatility_config = config.get("volatility_config", {})
    timeframe_str = volatility_config.get("timeframe", "H1")
    timeframe_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    timeframe = timeframe_map.get(timeframe_str, mt5.TIMEFRAME_H1)

    symbol_manager = MultiSymbolManager(
        login=LOGIN,
        server=SERVER,
        password=PASSWORD,
        terminal_path=TERMINAL_PATH,
        symbols=selected_symbols,
        timeframe=timeframe,
    )

    analyzer = VolatilityAnalyzer(
        login=LOGIN, server=SERVER, password=PASSWORD, terminal_path=TERMINAL_PATH
    )
    symbol_manager.update_volatility_metrics(analyzer)

    strategies: dict[str, TradingStrategy] = {}
    for symbol in selected_symbols:
        data_source = symbol_manager.get_data_source(symbol)
        if data_source:
            strategies[symbol] = create_strategy(data_source, STRATEGY_TYPE)
            logger.info(f"Created {STRATEGY_TYPE} strategy for {symbol}")

    trading_config = config.get("trading_config", {})
    risk_per_symbol = trading_config.get("risk_per_symbol", 0.02)
    max_total_risk = trading_config.get("max_total_risk", 0.05)

    risk_manager = RiskManager(risk_per_symbol=risk_per_symbol, max_total_risk=max_total_risk)

    trader = MT5Trader()

    robot = MultiSymbolRobot(
        symbol_manager=symbol_manager,
        trader=trader,
        strategies=strategies,
        risk_manager=risk_manager,
        paper_trading=PAPER_TRADING,
    )

    logger.info("=" * 80)
    logger.info("TRADING SYSTEM INITIALIZED")
    logger.info("=" * 80)
    logger.info(f"Symbols: {selected_symbols}")
    logger.info(f"Strategy: {STRATEGY_TYPE}")
    logger.info(f"Trading interval: {TRADING_INTERVAL_MINUTES} minutes")
    logger.info(f"Risk per symbol: {risk_per_symbol * 100}%")
    logger.info(f"Max total risk: {max_total_risk * 100}%")
    logger.info(f"Paper trading: {PAPER_TRADING}")
    logger.info("=" * 80)

    return robot


class TradingSystem:
    """Own the robot instance and the scheduler that runs its trading cycles."""

    def __init__(self) -> None:
        """Create an empty system with a ``sched`` scheduler on wall-clock time."""
        self.robot_instance: MultiSymbolRobot | None = None
        self.scheduler = sched.scheduler(time.time, time.sleep)

    def run_trading_cycle(self) -> None:
        """Run one robot cycle and log its status.

        Logs an error and returns when the robot is not initialized. Exceptions
        are logged and not raised, so the scheduler keeps running.
        """
        try:
            logger.info("=" * 80)
            logger.info(f"Starting trading cycle at {time.strftime('%Y-%m-%d %H:%M:%S')}")
            logger.info("=" * 80)

            if self.robot_instance is None:
                logger.error("Robot not initialized")
                return

            self.robot_instance.trade()

            status = self.robot_instance.get_status()
            logger.info(
                f"Status: {status['total_positions']} positions, "
                f"Total P/L: ${status['total_profit']:.2f}"
            )

            logger.info("Trading cycle completed")
            logger.info("=" * 80)

        except Exception as e:
            logger.exception(f"Error in trading cycle: {e}")

    def schedule_trading(self) -> None:
        """Run one cycle, then queue the next one ``TRADING_INTERVAL_MINUTES`` later.

        The next run is queued after the current cycle finishes, so a slow cycle
        delays every later cycle.
        """
        self.run_trading_cycle()
        self.scheduler.enter(TRADING_INTERVAL_MINUTES * 60, 1, self.schedule_trading)

    def start_scheduler(self) -> None:
        """Start the scheduler loop in a daemon thread.

        The first cycle is queued at zero delay. The thread is marked daemon, so
        it does not keep the process alive.

        Returns:
            The started daemon thread. The annotation is ``None``, so callers
            should not depend on the value.
        """
        self.scheduler.enter(0, 1, self.schedule_trading)
        t = threading.Thread(target=self.scheduler.run, daemon=True)
        t.start()
        return t  # type: ignore[return-value]

    def start(self, *, once: bool = False) -> None:
        """Initialize the system, run a first cycle, and optionally keep trading on a schedule.

        When ``once`` is true, the method returns after the first cycle. Otherwise
        it starts the scheduler thread and blocks until Ctrl+C. Initialization
        and other unexpected errors are logged and re-raised.

        Args:
            once: If True, run a single trading cycle and return without starting the scheduler.

        Raises:
            Exception: Any error from ``initialize_trading_system`` or from the
                start-up path is logged as fatal and then re-raised.
        """
        try:
            self.robot_instance = initialize_trading_system()

            logger.info("Running initial trading cycle...")
            self.run_trading_cycle()
            if once:
                return

            logger.info(f"Starting scheduler (every {TRADING_INTERVAL_MINUTES} minutes)...")
            self.start_scheduler()

            logger.info("Trading system is running. Press Ctrl+C to stop.")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                logger.info("Shutting down trading system...")

        except Exception as e:
            logger.exception(f"Fatal error: {e}")
            raise


def main() -> None:
    """Parse ``--once``, then run one cycle or start the recurring scheduler."""
    parser = argparse.ArgumentParser(description="Run multi-symbol MT5 trading.")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit.")
    args = parser.parse_args()
    trading_system = TradingSystem()
    trading_system.start(once=args.once)


if __name__ == "__main__":
    main()
