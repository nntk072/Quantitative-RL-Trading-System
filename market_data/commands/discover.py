"""Symbol Discovery Utility.

This script discovers available symbols on the MT5 broker and categorizes them.
Helps identify correct symbol names for trading.
"""

import os
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5
import yaml
from dotenv import load_dotenv
from loguru import logger

from configuration.paths import repository_root

load_dotenv()

TERMINAL_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"
LOGIN = os.getenv("LOGIN")
PASSWORD = os.getenv("PASSWORD")
SERVER = os.getenv("SERVER")


def categorize_symbol(symbol: str, description: str = "") -> str:
    """Categorize a symbol based on its name and description.

    Args:
        symbol: Symbol name
        description: Symbol description

    Returns:
        Category name
    """
    symbol_upper = symbol.upper()

    if any(crypto in symbol_upper for crypto in ["BTC", "ETH", "LTC", "XRP", "USDT", "CRYPTO"]):
        return "crypto"

    if any(
        metal in symbol_upper
        for metal in ["XAU", "GOLD", "XAG", "SILVER", "XPD", "PALLADIUM", "XPT", "PLATINUM"]
    ):
        return "commodities"

    if any(energy in symbol_upper for energy in ["OIL", "WTI", "BRENT", "NGAS", "GAS", "CRUDE"]):
        return "commodities"

    if any(
        commodity in symbol_upper
        for commodity in ["COPPER", "CORN", "WHEAT", "SOY", "SUGAR", "COFFEE", "COTTON"]
    ):
        return "commodities"

    major_pairs = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD"]
    if symbol_upper in major_pairs:
        return "forex"

    currency_codes = [
        "USD",
        "EUR",
        "GBP",
        "JPY",
        "CHF",
        "AUD",
        "NZD",
        "CAD",
        "SGD",
        "HKD",
        "NOK",
        "SEK",
        "DKK",
        "ZAR",
        "MXN",
    ]
    if any(code in symbol_upper for code in currency_codes) and len(symbol_upper) == 6:
        return "forex"

    if any(etf in symbol_upper for etf in ["ETF", "SPY", "QQQ", "DIA", "IWM", "VTI"]):
        return "etf"

    if "." in symbol_upper or len(symbol_upper) <= 5:
        return "stocks"

    return "other"


def discover_symbols() -> dict[str, list[dict[str, Any]]]:
    """Discover all available symbols on the broker.

    Returns:
        Dictionary with categorized symbols
    """
    if not mt5.initialize(path=TERMINAL_PATH):
        logger.error(f"MT5 initialization failed: {mt5.last_error()}")
        return {}

    if not mt5.login(login=LOGIN, password=PASSWORD, server=SERVER):
        logger.error(f"MT5 login failed: {mt5.last_error()}")
        mt5.shutdown()
        return {}

    logger.info("Discovering symbols...")

    symbols = mt5.symbols_get()
    if symbols is None:
        logger.error("Failed to get symbols")
        mt5.shutdown()
        return {}

    logger.info(f"Found {len(symbols)} total symbols")

    categorized: dict[str, list[dict[str, Any]]] = {
        "forex": [],
        "crypto": [],
        "commodities": [],
        "etf": [],
        "stocks": [],
        "other": [],
    }

    for symbol_info in symbols:
        symbol = symbol_info.name
        description = symbol_info.description or ""

        if not symbol_info.visible:
            continue

        category = categorize_symbol(symbol, description)

        symbol_data = {
            "symbol": symbol,
            "description": description,
            "currency_base": symbol_info.currency_base,
            "currency_profit": symbol_info.currency_profit,
            "trade_mode": symbol_info.trade_mode,
            "digits": symbol_info.digits,
            "point": symbol_info.point,
            "volume_min": symbol_info.volume_min,
            "volume_max": symbol_info.volume_max,
            "volume_step": symbol_info.volume_step,
        }

        categorized[category].append(symbol_data)

    for category in categorized:
        categorized[category].sort(key=lambda x: x["symbol"])

    mt5.shutdown()

    return categorized


def print_symbols(categorized: dict[str, list[dict[str, Any]]]) -> None:
    """Print discovered symbols to stdout, grouped by category.

    Shows at most the first 20 symbols per category with their descriptions and a count of the rest.
    Empty categories are skipped.

    Args:
        categorized: Mapping of category name to symbol records with ``symbol`` and ``description``
            keys.
    """
    print("\n" + "=" * 80)
    print("DISCOVERED SYMBOLS")
    print("=" * 80)

    for category, symbols in categorized.items():
        if len(symbols) == 0:
            continue

        print(f"\n{category.upper()} ({len(symbols)} symbols):")
        print("-" * 80)

        for symbol_data in symbols[:20]:
            print(f"  {symbol_data['symbol']:15} - {symbol_data['description']}")

        if len(symbols) > 20:
            print(f"  ... and {len(symbols) - 20} more")


def save_symbols_to_config(categorized: dict[str, list[dict[str, Any]]], config_path: str) -> None:
    """Save discovered symbols to config file.

    Args:
        categorized: Categorized symbols dictionary
        config_path: Path to config file
    """
    config_dir = Path(config_path).parent
    config_dir.mkdir(parents=True, exist_ok=True)

    existing_config: dict[str, Any] = {}
    if os.path.exists(config_path):
        with open(config_path) as f:
            existing_config = yaml.safe_load(f) or {}

    if "symbol_categories" not in existing_config:
        existing_config["symbol_categories"] = {}

    for category, symbols in categorized.items():
        if len(symbols) > 0:
            symbol_names = [s["symbol"] for s in symbols]
            existing_config["symbol_categories"][category] = symbol_names

    with open(config_path, "w") as f:
        yaml.dump(existing_config, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Saved symbols to {config_path}")


def main() -> None:
    """Main function."""
    logger.info("Starting symbol discovery...")

    if not LOGIN or not PASSWORD or not SERVER:
        logger.error("Missing MT5 credentials in .env file")
        logger.error("Please set LOGIN, PASSWORD, and SERVER in .env")
        return

    categorized = discover_symbols()

    if not categorized:
        logger.error("No symbols discovered")
        return

    print_symbols(categorized)

    config_path = repository_root(__file__) / "config" / "symbols_config.yaml"
    save_symbols_to_config(categorized, str(config_path))

    total_symbols = sum(len(symbols) for symbols in categorized.values())
    print("\n" + "=" * 80)
    print(f"SUMMARY: Discovered {total_symbols} tradeable symbols")
    print("=" * 80)

    for category, symbols in categorized.items():
        if len(symbols) > 0:
            print(f"  {category}: {len(symbols)} symbols")

    print(f"\nConfig saved to: {config_path}")


if __name__ == "__main__":
    main()
