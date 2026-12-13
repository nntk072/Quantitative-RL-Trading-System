"""Broker-neutral interfaces that the MetaTrader integration implements."""

__all__ = ["Trader", "TradingStrategy", "TradingData"]

from integrations.mt5.adapters.data import TradingData
from integrations.mt5.adapters.strategy import TradingStrategy
from integrations.mt5.adapters.trader import Trader
