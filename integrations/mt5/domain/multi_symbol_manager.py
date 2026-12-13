from typing import Any

import MetaTrader5 as mt5
from loguru import logger

from integrations.mt5.domain.data_sources.mt5_data import MT5Data
from integrations.mt5.domain.mt5_connection import ensure_mt5_logged_in
from integrations.mt5.domain.volatility_analyzer import VolatilityAnalyzer


class MultiSymbolManager:
    """Own one ``MT5Data`` source and one volatility metric set per symbol.

    Symbols the terminal cannot select are skipped with a warning, so
    ``data_sources`` can hold fewer entries than ``symbols``.
    """

    def __init__(
        self,
        login: str,
        server: str,
        password: str,
        terminal_path: str,
        symbols: list[str],
        timeframe: int = mt5.TIMEFRAME_H1,
    ):
        """Log in, then create a data source for each symbol the terminal can select.

        Args:
            login: MT5 account login.
            server: MT5 server name.
            password: MT5 account password.
            terminal_path: Path to the MetaTrader terminal executable.
            symbols: Symbols to manage. The list is stored by reference, so
                ``add_symbol`` and ``remove_symbol`` change it.
            timeframe: MetaTrader ``TIMEFRAME_*`` constant for every data source.

        Raises:
            ValueError: If ``login`` is not an integer account number.
            RuntimeError: If the terminal fails to initialize or the login is rejected.
        """
        self.login = login
        self.server = server
        self.password = password
        self.terminal_path = terminal_path
        self.symbols = symbols
        self.timeframe = timeframe

        ensure_mt5_logged_in(
            login=login,
            password=password,
            server=server,
            terminal_path=terminal_path,
        )

        self.data_sources: dict[str, MT5Data] = {}
        self.volatility_metrics: dict[str, dict[str, Any]] = {}

        self._initialize_data_sources()

    def _initialize_data_sources(self) -> None:
        """Create a data source for each configured symbol that the terminal can select.

        Symbols that cannot be selected are skipped with a warning. Exceptions
        are logged per symbol and do not stop the loop.
        """
        for symbol in self.symbols:
            try:
                if not mt5.symbol_select(symbol, True):
                    logger.warning(f"Symbol {symbol} not available, skipping")
                    continue

                data_source = MT5Data(symbol, self.timeframe)

                self.data_sources[symbol] = data_source
                logger.info(f"Initialized data source for {symbol}")

            except Exception as e:
                logger.error(f"Error initializing data source for {symbol}: {e}")

    def get_data_source(self, symbol: str) -> MT5Data | None:
        """Return the data source for one symbol.

        Args:
            symbol: Trading symbol.

        Returns:
            The ``MT5Data`` for ``symbol``, or ``None`` when the symbol is not managed.
        """
        return self.data_sources.get(symbol)

    def get_all_data_sources(self) -> dict[str, MT5Data]:
        """Get all data sources.

        Returns:
            Dictionary mapping symbol names to MT5Data instances
        """
        return self.data_sources.copy()

    def update_volatility_metrics(self, analyzer: VolatilityAnalyzer) -> None:
        """Recompute volatility metrics for every managed symbol.

        A symbol whose analysis returns ``None`` or raises keeps the metrics
        stored by an earlier call. Stale metrics can therefore keep feeding the
        sizing path after a failed refresh.

        Args:
            analyzer: Analyzer that computes the metrics.
        """
        for symbol in self.symbols:
            try:
                metrics = analyzer.calculate_volatility_metrics(symbol, self.timeframe)
                if metrics:
                    self.volatility_metrics[symbol] = metrics
            except Exception as e:
                logger.error(f"Error updating volatility metrics for {symbol}: {e}")

    def get_volatility_metrics(self, symbol: str) -> dict[str, Any] | None:
        """Get volatility metrics for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            Dictionary with volatility metrics or None
        """
        return self.volatility_metrics.get(symbol)

    def get_all_volatility_metrics(self) -> dict[str, dict[str, Any]]:
        """Get volatility metrics for all symbols.

        Returns:
            Dictionary mapping symbol names to volatility metrics
        """
        return self.volatility_metrics.copy()

    def add_symbol(self, symbol: str) -> bool:
        """Start managing a symbol, creating its data source and appending it to ``symbols``.

        Args:
            symbol: Trading symbol to add.

        Returns:
            ``True`` when the symbol was added, or was already managed (nothing changes).
            ``False`` when the terminal cannot select it or creating the source raises.
        """
        if symbol in self.data_sources:
            logger.warning(f"Symbol {symbol} already exists")
            return True

        try:
            if not mt5.symbol_select(symbol, True):
                logger.error(f"Symbol {symbol} not available")
                return False

            data_source = MT5Data(symbol, self.timeframe)

            self.data_sources[symbol] = data_source
            self.symbols.append(symbol)
            logger.info(f"Added symbol {symbol}")
            return True

        except Exception as e:
            logger.error(f"Error adding symbol {symbol}: {e}")
            return False

    def remove_symbol(self, symbol: str) -> bool:
        """Stop managing a symbol and drop its data source and metrics.

        Args:
            symbol: Trading symbol to remove.

        Returns:
            ``True`` when the symbol was removed. ``False`` when it was not managed
            or the removal raises.
        """
        if symbol not in self.data_sources:
            logger.warning(f"Symbol {symbol} not found")
            return False

        try:
            del self.data_sources[symbol]
            if symbol in self.volatility_metrics:
                del self.volatility_metrics[symbol]
            if symbol in self.symbols:
                self.symbols.remove(symbol)
            logger.info(f"Removed symbol {symbol}")
            return True
        except Exception as e:
            logger.error(f"Error removing symbol {symbol}: {e}")
            return False

    def refresh_data(self) -> None:
        """Keep the legacy refresh hook as a no-op.

        Data sources refresh when their ``get_data`` method is called. This
        compatibility hook intentionally performs no work.
        """
        return None

    def get_active_symbols(self) -> list[str]:
        """Get list of active (available) symbols.

        Returns:
            List of symbol names that are available and initialized
        """
        return list(self.data_sources.keys())

    def __del__(self) -> None:
        """Call ``mt5.shutdown()`` when the manager is garbage collected.

        Warning: ``mt5.shutdown()`` closes the terminal connection for the whole
        process. Other analyzers and managers that share it are affected when
        this object is collected.
        """
        mt5.shutdown()
