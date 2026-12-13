from abc import ABC, abstractmethod

import pandas as pd


class TradingData(ABC):
    """Broker-neutral interface for market-data access."""

    @abstractmethod
    def get_data(self) -> pd.DataFrame:
        """Fetch the latest bars for the adapter's configured symbol.

        Implementations return rows in chronological order, one per bar, with
        at least ``open``, ``high``, ``low`` and ``close`` columns. An empty
        frame means that no bars are available.

        Returns:
            Bar frame ordered oldest to newest.

        Raises:
            NotImplementedError: Always, in this abstract base method. Concrete adapters override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body

    @abstractmethod
    def get_symbol(self) -> str:
        """Return the broker symbol that this data source serves.

        Returns:
            Broker symbol name.

        Raises:
            NotImplementedError: Always, in this abstract base method. Concrete adapters override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body
