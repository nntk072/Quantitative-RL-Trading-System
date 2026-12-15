from abc import ABC, abstractmethod
from typing import Any


class Trader(ABC):
    """Broker-neutral interface for managing and sizing open positions."""

    @abstractmethod
    def open_position(self, *args: Any, **kwargs: Any) -> Any:
        """Open a position and return the broker result.

        Args:
            *args: Adapter-specific positional arguments, such as symbol, volume, and order type.
            **kwargs: Adapter-specific keyword arguments, such as stop-loss and take-profit prices.

        Returns:
            Broker result object, or ``None`` when the order was not sent or failed.

        Raises:
            NotImplementedError: Always raised by this abstract method; adapters must override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body

    @abstractmethod
    def close_positions(self, *args: Any, **kwargs: Any) -> Any:
        """Close the open positions that match the adapter-specific filters.

        Args:
            *args: Adapter-specific positional filter arguments.
            **kwargs: Adapter-specific keyword filter arguments.

        Returns:
            Adapter-defined result of the close requests.

        Raises:
            NotImplementedError: Always raised by this abstract method; adapters must override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body

    @abstractmethod
    def get_opened_positions(self, *args: Any, **kwargs: Any) -> Any:
        """Return the open positions that match the adapter-specific filters.

        Args:
            *args: Adapter-specific positional filter arguments.
            **kwargs: Adapter-specific keyword filter arguments.

        Returns:
            Adapter-defined pair of match count or volume and the matching positions.

        Raises:
            NotImplementedError: Always raised by this abstract method; adapters must override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body

    @abstractmethod
    def get_all_positions(self, *args: Any, **kwargs: Any) -> Any:
        """Return every open position that the adapter can see.

        Args:
            *args: Adapter-specific positional arguments.
            **kwargs: Adapter-specific keyword arguments.

        Returns:
            Adapter-defined collection of open positions.

        Raises:
            NotImplementedError: Always raised by this abstract method; adapters must override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body

    @abstractmethod
    def send_to_break_even(self, *args: Any, **kwargs: Any) -> Any:
        """Move the stop-loss of the selected positions to their break-even price.

        Args:
            *args: Adapter-specific positional arguments, such as the position frame.
            **kwargs: Adapter-specific keyword arguments, such as the profit threshold.

        Returns:
            Adapter-defined result of the stop-loss modifications.

        Raises:
            NotImplementedError: Always raised by this abstract method; adapters must override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body

    @abstractmethod
    def calculate_position_size(self, *args: Any, **kwargs: Any) -> Any:
        """Calculate a broker-compatible position size for a stop distance.

        Args:
            *args: Adapter-specific positional arguments, such as the symbol and stop.
            **kwargs: Adapter-specific keyword arguments, such as the risk fraction.

        Returns:
            Position size in broker lots.

        Raises:
            NotImplementedError: Always raised by this abstract method; adapters must override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body
