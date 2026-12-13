from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from integrations.mt5.domain.signal import Signal


class TradingStrategy(ABC):
    """Interface for strategies that convert market data into signals."""

    @abstractmethod
    def signal(self) -> tuple[str, Signal]:
        """Return the signal for the strategy's configured market at the current evaluation.

        Returns:
            Pair of broker symbol and the ``Signal`` to act on.

        Raises:
            NotImplementedError: Always raised by this abstract method; strategies must override it.
        """
        raise NotImplementedError  # pragma: no cover - abstract interface method body
