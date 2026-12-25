"""Lightweight numpy-backed row views for TradingEnv hot path.

Avoids per-step ``pd.Series`` / ``bars.iloc`` construction while remaining
duck-compatible with strategy APIs that expect Series-like ``.get`` /
``__getitem__`` / ``.index`` membership.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class BarView:
    """OHLC (+ optional spread and source ticks) for a single bar without pandas."""

    open: float
    high: float
    low: float
    close: float
    spread: float = float("nan")
    open_ticks: int | None = None
    high_ticks: int | None = None
    low_ticks: int | None = None
    close_ticks: int | None = None

    def __getitem__(self, key: str) -> float | int:
        """Return an OHLC, spread, or available source tick value by name.

        Args:
            key: An OHLC or spread field, or an available OHLC tick field.

        Returns:
            The value.

        Raises:
            KeyError: If ``key`` is not one of those fields.
        """
        if key == "open":
            return self.open
        if key == "high":
            return self.high
        if key == "low":
            return self.low
        if key == "close":
            return self.close
        if key == "spread":
            return self.spread
        if key == "open_ticks" and self.open_ticks is not None:
            return self.open_ticks
        if key == "high_ticks" and self.high_ticks is not None:
            return self.high_ticks
        if key == "low_ticks" and self.low_ticks is not None:
            return self.low_ticks
        if key == "close_ticks" and self.close_ticks is not None:
            return self.close_ticks
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Return an available OHLC, spread, or tick value, using ``default`` otherwise.

        Args:
            key: Field name.
            default: Value returned for an unknown field.

        Returns:
            The field value or ``default``.
        """
        try:
            return self[key]
        except KeyError:
            return default

    @property
    def index(self) -> frozenset[str]:
        """Return the field names available on this bar.

        Returns:
            OHLC fields, available source tick fields, and ``spread`` when it is finite.
        """
        keys = {"open", "high", "low", "close"}
        keys.update(
            name
            for name in ("open_ticks", "high_ticks", "low_ticks", "close_ticks")
            if getattr(self, name) is not None
        )
        if np.isfinite(self.spread):
            keys = keys | {"spread"}
        return frozenset(keys)


class FeatureRow:
    """Zero-copy view of one feature-matrix row (numpy + column map)."""

    __slots__ = ("_values", "_col_to_idx", "_index", "decision_at_ms")

    def __init__(
        self,
        values: np.ndarray[Any, Any],
        col_to_idx: dict[str, int],
        decision_at_ms: int | None = None,
    ) -> None:
        """Wrap one row of the feature matrix with its column index.

        Args:
            values: Feature values for the row.
            col_to_idx: Mapping from column name to position in ``values``; also exposed as ``index``
                so strategies can test ``col in row.index``.
            decision_at_ms: Feature time of the row in epoch milliseconds, if known.
        """
        self._values = values
        self._col_to_idx = col_to_idx
        self.decision_at_ms = decision_at_ms
        # Strategies use ``col not in row.index`` / ``col in row.index``.
        self._index = col_to_idx

    @property
    def index(self) -> dict[str, int]:
        """Return the feature-name to column-index mapping for this row.

        Returns:
            Mapping from feature name to column position.
        """
        return self._index

    def get(self, key: str, default: Any = np.nan) -> Any:
        """Return a feature value as a float, or ``default`` when the column is absent.

        Args:
            key: Column name.
            default: Value returned for an absent column.

        Returns:
            The value as a float, or ``default``.
        """
        idx = self._col_to_idx.get(key)
        if idx is None:
            return default
        return float(self._values[idx])

    def __getitem__(self, key: str) -> float:
        """Return a feature value as a float.

        Args:
            key: Column name.

        Returns:
            The value as a float.

        Raises:
            KeyError: If the column is absent.
        """
        idx = self._col_to_idx[key]
        return float(self._values[idx])

    def __contains__(self, key: object) -> bool:
        """Return whether ``key`` is a column of this row.

        Args:
            key: Column name.

        Returns:
            ``True`` if the column exists.
        """
        return key in self._col_to_idx

    def __iter__(self) -> Iterator[str]:
        """Iterate over FeatureRow.

        Returns:
            Each iter value, yielded in processing order.
        """
        return iter(self._col_to_idx)
