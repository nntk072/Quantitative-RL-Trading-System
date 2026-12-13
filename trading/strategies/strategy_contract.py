"""Base interface for trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import pandas as pd

from .feature_row_contract import FeatureRow


def columns_matching(columns: Iterable[object], stem: str) -> tuple[str, ...]:
    """Column names equal to ``stem`` or ending with ``_{stem}``.

    Args:
        columns: Column labels, converted to text.
        stem: Exact name or suffix after an underscore.

    Returns:
        Matching names in the order of ``columns``.
    """
    suffix = "_" + stem
    return tuple(str(col) for col in columns if str(col) == stem or str(col).endswith(suffix))


class TradingStrategy(ABC):
    """Strategy semantics consumed by :class:`TradingEnv`.

    Implementations must be stateless with respect to time: all methods
    receive the feature row of the decision bar and answer from it.
    """

    name: str = "base"

    manipulation_filter: str = "against"

    #: Minimum reward:risk for nearest-swing stops and real-level targets; None keeps full menus.
    min_reward_risk: float | None = None

    #: A setup's stop is at least this many ATRs of its own timeframe away. 0 is off.
    min_stop_setup_atr_mult: float = 0.0

    #: A setup's stop is at most this many ATRs of its own timeframe away. 0 is off.
    max_stop_setup_atr_mult: float = 0.0

    #: Feature columns required by this strategy's feature checks.
    required_features: tuple[str, ...] = ()

    #: Raw price-level columns kept for execution and risk, not in the normalized observation.
    raw_columns: tuple[str, ...] = ()

    @abstractmethod
    def validate_entry(self, *, direction: int, row: pd.Series) -> bool:
        """Whether an entry in ``direction`` is allowed at this bar.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Feature row of the decision bar; only information available
                at decision time may be used.

        Returns:
            True when the entry is allowed.
        """

    @abstractmethod
    def sl_reference(self, *, direction: int, row: FeatureRow | pd.Series) -> float | None:
        """Structural SL reference price, or None if unavailable/invalid.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Feature row of the decision bar.

        Returns:
            The structural stop reference price, or ``None`` when unavailable or invalid.
        """

    @abstractmethod
    def target_candidates(self, *, direction: int, row: pd.Series) -> dict[str, float]:
        """Named take-profit candidate levels for the TP-target resolver.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Row index or record being processed.

        Returns:
            Target level name mapped to its price.
        """

    def bind_columns(self, columns: Iterable[object]) -> None:
        """Remember column positions once, when the environment is built.

        Args:
            columns: Column labels of the feature frame the environment will serve.
        """
        return None

    def context_direction(self, row: pd.Series) -> int:  # noqa: ARG002
        """Intended trade side from HTF/PO3 context: -1, 0, or +1.

        Default is flat (hold). Strategy overlays override for trader actions.

        Args:
            row: Feature row of the decision bar.

        Returns:
            ``-1`` short, ``0`` flat, or ``+1`` long; the base class returns ``0``.
        """
        return 0

    def sl_candidates(self, *, direction: int, row: pd.Series) -> list[tuple[str, float]]:  # noqa: ARG002
        """Named SL levels for the trader action ``sl_anchor`` picker.

        Default empty — baseline / non-trader modes keep ``sl_reference``.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Feature row of the decision bar.

        Returns:
            ``(name, price)`` stop levels; the base class returns an empty list.
        """
        return []
