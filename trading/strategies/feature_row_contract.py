"""Structural protocol for the feature row a strategy reads at a decision bar."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol


class FeatureRow(Protocol):
    """Expose the minimal feature-row interface for strategies.

    A ``pandas.Series`` row satisfies it: ``index`` holds the feature names and
    ``name`` holds the decision-bar timestamp.
    """

    @property
    def index(self) -> Any:
        """Return the labels of the features available on this row.

        Returns:
            Feature names, as the ``index`` of a ``pandas.Series`` row.
        """

    def get(self, key: str, default: Any = ...) -> Any:
        """Read a named feature and return a fallback when it is absent.

        Args:
            key: Feature name to look up.
            default: Value returned when the feature is absent.

        Returns:
            Feature value or the supplied default.
        """

    def __getitem__(self, key: str) -> float:
        """Return the value of a named feature.

        Args:
            key: Feature name.

        Returns:
            The feature value as a float.
        """
        ...

    def __iter__(self) -> Iterator[str]:
        """Iterate over feature names available on the row.

        Returns:
            Feature names in the row's source-column order.
        """
        ...

    def __contains__(self, key: object) -> bool:
        """Check whether a feature name is available on the row.

        Args:
            key: Value checked against the row's feature names.

        Returns:
            Whether the row contains the requested feature name.
        """
        ...
