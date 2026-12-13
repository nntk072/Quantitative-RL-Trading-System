"""Differential check of the Polars kernels against the pandas reference.

``compare`` returns the largest absolute difference per statistic and whether every null lines up.
The check is used by the tests and by the FEATURE-KERNELS promotion step: a kernel is promoted only
when the comparison is within the stated tolerance for every statistic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from features.kernels.polars_rolling import rolling_frame


@dataclass(frozen=True, slots=True)
class KernelComparison:
    """Per-statistic result of one comparison."""

    max_abs_difference: dict[str, float]
    nulls_match: dict[str, bool]

    def within(self, tolerance: float) -> bool:
        """Return True when every statistic agrees within ``tolerance`` and every null lines up.

        Args:
            tolerance: Largest allowed absolute difference between the two results.

        Returns:
            True when every statistic agrees within tolerance and every null lines up.
        """
        return all(v <= tolerance for v in self.max_abs_difference.values()) and all(
            self.nulls_match.values()
        )


def compare(
    values: Sequence[float] | npt.NDArray[np.float64], window: int, min_periods: int
) -> KernelComparison:
    """Compare Polars kernels with pandas rolling statistics on the same values.

    Args:
        values: Finite numeric series.
        window: Trailing window length.
        min_periods: Minimum observations in the window.

    Returns:
        The largest absolute difference and null agreement for each statistic.
    """
    array = np.asarray(values, dtype=np.float64)
    reference = pd.Series(array).rolling(window, min_periods=min_periods)
    expected = {
        "mean": reference.mean(),
        "std": reference.std(),
        "min": reference.min(),
        "max": reference.max(),
    }
    actual = rolling_frame(array, window, min_periods)
    differences: dict[str, float] = {}
    nulls: dict[str, bool] = {}
    for name, ref in expected.items():
        got = actual[name].to_numpy(allow_copy=True)
        want = ref.to_numpy()
        nulls[name] = bool(np.array_equal(np.isnan(got), np.isnan(want)))
        both = ~np.isnan(got) & ~np.isnan(want)
        differences[name] = float(np.max(np.abs(got[both] - want[both]))) if both.any() else 0.0
    return KernelComparison(differences, nulls)
