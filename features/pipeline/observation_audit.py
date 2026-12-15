"""Observation scale audit: forbidden columns, raw price scale and dominant columns in the policy input.

Training statistics use the train rows only. Dev statistics use the dev rows only. The three gates are
the pre-declared checks: no forbidden column (VWAP), no column whose training median ``|x|``
exceeds ``raw_scale_median_abs`` (a raw price level reached the observation), and no column holding more
than ``dominant_share_max`` of the dev sum of squares. That last gate cannot pass with fewer than
ten columns, because the largest share is then at least 1/10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ObservationGates:
    """Pre-declared thresholds for the observation audit."""

    forbidden_substrings: tuple[str, ...] = ("vwap",)
    raw_scale_median_abs: float = 100.0
    dominant_share_max: float = 0.10
    informational_abs: float = 20.0


def observation_scale_table(
    obs: pd.DataFrame,
    train_rows: ArrayLike,
    dev_rows: ArrayLike,
    *,
    informational_abs: float = 20.0,
) -> pd.DataFrame:
    """Per-column scale statistics of the numeric observation columns.

    Training statistics use the train rows only; dev statistics use the dev rows only.

    Args:
        obs: Observation frame, one row per decision bar.
        train_rows: Boolean mask of the training rows.
        dev_rows: Boolean mask of the dev rows (disjoint from the training rows).
        informational_abs: Threshold for the share of dev values above it.

    Returns:
        One row per numeric column, sorted by dev sum-of-squares share (largest first).

    Raises:
        ValueError: If a mask length differs from ``obs``, either mask selects no row, or the masks
            overlap.
    """
    train = np.asarray(train_rows, dtype=bool)
    dev = np.asarray(dev_rows, dtype=bool)
    if len(train) != len(obs) or len(dev) != len(obs):
        raise ValueError("row masks must have one entry per observation row")
    if not train.any() or not dev.any():
        raise ValueError("the audit needs at least one training row and one dev row")
    if (train & dev).any():
        raise ValueError("training and dev rows must not overlap")
    numeric = obs.select_dtypes(include=[np.number])
    values = numeric.to_numpy(dtype=float)
    tr = values[train]
    dv = values[dev]
    dev_abs = np.abs(dv)
    squares = np.nansum(dv**2, axis=0)
    table = pd.DataFrame(
        {
            "column": numeric.columns.astype(str),
            "train_median_abs": np.nanmedian(np.abs(tr), axis=0),
            "dev_max_abs": np.nanmax(dev_abs, axis=0),
            "dev_p99_abs": np.nanquantile(dev_abs, 0.99, axis=0),
            "dev_gt_informational_share": np.nanmean(dev_abs > informational_abs, axis=0),
            "dev_sq_share": squares / np.nansum(squares),
        }
    )
    return table.sort_values("dev_sq_share", ascending=False).reset_index(drop=True)


def evaluate_observation_gates(
    table: pd.DataFrame, gates: ObservationGates | None = None
) -> dict[str, Any]:
    """Apply the three observation gates to a scale table.

    Args:
        table: Output of :func:`observation_scale_table`.
        gates: Thresholds and forbidden name fragments.

    Returns:
        The gate verdicts, the offending columns, and the summary numbers.
    """
    gates = ObservationGates() if gates is None else gates
    forbidden = [
        str(name)
        for name in table["column"]
        if any(fragment.lower() in str(name).lower() for fragment in gates.forbidden_substrings)
    ]
    leaked = table.loc[table["train_median_abs"] > gates.raw_scale_median_abs, "column"].tolist()
    top = table.sort_values("dev_sq_share", ascending=False).iloc[0]
    checks = {
        "no_forbidden_column": not forbidden,
        "no_raw_scale_column": not leaked,
        "no_dominant_column": float(top["dev_sq_share"]) <= gates.dominant_share_max,
    }
    return {
        "observation_columns": int(len(table)),
        "dev_max_abs": float(table["dev_max_abs"].max()),
        "columns_dev_max_abs_above_informational": int(
            (table["dev_max_abs"] > gates.informational_abs).sum()
        ),
        "top_dev_sq_share_column": str(top["column"]),
        "top_dev_sq_share": float(top["dev_sq_share"]),
        "forbidden_columns": forbidden,
        "raw_scale_columns": [str(name) for name in leaked],
        "gates": checks,
        "all_gates_pass": bool(all(checks.values())),
    }


__all__ = ["ObservationGates", "evaluate_observation_gates", "observation_scale_table"]
