"""Ordered, explicitly bound causal expression features."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from artifacts.invariants import require
from features.expressions import _expression_sha256, compute_expression_series


def bar_window_identity(frame: pd.DataFrame) -> dict[str, Any]:
    """Hash the ordered UTC timestamps and OHLCV values of a production window.

    Args:
        frame: Source frame with timestamped market observations.

    Returns:
        Digest and bounds of the ordered OHLCV window.
    """
    index = pd.DatetimeIndex(frame.index)
    require(
        index.tz is not None
        and index.is_unique
        and index.is_monotonic_increasing
        and len(index) > 0,
        "bar window requires unique chronological timezone-aware rows",
    )
    volume = "tickvol" if "tickvol" in frame else "volume"
    values = frame[["open", "high", "low", "close", volume]].to_numpy(dtype="<f8")
    require(bool(np.isfinite(values).all()), "bar window contains nonfinite values")
    digest = hashlib.sha256(
        index.tz_convert("UTC").to_numpy(dtype="datetime64[ns]").astype("<i8").tobytes()
        + values.tobytes()
    ).hexdigest()
    return {
        "sha256": digest,
        "rows": len(index),
        "first": index[0].tz_convert("UTC").isoformat(),
        "last": index[-1].tz_convert("UTC").isoformat(),
    }


def bar_history_identity(
    frame: pd.DataFrame, timeframe: str, cutoff: pd.Timestamp
) -> dict[str, Any]:
    """Hash the complete native history available by the fitted training boundary.

    Args:
        frame: Source frame with timestamped market observations.
        timeframe: Bar interval used for the source observations.
        cutoff: Latest timestamp available to the operation.

    Returns:
        Identity of native bars available through the cutoff.
    """
    from market_data.transforms.align import timeframe_close_times

    closes = timeframe_close_times(frame, timeframe)
    history = frame.loc[closes <= cutoff].copy()
    index = pd.DatetimeIndex(history.index)
    if index.tz is None:
        history.index = index.tz_localize("UTC")
    return bar_window_identity(history)


def feature_fit_identity(state: Mapping[str, Any], column: str) -> dict[str, Any]:
    """Project the actual matrix fit onto one feature without a circular binding hash.

    Args:
        state: Resolved state used by the caller.
        column: Feature column selected from the fitted matrix.

    Returns:
        Feature-specific fitted state without its binding digest.
    """
    matrix = state.get("stages", {}).get("matrix", {})
    require(
        column in matrix.get("mean", {}) and column in matrix.get("scale", {}),
        "feature fit is missing",
    )
    payload = {key: matrix.get(key) for key in ("schema", "mode", "window", "as_of")}
    payload.update(mean=matrix["mean"][column], scale=matrix["scale"][column])
    require(
        payload["mean"] is not None and payload["scale"] is not None, "feature fit is unavailable"
    )
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return {"scope": "train_only", **payload, "sha256": digest}


def expression_bindings(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate ordered feature bindings without granting research approval.

    Args:
        values: Ordered parameter or feature values to validate.

    Returns:
        Validated bindings in their original order.
    """
    result = []
    seen = set()
    require(len(values) <= 64, "too many expression bindings")
    for raw in values:
        item = dict(raw)
        require(
            set(item)
            == {
                "name",
                "expression",
                "timeframe",
                "study_id",
                "evidence_sha256",
                "expression_sha256",
            },
            "invalid expression binding",
        )
        name, tf = str(item["name"]), str(item["timeframe"])
        require(
            bool(re.fullmatch(r"studio_[a-z][a-z0-9_]{0,55}", name))
            and tf in {"M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"}
            and bool(item["study_id"]),
            "invalid expression feature identity",
        )
        require((tf, name) not in seen, "duplicate expression feature")
        require(
            bool(re.fullmatch(r"[a-f0-9]{64}", str(item["evidence_sha256"])))
            and _expression_sha256(str(item["expression"])) == item["expression_sha256"],
            "expression feature digest differs",
        )
        seen.add((tf, name))
        result.append(item)
    return result


def expression_frame(bars: pd.DataFrame, bindings: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Evaluate expressions on every source bar before any session eligibility mask.

    Args:
        bars: Ingested source bars used to verify the binding.
        bindings: Ordered feature expressions to evaluate.

    Returns:
        Production expression columns on the continuous bar index.
    """
    require(
        bars.index.is_unique and bars.index.is_monotonic_increasing,
        "source bars must be chronological",
    )
    source = bars.copy()
    if "tickvol" in source:
        source["volume"] = source["tickvol"]
    require("volume" in source, "expression features require source volume")
    candles = cast(list[dict[str, Any]], source.to_dict("records"))
    return pd.DataFrame(
        {
            str(b["name"]): compute_expression_series(candles, str(b["expression"]))
            for b in bindings
        },
        index=bars.index,
    )
