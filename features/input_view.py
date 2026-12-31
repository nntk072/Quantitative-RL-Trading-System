"""Adapters that expose tabular inputs through the feature-neutral view contract."""

from __future__ import annotations

import pandas as pd

from features.contracts import InputSchema, InputView
from market_data.futures.rollover import FuturesFeatureIdentity


def input_view_from_frame(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    schema: InputSchema,
    futures_identity: FuturesFeatureIdentity | None = None,
) -> InputView:
    """Select declared columns from a tabular source without adding features.

    Args:
        frame: Source rows; only the schema columns are read, in schema order.
        dataset_id: Stable identity of the source dataset recorded on the view.
        schema: Schema that names the columns to select.
        futures_identity: Futures mapping, selected calendar revision, rule, and resolved-ledger identity.

    Returns:
        View whose rows hold the selected values converted to ``float``, in the frame's row order.

    Raises:
        ValueError: If ``frame`` lacks a schema column or a futures schema has no identity.
            Also raised when ``futures_identity`` is supplied for a non-futures schema.
    """
    missing = [column for column in schema.columns if column not in frame.columns]
    if missing:
        raise ValueError(f"input frame is missing schema columns: {missing}")
    if schema.asset_class == "futures" and futures_identity is None:
        raise ValueError("futures input views require a futures feature identity")
    if schema.asset_class != "futures" and futures_identity is not None:
        raise ValueError("futures_identity requires a futures input schema")
    values: tuple[tuple[float, ...], ...] = tuple(
        tuple(float(value) for value in row)
        for row in frame.loc[:, list(schema.columns)].itertuples(index=False, name=None)
    )
    if futures_identity is not None:
        dataset_id = f"{dataset_id}:futures:{futures_identity.content_sha256}"
    return InputView(
        schema=schema,
        dataset_id=dataset_id,
        values=values,
        futures_identity_sha256=(
            futures_identity.content_sha256 if futures_identity is not None else None
        ),
    )


__all__ = ["FuturesFeatureIdentity", "input_view_from_frame"]
