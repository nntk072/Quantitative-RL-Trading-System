"""Layout mismatch descriptions in market_data.schema_registry."""

from __future__ import annotations

import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data.schema_registry import _describe_mismatch, layout_signature, require_layout


def test_nullability_difference_names_the_column_in_the_refusal() -> None:
    table = pa.table({"price": pa.array([1.0], type=pa.float64())})
    expected = pa.schema([pa.field("price", pa.float64(), nullable=False)])

    with pytest.raises(ValueError, match="column 'price' is double nullable=True"):
        require_layout(table, expected, name="unit.layout")


def test_identical_signatures_fall_back_to_generic_description() -> None:
    signature = layout_signature(pa.schema([pa.field("price", pa.float64(), nullable=False)]))

    assert _describe_mismatch(signature, signature) == "layouts differ"
