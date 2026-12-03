"""Physical layout identity: signatures, fail-closed layout checks and frozen fingerprints (DATA-SCHEMAS).

The golden fingerprints below were recorded at the DATA-SCHEMAS base commit. A change to any listed
layout must come with a new schema id, an explicit migration and a new golden value; it must never be
edited in place under the old id.
"""

from __future__ import annotations

import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from market_data.arrow_schemas import (
    BAR_REVISED_SCHEMA,
    BAR_SCHEMA,
    CALENDAR_SCHEMA,
    INSTRUMENT_SCHEMA,
    QUOTE_SCHEMA,
    TRADE_SCHEMA,
)
from market_data.event_schemas import FEATURE_ROW_SCHEMA, NORMALIZED_EVENT_SCHEMA
from market_data.schema_registry import (
    layout_signature,
    require_layout,
    schema_fingerprint,
)

_UTC_NS = pa.timestamp("ns", tz="UTC")

GOLDEN_FINGERPRINTS = {
    "bar (market-event.v1)": (
        BAR_SCHEMA,
        "layout-sha256:4cbc7194294e0fee0beba45537f289220c9bdd38c0dd457cb7ecdb5a64e39e8d",
    ),
    "bar revised (market-event.v2)": (
        BAR_REVISED_SCHEMA,
        "layout-sha256:ac956e8078dca61b316cdc7a6fdd1ffb6c285d82cf4b75dac8a0fa6d50a33d0e",
    ),
    "quote": (
        QUOTE_SCHEMA,
        "layout-sha256:c31d1459a9f3115f1278fe9b50fdd2a1b5f31c6355931b0e0ecafeb34f09e5c7",
    ),
    "trade": (
        TRADE_SCHEMA,
        "layout-sha256:bc650dd3080aa3edc32e923e748197e224ad41bc9b083b24a34b0bc51a1681f5",
    ),
    "calendar": (
        CALENDAR_SCHEMA,
        "layout-sha256:071e6bb963acf4ce1629c7e60431b0f8737741d0c6f66784bf7325e40cecd5d0",
    ),
    "instrument": (
        INSTRUMENT_SCHEMA,
        "layout-sha256:8639dfc161a4673a06eaef139f0e235426479a62fe2080893a91d62ef4c34bb4",
    ),
    "normalized-event.v1": (
        NORMALIZED_EVENT_SCHEMA,
        "layout-sha256:a2a26691d33b5aee4781fb289f387892797975d908101a8e2a6e67d6f3652c6f",
    ),
    "feature-row.v1": (
        FEATURE_ROW_SCHEMA,
        "layout-sha256:a592d4a6bbc1b3cf91dfff0494e53791c3fc9b2f637c4d7df8d479e64a714b92",
    ),
}


@pytest.mark.parametrize(
    ("name", "schema", "golden"),
    [(name, schema, golden) for name, (schema, golden) in GOLDEN_FINGERPRINTS.items()],
    ids=list(GOLDEN_FINGERPRINTS),
)
def test_published_layouts_match_their_frozen_fingerprint(
    name: str, schema: pa.Schema, golden: str
) -> None:
    assert schema_fingerprint(schema) == golden, f"{name} layout changed under a frozen id"


def test_list_child_name_and_metadata_do_not_change_the_layout() -> None:
    item = pa.schema([pa.field("values", pa.list_(pa.field("item", pa.float64())))])
    element = pa.schema(
        [pa.field("values", pa.list_(pa.field("element", pa.float64())))],
        metadata={"writer": "polars"},
    )
    assert layout_signature(item) == layout_signature(element)
    assert schema_fingerprint(item) == schema_fingerprint(element)


def test_column_order_type_unit_zone_and_nullability_are_all_part_of_the_layout() -> None:
    base = pa.schema(
        [
            pa.field("t", pa.timestamp("ns", tz="UTC"), nullable=False),
            pa.field("x", pa.float64(), nullable=True),
        ]
    )
    variants = [
        pa.schema([base.field("x"), base.field("t")]),
        pa.schema([pa.field("t", pa.timestamp("us", tz="UTC"), nullable=False), base.field("x")]),
        pa.schema(
            [
                pa.field("t", pa.timestamp("ns", tz="Europe/Helsinki"), nullable=False),
                base.field("x"),
            ]
        ),
        pa.schema([pa.field("t", pa.timestamp("ns", tz="UTC"), nullable=True), base.field("x")]),
        pa.schema([base.field("t"), pa.field("x", pa.float32(), nullable=True)]),
        pa.schema([base.field("t"), pa.field("y", pa.float64(), nullable=True)]),
    ]
    fingerprints = {schema_fingerprint(base)}
    for variant in variants:
        assert layout_signature(variant) != layout_signature(base)
        fingerprints.add(schema_fingerprint(variant))
    assert len(fingerprints) == len(variants) + 1


def test_fingerprint_is_a_prefixed_sha256_hex_digest() -> None:
    fingerprint = schema_fingerprint(QUOTE_SCHEMA)
    prefix, digest = fingerprint.split(":", 1)
    assert prefix == "layout-sha256"
    assert len(digest) == 64
    assert int(digest, 16) >= 0


def test_require_layout_accepts_an_equal_layout_with_different_metadata() -> None:
    table = pa.table({"x": pa.array([1.0])}).replace_schema_metadata({"writer": "test"})
    require_layout(table, pa.schema([pa.field("x", pa.float64())]), name="x-only")


def test_require_layout_names_a_missing_or_extra_column() -> None:
    table = pa.table({"x": pa.array([1.0])})
    with pytest.raises(ValueError, match=r"does not match quote layout: columns \['x'\]"):
        require_layout(table, QUOTE_SCHEMA, name="quote layout")
    wider = pa.table({"x": pa.array([1.0]), "y": pa.array([2.0])})
    with pytest.raises(ValueError, match=r"does not match x-only: columns \['x', 'y'\]"):
        require_layout(wider, pa.schema([pa.field("x", pa.float64())]), name="x-only")


def test_require_layout_names_a_type_or_nullability_difference() -> None:
    expected = pa.schema([pa.field("x", pa.float64(), nullable=False)])
    with pytest.raises(ValueError, match=r"column 'x' is int64 nullable=True, expected double"):
        require_layout(pa.table({"x": pa.array([1], type=pa.int64())}), expected, name="x")
    nullable = pa.table({"x": pa.array([1.0, None], type=pa.float64())})
    with pytest.raises(ValueError, match=r"column 'x' is double nullable=True"):
        require_layout(nullable, expected, name="x")


def test_require_layout_rejects_column_order_even_when_names_match() -> None:
    expected = pa.schema([pa.field("a", pa.float64()), pa.field("b", pa.float64())])
    swapped = pa.table({"b": pa.array([1.0]), "a": pa.array([2.0])})
    with pytest.raises(ValueError, match=r"columns \['b', 'a'\] differ from \['a', 'b'\]"):
        require_layout(swapped, expected, name="ab")
