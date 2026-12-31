from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest

from market_data.futures.specs import (
    InstrumentMaster,
    InstrumentSpec,
    load_default_instrument_master,
    load_instrument_master,
)


def _instrument_spec(
    *,
    effective_from_ns: int = 100,
    effective_to_ns: int | None = None,
    source_ref: str = "exchange:fixture:v1",
) -> InstrumentSpec:
    return InstrumentSpec(
        instrument_id="CME.ESZ6",
        venue="CME",
        root="ES",
        contract_code="ESZ6",
        currency="USD",
        tick_size_num=1,
        tick_size_den=4,
        multiplier_num=50,
        multiplier_den=1,
        expiry_ns=900,
        first_notice_ns=700,
        last_trade_ns=800,
        session_calendar_id="CME.US_INDEX.v1",
        effective_from_ns=effective_from_ns,
        effective_to_ns=effective_to_ns,
        source_ref=source_ref,
    )


def test_instrument_spec_converts_only_exact_decimal_ticks() -> None:
    spec = _instrument_spec()

    assert spec.price_to_ticks("5000.25") == 20_001
    assert spec.price_to_ticks(Decimal("4999.75")) == 19_999
    assert spec.price_to_ticks("-0.25") == -1
    assert spec.price_to_ticks("0") == 0
    assert spec.tick_size.numerator == 1
    assert spec.tick_size.denominator == 4
    assert spec.multiplier.numerator == 50
    assert replace(spec, tick_size_num=2, tick_size_den=8) == spec

    with pytest.raises(ValueError, match="whole number of ticks"):
        spec.price_to_ticks("5000.125")
    with pytest.raises(ValueError, match="finite decimal value"):
        spec.price_to_ticks("NaN")
    with pytest.raises(ValueError, match="64-bit tick range"):
        spec.price_to_ticks("9223372036854775808")
    with pytest.raises(TypeError, match="decimal string, Decimal, or integer"):
        spec.price_to_ticks(cast(Any, 5000.25))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tick_size_num", 0),
        ("tick_size_den", 0),
        ("tick_size_den", 2**63),
        ("multiplier_num", 0),
        ("multiplier_den", 0),
        ("effective_to_ns", 100),
        ("currency", "usd"),
        ("expiry_ns", 600),
    ],
)
def test_instrument_spec_rejects_invalid_identity_or_units(field: str, value: object) -> None:
    values = {
        "instrument_id": "CME.ESZ6",
        "venue": "CME",
        "root": "ES",
        "contract_code": "ESZ6",
        "currency": "USD",
        "tick_size_num": 1,
        "tick_size_den": 4,
        "multiplier_num": 50,
        "multiplier_den": 1,
        "expiry_ns": 900,
        "first_notice_ns": 700,
        "last_trade_ns": 800,
        "session_calendar_id": "CME.US_INDEX.v1",
        "effective_from_ns": 100,
        "effective_to_ns": None,
        "source_ref": "exchange:fixture:v1",
    }
    values[field] = value

    with pytest.raises(ValueError):
        InstrumentSpec(**cast(Any, values))


def test_instrument_master_resolves_half_open_effective_ranges() -> None:
    old = _instrument_spec(effective_from_ns=100, effective_to_ns=200)
    current = _instrument_spec(effective_from_ns=200, source_ref="exchange:fixture:v2")
    master = InstrumentMaster((current, old))

    assert master.resolve("CME.ESZ6", 100) == old
    assert master.resolve("CME.ESZ6", 199) == old
    assert master.resolve("CME.ESZ6", 200) == current
    assert len(master.content_sha256) == 64
    assert master.content_sha256 == InstrumentMaster((old, current)).content_sha256
    assert master.content_sha256 != InstrumentMaster((old,)).content_sha256

    with pytest.raises(KeyError, match="no effective instrument definition"):
        master.resolve("CME.ESZ6", 99)
    with pytest.raises(KeyError, match="unknown instrument"):
        master.resolve("CME.NQZ6", 200)


def test_instrument_master_rejects_overlapping_effective_ranges() -> None:
    first = _instrument_spec(effective_from_ns=100, effective_to_ns=250)
    second = _instrument_spec(effective_from_ns=200, source_ref="exchange:fixture:v2")

    with pytest.raises(ValueError, match="overlapping effective ranges"):
        InstrumentMaster((first, second))


def test_default_instrument_master_is_versioned_and_has_no_guessed_contracts() -> None:
    master = load_default_instrument_master()

    assert master.specs == ()
    assert len(master.content_sha256) == 64


def test_instrument_master_loads_effective_dated_yaml(tmp_path: Path) -> None:
    source = tmp_path / "instrument_master.yaml"
    source.write_text(
        """schema: futures-instrument-master.v1
instruments:
  - instrument_id: CME.ESZ6
    venue: CME
    root: ES
    contract_code: ESZ6
    currency: USD
    tick_size_num: 1
    tick_size_den: 4
    multiplier_num: 50
    multiplier_den: 1
    expiry_ns: 900
    first_notice_ns: 700
    last_trade_ns: 800
    session_calendar_id: CME.US_INDEX.v1
    effective_from_ns: 100
    effective_to_ns: null
    source_ref: exchange:fixture:v1
""",
        encoding="utf-8",
    )

    master = load_instrument_master(source)

    assert master.resolve("CME.ESZ6", 500).source_ref == "exchange:fixture:v1"


def test_instrument_master_refuses_unknown_catalog_schema(tmp_path: Path) -> None:
    source = tmp_path / "instrument_master.yaml"
    source.write_text("schema: futures-instrument-master.v9\ninstruments: []\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported instrument-master schema"):
        load_instrument_master(source)
