"""Exact, effective-dated futures instrument definitions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib.resources import files
from pathlib import Path
from typing import Any, Final, cast

import yaml

INSTRUMENT_MASTER_SCHEMA: Final = "futures-instrument-master.v1"
_I64_MIN: Final = -(2**63)
_I64_MAX: Final = 2**63 - 1


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    """One effective-dated futures contract definition.

    Tick size and contract multiplier are exact positive rational values. Prices
    passed to :meth:`price_to_ticks` may be negative because some futures markets
    permit negative prices.
    """

    instrument_id: str
    venue: str
    root: str
    contract_code: str
    currency: str
    tick_size_num: int
    tick_size_den: int
    multiplier_num: int
    multiplier_den: int
    expiry_ns: int | None
    first_notice_ns: int | None
    last_trade_ns: int | None
    session_calendar_id: str
    effective_from_ns: int
    effective_to_ns: int | None
    source_ref: str

    def __post_init__(self) -> None:
        """Validate identity, exact units, effective range, and contract dates."""
        for field_name in (
            "instrument_id",
            "venue",
            "root",
            "contract_code",
            "session_calendar_id",
            "source_ref",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{field_name} must be a non-empty canonical string")
        if not isinstance(self.currency, str) or (
            len(self.currency) != 3
            or not self.currency.isascii()
            or not self.currency.isalpha()
            or self.currency != self.currency.upper()
        ):
            raise ValueError("currency must be a three-letter uppercase code")
        for field_name in ("tick_size_num", "tick_size_den", "multiplier_num", "multiplier_den"):
            value = getattr(self, field_name)
            if type(value) is not int or not 0 < value <= _I64_MAX:
                raise ValueError(f"{field_name} must be a positive 64-bit integer")
        tick_size = Fraction(self.tick_size_num, self.tick_size_den)
        multiplier = Fraction(self.multiplier_num, self.multiplier_den)
        object.__setattr__(self, "tick_size_num", tick_size.numerator)
        object.__setattr__(self, "tick_size_den", tick_size.denominator)
        object.__setattr__(self, "multiplier_num", multiplier.numerator)
        object.__setattr__(self, "multiplier_den", multiplier.denominator)
        _validate_timestamp("effective_from_ns", self.effective_from_ns)
        _validate_optional_timestamp("effective_to_ns", self.effective_to_ns)
        if self.effective_to_ns is not None and self.effective_to_ns <= self.effective_from_ns:
            raise ValueError("effective_to_ns must be after effective_from_ns")
        dates = (
            ("first_notice_ns", self.first_notice_ns),
            ("last_trade_ns", self.last_trade_ns),
            ("expiry_ns", self.expiry_ns),
        )
        for field_name, value in dates:
            _validate_optional_timestamp(field_name, value)
        present_dates = [value for _, value in dates if value is not None]
        if present_dates != sorted(present_dates):
            raise ValueError("first notice, last trade, and expiry dates must be ordered")

    @property
    def tick_size(self) -> Fraction:
        """Return the exact price increment.

        Returns:
            Tick size as a reduced rational number of price units.
        """
        return Fraction(self.tick_size_num, self.tick_size_den)

    @property
    def multiplier(self) -> Fraction:
        """Return the exact contract multiplier.

        Returns:
            Contract multiplier as a reduced rational number of currency units per price unit.
        """
        return Fraction(self.multiplier_num, self.multiplier_den)

    def price_to_ticks(self, price: str | Decimal | int) -> int:
        """Convert an exact decimal price to integer ticks.

        Args:
            price: Decimal text, ``Decimal``, or integer price. Floats are refused
                because their binary representation can hide off-grid values.

        Returns:
            Signed integer ticks, including negative values when the contract allows them.

        Raises:
            TypeError: If ``price`` is a float or an unsupported type.
            ValueError: If the price is invalid or does not lie on the tick grid.
        """
        if isinstance(price, str):
            try:
                decimal_price = Decimal(price)
            except InvalidOperation as exc:
                raise ValueError("price must be a finite decimal value") from exc
        elif isinstance(price, Decimal):
            decimal_price = price
        elif type(price) is int:
            decimal_price = Decimal(price)
        else:
            raise TypeError("price must be a decimal string, Decimal, or integer")
        if not decimal_price.is_finite():
            raise ValueError("price must be a finite decimal value")
        if decimal_price != 0:
            parts = decimal_price.as_tuple()
            if not isinstance(parts.exponent, int):
                raise ValueError("price must be a finite decimal value")
            exponent = parts.exponent
            for digit in reversed(parts.digits):
                if digit != 0:
                    break
                exponent += 1
            if exponent < -18 or abs(decimal_price).adjusted() > 37:
                raise ValueError("price exceeds the supported 64-bit tick range")
        tick_count = Fraction(decimal_price) / self.tick_size
        if tick_count.denominator != 1:
            raise ValueError("price must lie on a whole number of ticks")
        if not _I64_MIN <= tick_count.numerator <= _I64_MAX:
            raise ValueError("price exceeds the supported 64-bit tick range")
        return tick_count.numerator


@dataclass(frozen=True, slots=True)
class InstrumentMaster:
    """Immutable instrument definitions with deterministic lookup and identity."""

    specs: tuple[InstrumentSpec, ...]

    def __post_init__(self) -> None:
        """Sort definitions and reject overlapping ranges for the same instrument."""
        specs = tuple(self.specs)
        if not all(isinstance(spec, InstrumentSpec) for spec in specs):
            raise TypeError("specs must contain only InstrumentSpec values")
        ordered = tuple(
            sorted(specs, key=lambda spec: (spec.instrument_id, spec.effective_from_ns))
        )
        for previous, current in zip(ordered, ordered[1:], strict=False):
            if previous.instrument_id != current.instrument_id:
                continue
            if (
                previous.effective_to_ns is None
                or current.effective_from_ns < previous.effective_to_ns
            ):
                raise ValueError(
                    f"overlapping effective ranges for instrument {current.instrument_id!r}"
                )
        object.__setattr__(self, "specs", ordered)

    @property
    def content_sha256(self) -> str:
        """Hash the canonical master schema and sorted instrument definitions.

        Returns:
            Lowercase SHA-256 digest of the semantic master content.
        """
        payload = {
            "schema": INSTRUMENT_MASTER_SCHEMA,
            "specs": [asdict(spec) for spec in self.specs],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def resolve(self, instrument_id: str, as_of_ns: int) -> InstrumentSpec:
        """Resolve the definition whose half-open effective range contains ``as_of_ns``.

        Args:
            instrument_id: Canonical local instrument identity.
            as_of_ns: UTC nanoseconds used to select the effective revision.

        Returns:
            The unique effective :class:`InstrumentSpec`.

        Raises:
            KeyError: If the instrument is unknown or has no effective definition at that time.
            ValueError: If ``as_of_ns`` is not a non-negative 64-bit timestamp.
        """
        _validate_timestamp("as_of_ns", as_of_ns)
        for spec in self.specs:
            if spec.instrument_id != instrument_id or as_of_ns < spec.effective_from_ns:
                continue
            if spec.effective_to_ns is None or as_of_ns < spec.effective_to_ns:
                return spec
        if any(spec.instrument_id == instrument_id for spec in self.specs):
            raise KeyError(
                f"no effective instrument definition for {instrument_id!r} at {as_of_ns}"
            )
        raise KeyError(f"unknown instrument {instrument_id!r}")


def load_instrument_master(path: str | Path) -> InstrumentMaster:
    """Load and validate a versioned YAML instrument master.

    Args:
        path: YAML file path containing the exact versioned master schema.

    Returns:
        Immutable instrument definitions sorted by identity and effective time.

    Raises:
        OSError: If ``path`` cannot be read.
        ValueError: If the YAML, schema, definitions, or effective ranges are invalid.
    """
    raw = Path(path).read_bytes()
    return _parse_instrument_master(raw)


def load_default_instrument_master() -> InstrumentMaster:
    """Load the packaged, versioned instrument master.

    The default catalog is intentionally empty until official contract and
    effective-date evidence is registered.

    Returns:
        Immutable instrument definitions from the packaged catalog.

    Raises:
        OSError: If the package resource cannot be read.
        ValueError: If the packaged YAML or any definition is invalid.
    """
    raw = files("market_data.futures").joinpath("instrument_master.yaml").read_bytes()
    return _parse_instrument_master(raw)


def _parse_instrument_master(raw: bytes) -> InstrumentMaster:
    """Parse strict versioned YAML bytes into validated instrument definitions.

    Args:
        raw: UTF-8 YAML document bytes.

    Returns:
        Immutable effective-dated instrument master.

    Raises:
        ValueError: If YAML syntax, schema version, fields, records, or overlap checks fail.
    """
    try:
        document = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError("instrument master is not valid YAML") from exc
    if not isinstance(document, Mapping) or set(document) != {"schema", "instruments"}:
        raise ValueError("instrument master must contain only schema and instruments")
    if document["schema"] != INSTRUMENT_MASTER_SCHEMA:
        raise ValueError(f"unsupported instrument-master schema: {document['schema']!r}")
    records = document["instruments"]
    if not isinstance(records, list):
        raise ValueError("instrument master instruments must be a list")
    required_fields = {field.name for field in fields(InstrumentSpec)}
    specs: list[InstrumentSpec] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != required_fields:
            raise ValueError(
                f"instrument definition {index} must contain every InstrumentSpec field"
            )
        try:
            specs.append(InstrumentSpec(**cast(dict[str, Any], dict(record))))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"instrument definition {index} is invalid: {exc}") from exc
    return InstrumentMaster(tuple(specs))


def _validate_timestamp(field_name: str, value: int) -> None:
    """Require a non-negative signed-64-bit UTC nanosecond timestamp.

    Args:
        field_name: Field label included in validation failures.
        value: Timestamp integer to validate.
    """
    if type(value) is not int or not 0 <= value <= _I64_MAX:
        raise ValueError(f"{field_name} must be a non-negative 64-bit nanosecond timestamp")


def _validate_optional_timestamp(field_name: str, value: int | None) -> None:
    """Validate a UTC nanosecond timestamp when the optional value is present.

    Args:
        field_name: Field label included in validation failures.
        value: Optional timestamp integer to validate.
    """
    if value is not None:
        _validate_timestamp(field_name, value)


__all__ = [
    "INSTRUMENT_MASTER_SCHEMA",
    "InstrumentMaster",
    "InstrumentSpec",
    "load_default_instrument_master",
    "load_instrument_master",
]
