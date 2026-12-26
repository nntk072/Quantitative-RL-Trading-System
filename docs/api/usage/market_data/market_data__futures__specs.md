# Market data · `futures.specs`

This page contains 9 public callable records owned by `market_data.futures.specs`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `InstrumentMaster`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Immutable instrument definitions with deterministic lookup and identity.

**Exact API:** {py:obj}`market_data.futures.specs.InstrumentMaster` · **Source:** [market_data/futures/specs.py:158](../../../../market_data/futures/specs.py#L158)

**Observed usage:**

1. [test fixture: `_master`](../../../../tests/unit/integrations/databento/test_historical.py#L135)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _master() -> InstrumentMaster:
    return InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id="XCME:NQH4",
                venue="XCME",
                root="NQ",
                contract_code="NQH4",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=20,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="fixture-calendar",
                effective_from_ns=0,
                effective_to_ns=None,
                source_ref="synthetic fixture",
            ),
        )
    )
```

2. [test fixture: `test_finalized_capture_identity_flows_into_dataset_publication`](../../../../tests/unit/integrations/databento/test_stream.py#L293)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_raw_payload_materialization)
    identity.verify()
    monkeypatch.undo()
    instrument_master = InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id="CME.ESH6",
                venue="CME",
                root="ES",
                contract_code="ESH6",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=50,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="CME.US_INDEX.v1",
                effective_from_ns=0,
                effective_to_ns=None,
                source_ref="fixture:instrument:v1",
            ),
        )
    )
    event_time = pa.scalar(1_767_350_000_000_000_000, type=pa.timestamp("ns", tz="UTC"))
    table = pa.Table.from_pydict(
        {
            "event_time": [event_time.as_py()],
            "received_at": [event_time.as_py()],
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `InstrumentSpec`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** One effective-dated futures contract definition.

**Exact API:** {py:obj}`market_data.futures.specs.InstrumentSpec` · **Source:** [market_data/futures/specs.py:23](../../../../market_data/futures/specs.py#L23)

**Observed usage:**

1. [test fixture: `_master`](../../../../tests/unit/integrations/databento/test_historical.py#L137)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _master() -> InstrumentMaster:
    return InstrumentMaster(
        (
            InstrumentSpec(
                instrument_id="XCME:NQH4",
                venue="XCME",
                root="NQ",
                contract_code="NQH4",
                currency="USD",
                tick_size_num=1,
                tick_size_den=4,
                multiplier_num=20,
                multiplier_den=1,
                expiry_ns=None,
                first_notice_ns=None,
                last_trade_ns=None,
                session_calendar_id="fixture-calendar",
                effective_from_ns=0,
                effective_to_ns=None,
                source_ref="synthetic fixture",
            ),
        )
    )
```

2. [test fixture: `instrument`](../../../../tests/unit/integrations/databento/test_normalize.py#L18)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
return InstrumentSpec(
    instrument_id="XCME:NQH4",
    venue="XCME",
    root="NQ",
    contract_code="NQH4",
    currency="USD",
    tick_size_num=1,
    tick_size_den=4,
    multiplier_num=20,
    multiplier_den=1,
    expiry_ns=None,
    first_notice_ns=None,
    last_trade_ns=None,
    session_calendar_id="fixture",
    effective_from_ns=0,
    effective_to_ns=None,
    source_ref="synthetic fixture",
)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `load_default_instrument_master`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Load the packaged, versioned instrument master.

**Exact API:** {py:obj}`market_data.futures.specs.load_default_instrument_master` · **Source:** [market_data/futures/specs.py:241](../../../../market_data/futures/specs.py#L241)

**Inputs and outputs:**

- **Returns:**

  ```text
  Immutable instrument definitions from the packaged catalog.
  ```

- **Raises:**

  ```text
  OSError: If the package resource cannot be read.
  ValueError: If the packaged YAML or any definition is invalid.
  ```

**Observed usage:**

1. [test fixture: `test_default_instrument_master_is_versioned_and_has_no_guessed_contracts`](../../../../tests/unit/market_data/test_futures_instrument_master.py#L131)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_default_instrument_master_is_versioned_and_has_no_guessed_contracts() -> None:
    master = load_default_instrument_master()

    assert master.specs == ()
    assert len(master.content_sha256) == 64
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `load_instrument_master`

**Kind:** function · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Load and validate a versioned YAML instrument master.

**Exact API:** {py:obj}`market_data.futures.specs.load_instrument_master` · **Source:** [market_data/futures/specs.py:224](../../../../market_data/futures/specs.py#L224)

**Inputs and outputs:**

- **Args:**

  ```text
  path: YAML file path containing the exact versioned master schema.
  ```

- **Returns:**

  ```text
  Immutable instrument definitions sorted by identity and effective time.
  ```

- **Raises:**

  ```text
  OSError: If ``path`` cannot be read.
  ValueError: If the YAML, schema, definitions, or effective ranges are invalid.
  ```

**Observed usage:**

1. [test fixture: `test_instrument_master_loads_effective_dated_yaml`](../../../../tests/unit/market_data/test_futures_instrument_master.py#L162)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    source_ref: exchange:fixture:v1
""",
        encoding="utf-8",
    )

    master = load_instrument_master(source)

    assert master.resolve("CME.ESZ6", 500).source_ref == "exchange:fixture:v1"
```

2. [test fixture: `test_instrument_master_refuses_unknown_catalog_schema`](../../../../tests/unit/market_data/test_futures_instrument_master.py#L172)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_instrument_master_refuses_unknown_catalog_schema(tmp_path: Path) -> None:
    source = tmp_path / "instrument_master.yaml"
    source.write_text("schema: futures-instrument-master.v9\ninstruments: []\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported instrument-master schema"):
        load_instrument_master(source)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `InstrumentMaster.content_sha256`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Hash the canonical master schema and sorted instrument definitions.

**Exact API:** {py:obj}`market_data.futures.specs.InstrumentMaster.content_sha256` · **Source:** [market_data/futures/specs.py:184](../../../../market_data/futures/specs.py#L184)

**Inputs and outputs:**

- **Returns:**

  ```text
  Lowercase SHA-256 digest of the semantic master content.
  ```

**Observed usage:**

1. [test fixture: `test_instrument_master_resolves_half_open_effective_ranges`](../../../../tests/unit/market_data/test_futures_instrument_master.py#L112)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    master = InstrumentMaster((current, old))

    assert master.resolve("CME.ESZ6", 100) == old
    assert master.resolve("CME.ESZ6", 199) == old
    assert master.resolve("CME.ESZ6", 200) == current
    assert len(master.content_sha256) == 64
    assert master.content_sha256 == InstrumentMaster((old, current)).content_sha256
    assert master.content_sha256 != InstrumentMaster((old,)).content_sha256

    with pytest.raises(KeyError, match="no effective instrument definition"):
        master.resolve("CME.ESZ6", 99)
# … caller assertions omitted …
```

2. [test fixture: `test_default_instrument_master_is_versioned_and_has_no_guessed_contracts`](../../../../tests/unit/market_data/test_futures_instrument_master.py#L134)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_default_instrument_master_is_versioned_and_has_no_guessed_contracts() -> None:
    master = load_default_instrument_master()

    assert master.specs == ()
    assert len(master.content_sha256) == 64
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `InstrumentMaster.resolve`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Resolve the definition whose half-open effective range contains ``as_of_ns``.

**Exact API:** {py:obj}`market_data.futures.specs.InstrumentMaster.resolve` · **Source:** [market_data/futures/specs.py:197](../../../../market_data/futures/specs.py#L197)

**Inputs and outputs:**

- **Args:**

  ```text
  instrument_id: Canonical local instrument identity.
  as_of_ns: UTC nanoseconds used to select the effective revision.
  ```

- **Returns:**

  ```text
  The unique effective :class:`InstrumentSpec`.
  ```

- **Raises:**

  ```text
  KeyError: If the instrument is unknown or has no effective definition at that time.
  ValueError: If ``as_of_ns`` is not a non-negative 64-bit timestamp.
  ```

**Observed usage:**

1. [test fixture: `test_instrument_master_resolves_half_open_effective_ranges`](../../../../tests/unit/market_data/test_futures_instrument_master.py#L109)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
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
# … caller assertions omitted …
```

2. [test fixture: `test_instrument_master_loads_effective_dated_yaml`](../../../../tests/unit/market_data/test_futures_instrument_master.py#L164)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        encoding="utf-8",
    )

    master = load_instrument_master(source)

    assert master.resolve("CME.ESZ6", 500).source_ref == "exchange:fixture:v1"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `InstrumentSpec.multiplier`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Return the exact contract multiplier.

**Exact API:** {py:obj}`market_data.futures.specs.InstrumentSpec.multiplier` · **Source:** [market_data/futures/specs.py:103](../../../../market_data/futures/specs.py#L103)

**Inputs and outputs:**

- **Returns:**

  ```text
  Contract multiplier as a reduced rational number of currency units per price unit.
  ```

**Observed usage:**

1. [production caller: `_usd_notional_cents`](../../../../market_data/transforms/futures_activity.py#L291)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _usd_notional_cents(row: _TradeRow, instrument_spec: InstrumentSpec) -> Fraction:
    return (
        abs(int(row["price_ticks"]))
        * instrument_spec.tick_size
        * instrument_spec.multiplier
        * int(row["quantity"])
        * 100
    )
```

2. [production caller: `map_futures_lot_order_risk`](../../../../trading/risk/contracts.py#L332)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    stop_ticks = instrument.price_to_ticks(stop_price)
    distance_ticks = abs(stop_ticks - entry_ticks) + mapping.adverse_execution_ticks
    if distance_ticks <= 0:
        raise ValueError("stop distance must be positive")
    risk_cents = (
        Fraction(distance_ticks) * instrument.tick_size * instrument.multiplier * contracts * 100
    )
    if risk_cents.denominator != 1:
        raise ValueError("stop risk is not an integral number of cents")
    return FuturesOrderRisk(
        client_order_id,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `InstrumentSpec.price_to_ticks`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Convert an exact decimal price to integer ticks.

**Exact API:** {py:obj}`market_data.futures.specs.InstrumentSpec.price_to_ticks` · **Source:** [market_data/futures/specs.py:111](../../../../market_data/futures/specs.py#L111)

**Inputs and outputs:**

- **Args:**

  ```text
  price: Decimal text, ``Decimal``, or integer price. Floats are refused
      because their binary representation can hide off-grid values.
  ```

- **Returns:**

  ```text
  Signed integer ticks, including negative values when the contract allows them.
  ```

- **Raises:**

  ```text
  TypeError: If ``price`` is a float or an unsupported type.
  ValueError: If the price is invalid or does not lie on the tick grid.
  ```

**Observed usage:**

1. [production caller: `_price_ticks`](../../../../integrations/databento/normalize.py#L150)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _price_ticks(price: int, instrument: InstrumentSpec) -> int:
    if price == _UNDEF_PRICE:
        raise ValueError("DBN price is undefined")
    return instrument.price_to_ticks(Decimal(price).scaleb(-9))
```

2. [production caller: `_normalize_m1_files`](../../../../integrations/rithmic/historical.py#L348)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                            "instrument_id": receipt.instrument_id,
                            "venue": spec.venue,
                            "source_id": "rithmic-history",
                            "channel_id": None,
                            "schema_id": FUTURES_BAR_SCHEMA_ID,
                            "open_ticks": spec.price_to_ticks(row["open_price"]),
                            "high_ticks": spec.price_to_ticks(row["high_price"]),
                            "low_ticks": spec.price_to_ticks(row["low_price"]),
                            "close_ticks": spec.price_to_ticks(row["close_price"]),
                            "volume": volume,
                        }
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `InstrumentSpec.tick_size`

**Kind:** method · **Status:** stable · **Owner:** `market_data.futures.specs`

**Purpose:** Return the exact price increment.

**Exact API:** {py:obj}`market_data.futures.specs.InstrumentSpec.tick_size` · **Source:** [market_data/futures/specs.py:94](../../../../market_data/futures/specs.py#L94)

**Inputs and outputs:**

- **Returns:**

  ```text
  Tick size as a reduced rational number of price units.
  ```

**Observed usage:**

1. [production caller: `price_to_ticks`](../../../../market_data/futures/specs.py#L149)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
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
```

2. [production caller: `_usd_notional_cents`](../../../../market_data/transforms/futures_activity.py#L290)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _usd_notional_cents(row: _TradeRow, instrument_spec: InstrumentSpec) -> Fraction:
    return (
        abs(int(row["price_ticks"]))
        * instrument_spec.tick_size
        * instrument_spec.multiplier
        * int(row["quantity"])
        * 100
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
