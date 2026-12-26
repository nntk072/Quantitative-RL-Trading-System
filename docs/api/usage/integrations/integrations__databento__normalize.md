# Integrations · `databento.normalize`

This page contains 3 public callable records owned by `integrations.databento.normalize`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `DatabentoSchema`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.normalize`

**Purpose:** Individually requested historical GLBX.MDP3 feed capabilities.

**Exact API:** {py:obj}`integrations.databento.normalize.DatabentoSchema` · **Source:** [integrations/databento/normalize.py:70](../../../../integrations/databento/normalize.py#L70)

**Observed usage:**

1. [production caller: `__post_init__`](../../../../integrations/databento/historical.py#L238)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        object.__setattr__(self, "schema", DatabentoSchema(self.schema))
        if not isinstance(self.raw_symbols, tuple) or not 1 <= len(self.raw_symbols) <= 2000:
            raise ValueError("specify one to 2000 explicit raw symbols")
        if any(
            not isinstance(symbol, str)
            or not _RAW_SYMBOL.fullmatch(symbol)
# … caller assertions omitted …
```

2. [production caller: `normalize_record`](../../../../integrations/databento/normalize.py#L436)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    schema = DatabentoSchema(schema)
    if type(record_index) is not int or not 0 <= record_index <= (_I64_MAX - 31) // 32:
        raise ValueError("record_index is outside the supported range")
    event = event_time_ns(record)
    receive = receive_time_ns(record, schema)
    earliest = event + MINUTE_NS if receive is None else max(event, receive)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `NormalizedBar`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.normalize`

**Purpose:** Exact OHLCV with the vendor's start stamp and causal close availability.

**Exact API:** {py:obj}`integrations.databento.normalize.NormalizedBar` · **Source:** [integrations/databento/normalize.py:29](../../../../integrations/databento/normalize.py#L29)

**Inputs and outputs:**

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = NormalizedBar(...)
```

**Lifecycle context:** Exact OHLCV with the vendor's start stamp and causal close availability.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `normalize_record`

**Kind:** function · **Status:** stable · **Owner:** `integrations.databento.normalize`

**Purpose:** Normalize one SDK record without floating-point timestamps, prices, or quantities.

**Exact API:** {py:obj}`integrations.databento.normalize.normalize_record` · **Source:** [integrations/databento/normalize.py:400](../../../../integrations/databento/normalize.py#L400)

**Inputs and outputs:**

- **Args:**

  ```text
  record: Market-data record decoded by the SDK for the selected schema.
  schema: Requested provider schema. TBBO snapshots describe the book before the trade.
  instrument: Canonical instrument definition effective at the event time.
  record_index: Zero-based distinct market record ordinal in the source archive. It must
      fit the local event-index range, which reserves 32 index slots per source record.
  observed_at_ns: Optional actual observation time. Without it, OHLCV is available one
      minute after its start stamp, while other feeds use the later of event and receive
      time. When supplied, it becomes the availability time and must be no earlier than
      that feed-specific minimum. Use it for captured data and publication-latency studies.
  allow_order_ids: Whether the MBO entitlement permits retaining supplied order IDs.
  ```

- **Returns:**

  ```text
  A tuple of zero or more exact normalized rows. OHLCV produces one bar; trade and depth
  feeds may produce multiple rows, and an ignored MBO ``N`` action produces no rows.
  Aggregate snapshots sharing a record ordinal replace the book as a group. OHLCV has no
  supplied receive time, sequence, channel, or flags.
  ```

- **Raises:**

  ```text
  ValueError: If the schema, source ordinal, timestamps, or market fields are invalid; if
      receive time precedes event time; if observation is earlier than the record's
      earliest availability or outside the supported timestamp range; if OHLCV is not
      minute-aligned; if the MBO action, aggregation mode, side, or order-ID rights are
      unsupported; or if a price, quantity, or book violates its exact instrument units.
  ```

**Observed usage:**

1. [production caller: `iter_rows`](../../../../integrations/databento/historical.py#L1030)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            _verify_metadata(metadata, receipt.request, bounds)
            for record in _unique_market_records(store, schema, bounds):
                raw = _mapping_for(metadata, record, schema)
                instrument_id = self._raw_symbol_aliases[raw]
                instrument = self._instrument_master.resolve(instrument_id, event_time_ns(record))
                yield from normalize_record(
                    record,
                    schema,
                    instrument,
                    record_index=record_index,
                    allow_order_ids=receipt.request.allow_order_ids,
                )
                record_index += 1
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
