# Integrations · `databento.historical`

This page contains 16 public callable records owned by `integrations.databento.historical`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `DatabentoDatasetSource`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Archive approved raw DBN pages or load checksum-verified local data.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource` · **Source:** [integrations/databento/historical.py:727](../../../../integrations/databento/historical.py#L727)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DatabentoDatasetSource(client=..., decoder=..., archives=..., instrument_master=..., raw_symbol_aliases=...)
```

**Lifecycle context:** Archive approved raw DBN pages or load checksum-verified local data.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalBudget`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Record explicit prior approval for one quote and destination.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalBudget` · **Source:** [integrations/databento/historical.py:336](../../../../integrations/databento/historical.py#L336)

**Inputs and outputs:**

- **Args:**

  ```text
  quote: Per-page cost quote being approved.
  approval_id: Non-empty identifier for the prior approval.
  max_spend_usd: Finite, non-negative aggregate USD spending ceiling.
  destination: Local archive directory; the stored path is resolved during construction.
  ```

- **Returns:**

  ```text
  An approval record with a resolved destination path.
  ```

- **Raises:**

  ```text
  ValueError: If the approval identifier is empty, the ceiling is not a finite,
      non-negative ``Decimal``, or the quote total exceeds that ceiling.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = HistoricalBudget(...)
```

**Lifecycle context:** Record explicit prior approval for one quote and destination.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalQuote`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Bind the USD estimates for each time page to a request identity.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalQuote` · **Source:** [integrations/databento/historical.py:292](../../../../integrations/databento/historical.py#L292)

**Inputs and outputs:**

- **Args:**

  ```text
  request_id: Identity of the historical request being quoted.
  page_costs_usd: Non-empty tuple of finite, non-negative per-page USD estimates.
  ```

- **Returns:**

  ```text
  A quote whose aggregate estimate is available through ``total_usd``.
  ```

- **Raises:**

  ```text
  ValueError: If page estimates are not a non-empty tuple of finite, non-negative
      ``Decimal`` amounts.
  ```

**Observed usage:**

1. [production caller: `quote`](../../../../integrations/databento/historical.py#L776)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def quote(self, request: HistoricalRequest) -> HistoricalQuote:
    return HistoricalQuote(
        request.request_id, tuple(self._quote_page(request, bounds) for bounds in request.pages)
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalReceipt`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Describe checksum-bound DBN pages available for local decoding.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalReceipt` · **Source:** [integrations/databento/historical.py:380](../../../../integrations/databento/historical.py#L380)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Scope and page plan represented by the archive.
  destination: Directory containing the request manifest and DBN pages.
  page_hashes: SHA-256 digest for each page, in request page order.
  ```

- **Returns:**

  ```text
  A receipt that can be checked against the archive and used for local decoding.
  ```

**Observed usage:**

1. [production caller: `read_receipt`](../../../../integrations/databento/historical.py#L996)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def read_receipt(request: HistoricalRequest, destination: Path) -> HistoricalReceipt:
    destination = destination.resolve()
    if _manifest(destination / "request.json").get("request_id") != request.request_id:
        raise ValueError("archive destination does not match historical request")
    hashes = tuple(
        _read_page(destination / f"page-{index:04d}", request, bounds)[0]
        for index, bounds in enumerate(request.pages)
    )
    return HistoricalReceipt(request, destination, hashes)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalRequest`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Identify a raw-symbol time range and its declared entitlement.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalRequest` · **Source:** [integrations/databento/historical.py:188](../../../../integrations/databento/historical.py#L188)

**Inputs and outputs:**

- **Args:**

  ```text
  schema: Requested Databento feed schema.
  raw_symbols: One to 2000 distinct explicit raw symbols. The request stores them sorted.
  start_ns: Inclusive UTC nanosecond start bound on the provider range axis.
  end_ns: Exclusive UTC nanosecond end bound on the provider range axis.
  entitlement_id: Non-empty identifier for the entitlement authorizing this request.
  page_span_ns: Maximum duration of one page, in nanoseconds, at most one day.
  allow_order_ids: Whether the entitlement permits MBO order identifiers; this must be
      true exactly for MBO requests.
  ```

- **Returns:**

  ```text
  A validated request with its schema normalized to ``DatabentoSchema`` and raw symbols
  stored in sorted order.
  ```

- **Raises:**

  ```text
  ValueError: If symbols are not distinct explicit raw symbols, bounds are invalid,
      the page plan is too large, the entitlement identifier is empty, the page span is
      invalid, or MBO order-ID rights do not match the schema.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = HistoricalRequest(...)
```

**Lifecycle context:** Identify a raw-symbol time range and its declared entitlement.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoDatasetSource.fetch`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Resume approved SDK time pages and publish their raw bytes and metadata.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource.fetch` · **Source:** [integrations/databento/historical.py:806](../../../../integrations/databento/historical.py#L806)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Validated historical scope to archive.
  budget: Approval matching the request, page quote, and destination.
  destination: Local directory in which page data is published.
  ```

- **Returns:**

  ```text
  Receipt containing checksums for all archived request pages.
  ```

- **Raises:**

  ```text
  ValueError: If approval does not match the request, a refreshed quote exceeds its
      approval, returned metadata differs, or archive metadata is malformed or conflicts.
  RuntimeError: If a staged paid attempt lacks its page manifest.
  OSError: If archive files cannot be created, synchronized, or renamed.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DatabentoDatasetSource(...)
result = instance.fetch(request=..., budget=..., destination=...)
```

**Lifecycle context:** This callable participates in `DatabentoDatasetSource`: Archive approved raw DBN pages or load checksum-verified local data. Related public lifecycle methods: {py:obj}`integrations.databento.historical.DatabentoDatasetSource.quote`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.fetch`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.read_receipt`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.iter_rows`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.load`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.publish_archive`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.normalized_provenance_id`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoDatasetSource.iter_rows`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Stream canonical rows from a verified archive using effective definitions.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource.iter_rows` · **Source:** [integrations/databento/historical.py:998](../../../../integrations/databento/historical.py#L998)

**Inputs and outputs:**

- **Args:**

  ```text
  receipt: Archive receipt whose pages are reverified before decoding.
  ```

- **Yields:**

  ```text
  Normalized rows in page and provider record order.
  ```

- **Raises:**

  ```text
  ValueError: If the instrument master is absent, the receipt no longer matches,
      SDK metadata differs from the request, a market record is outside its ordered
      provider range, an instrument mapping is missing or ambiguous, or record fields
      cannot be normalized with the effective instrument definition.
  KeyError: If a decoded raw symbol has no configured alias.
  OSError: If a manifest or archived DBN page cannot be read.
  Warning: If the decoder reports a truncated or incomplete DBN page.
  ```

**Observed usage:**

1. [production caller: `load`](../../../../integrations/databento/historical.py#L1083)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "received_at",
            "available_at",
        }:
            raise ValueError("dataset reference does not match a normalized historical schema")
        rows = []
        for row in self.iter_rows(receipt):
            if row["instrument_id"] != reference.instrument_id:
                continue
            if row["schema_id"] != version:
                continue
            time = row[time_field]
# … caller assertions omitted …
```

2. [production caller: `publish_archive`](../../../../integrations/databento/historical.py#L1116)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if self._instrument_master is None:
            raise ValueError("an instrument master is required to publish an archive")
        rows = list(self.iter_rows(receipt))
        if not rows:
            raise ValueError("verified archive contains no market events")
        grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
        for row in rows:
            kind = {
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoDatasetSource.load`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Load a logical dataset from its registered local checksum-bound archive.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource.load` · **Source:** [integrations/databento/historical.py:1039](../../../../integrations/databento/historical.py#L1039)

**Inputs and outputs:**

- **Args:**

  ```text
  reference: Logical dataset identity, schema, instrument, and half-open time range.
  ```

- **Returns:**

  ```text
  Dataset containing normalized rows for the requested instrument and schema whose
  selected time field falls within ``[reference.start, reference.end)``.
  ```

- **Raises:**

  ```text
  KeyError: If ``reference.dataset_id`` is not registered or a decoded raw symbol has
      no configured alias.
  ValueError: If the instrument master is absent, normalized provenance or schema
      differs, the requested time range extends beyond the archived request, or an
      archived record cannot be normalized with its effective instrument definition.
  OSError: If archive manifests or DBN pages cannot be read while verifying provenance
      or loading rows.
  Warning: If the decoder reports a truncated or incomplete DBN page.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DatabentoDatasetSource(...)
result = instance.load(reference=...)
```

**Lifecycle context:** This callable participates in `DatabentoDatasetSource`: Archive approved raw DBN pages or load checksum-verified local data. Related public lifecycle methods: {py:obj}`integrations.databento.historical.DatabentoDatasetSource.quote`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.fetch`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.read_receipt`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.iter_rows`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.load`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.publish_archive`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.normalized_provenance_id`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoDatasetSource.normalized_provenance_id`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Bind normalized identity to immutable DBN, effective definitions, and symbol aliases.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource.normalized_provenance_id` · **Source:** [integrations/databento/historical.py:1213](../../../../integrations/databento/historical.py#L1213)

**Inputs and outputs:**

- **Args:**

  ```text
  receipt: Verified archive receipt whose normalized identity is being computed.
  ```

- **Returns:**

  ```text
  Stable artifact digest over the archive, instrument definitions, symbol aliases,
  normalizer and adapter source, conversion and event-schema source, and DBN versions.
  ```

- **Raises:**

  ```text
  ValueError: If no instrument master is configured or a page manifest is malformed.
  OSError: If an archive manifest or a source file used in the identity cannot be read.
  ```

**Observed usage:**

1. [production caller: `load`](../../../../integrations/databento/historical.py#L1063)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        receipt = self._archives[reference.dataset_id]
        master = self._instrument_master
        if master is None:
            raise ValueError("an instrument master is required for a logical dataset")
        if reference.provenance_id != self.normalized_provenance_id(receipt):
            raise ValueError("dataset reference does not match normalized provenance")
        start = _datetime_ns(reference.start)
        end = _datetime_ns(reference.end)
        if start < receipt.request.start_ns or end > receipt.request.end_ns:
            raise ValueError("dataset reference is outside the archived time request")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoDatasetSource.publish_archive`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Normalize and atomically publish all immutable datasets from a verified archive.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource.publish_archive` · **Source:** [integrations/databento/historical.py:1093](../../../../integrations/databento/historical.py#L1093)

**Inputs and outputs:**

- **Args:**

  ```text
  receipt: Verified archive whose DBN pages, metadata, mappings, and hashes are checked.
  store: Root directory for immutable archive publications.
  ```

- **Returns:**

  ```text
  Published child datasets in deterministic event-kind/instrument/source order.
  ```

- **Raises:**

  ```text
  ValueError: If the instrument master, normalized rows, or archive identity is invalid.
  OSError: If staging, fsync, atomic publication, or output verification fails.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DatabentoDatasetSource(...)
result = instance.publish_archive(receipt=..., store=...)
```

**Lifecycle context:** This callable participates in `DatabentoDatasetSource`: Archive approved raw DBN pages or load checksum-verified local data. Related public lifecycle methods: {py:obj}`integrations.databento.historical.DatabentoDatasetSource.quote`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.fetch`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.read_receipt`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.iter_rows`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.load`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.publish_archive`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.normalized_provenance_id`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoDatasetSource.quote`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Return a dry-run USD estimate without initiating a paid data request.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource.quote` · **Source:** [integrations/databento/historical.py:764](../../../../integrations/databento/historical.py#L764)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Validated schema, symbols, and half-open time range to quote.
  ```

- **Returns:**

  ```text
  Quote bound to the request identity, with one estimate per page.
  ```

- **Raises:**

  ```text
  ValueError: If no SDK client is configured or a provider estimate is invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DatabentoDatasetSource(...)
result = instance.quote(request=...)
```

**Lifecycle context:** This callable participates in `DatabentoDatasetSource`: Archive approved raw DBN pages or load checksum-verified local data. Related public lifecycle methods: {py:obj}`integrations.databento.historical.DatabentoDatasetSource.quote`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.fetch`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.read_receipt`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.iter_rows`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.load`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.publish_archive`, {py:obj}`integrations.databento.historical.DatabentoDatasetSource.normalized_provenance_id`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoDatasetSource.read_receipt`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Resolve an archive by verifying request identity and each DBN checksum.

**Exact API:** {py:obj}`integrations.databento.historical.DatabentoDatasetSource.read_receipt` · **Source:** [integrations/databento/historical.py:975](../../../../integrations/databento/historical.py#L975)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Expected request scope and page plan.
  destination: Directory containing the archive.
  ```

- **Returns:**

  ```text
  Receipt with verified page hashes in request order.
  ```

- **Raises:**

  ```text
  ValueError: If request identity, page scope, checksum, or quoted page cost is invalid.
  OSError: If a manifest or page cannot be read.
  ```

**Observed usage:**

1. [production caller: `fetch`](../../../../integrations/databento/historical.py#L844)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            self._bind_archive(request, destination)
            reserved = Decimal(0)
            for index, bounds in enumerate(request.pages):
                reserved += self._fetch_page(request, budget, destination, bounds, index, reserved)
            return self.read_receipt(request, destination)
```

2. [production caller: `iter_rows`](../../../../integrations/databento/historical.py#L1018)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if self._instrument_master is None:
            raise ValueError("an instrument master is required to normalize DBN archives")
        if self.read_receipt(receipt.request, receipt.destination) != receipt:
            raise ValueError("archive no longer matches the registered receipt")
        schema = receipt.request.schema
        record_index = 0
        for index, bounds in enumerate(receipt.request.pages):
            store = self._decode(receipt.destination / f"page-{index:04d}" / "raw.dbn.zst")
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalQuote.total_usd`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Return the total quoted USD across the request.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalQuote.total_usd` · **Source:** [integrations/databento/historical.py:326](../../../../integrations/databento/historical.py#L326)

**Inputs and outputs:**

- **Returns:**

  ```text
  Sum of the immutable per-page estimates as a ``Decimal``.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = HistoricalQuote(...)
value = instance.total_usd
```

**Lifecycle context:** This callable participates in `HistoricalQuote`: Bind the USD estimates for each time page to a request identity. Related public lifecycle methods: {py:obj}`integrations.databento.historical.HistoricalQuote.total_usd`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalReceipt.provenance_id`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Return the provenance identity of the complete archived request.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalReceipt.provenance_id` · **Source:** [integrations/databento/historical.py:402](../../../../integrations/databento/historical.py#L402)

**Inputs and outputs:**

- **Returns:**

  ```text
  Stable artifact digest over the request identity and ordered page hashes.
  ```

**Observed usage:**

1. [production caller: `publish_archive`](../../../../integrations/databento/historical.py#L1167)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                        table,
                        child_root,
                        instrument_master=self._instrument_master,
                        instrument_id=instrument_id,
                        source_id=source_id,
                        raw_source_sha256=receipt.provenance_id,
                        request_sha256=receipt.request.request_id,
                        source_version=source_version,
                    )
                )
            children = sorted(staged_children, key=lambda item: item.identity)
# … caller assertions omitted …
```

2. [production caller: `normalized_provenance_id`](../../../../integrations/databento/historical.py#L1246)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            )
        )
        return artifact_id(
            "databento-normalization-v1",
            {
                "archive": receipt.provenance_id,
                "instrument_master": self._instrument_master.content_sha256,
                "raw_symbol_aliases": self._raw_symbol_aliases,
                "normalizer_sha256": file_sha256(Path(__file__).with_name("normalize.py")),
                "adapter_sha256": file_sha256(Path(__file__)),
                "instrument_conversion_sha256": file_sha256(root / "market_data/futures/specs.py"),
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalRequest.pages`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Return bounded, non-overlapping SDK request ranges.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalRequest.pages` · **Source:** [integrations/databento/historical.py:278](../../../../integrations/databento/historical.py#L278)

**Inputs and outputs:**

- **Returns:**

  ```text
  Half-open ``(start_ns, end_ns)`` pages in request order, each no longer than
  ``page_span_ns`` and together covering the full request range.
  ```

**Observed usage:**

1. [production caller: `quote`](../../../../integrations/databento/historical.py#L777)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def quote(self, request: HistoricalRequest) -> HistoricalQuote:
    return HistoricalQuote(
        request.request_id, tuple(self._quote_page(request, bounds) for bounds in request.pages)
    )
```

2. [production caller: `fetch`](../../../../integrations/databento/historical.py#L833)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        destination = destination.resolve()
        if (
            budget.quote.request_id != request.request_id
            or len(budget.quote.page_costs_usd) != len(request.pages)
            or budget.destination != destination
        ):
            raise ValueError("approval does not match the request, page plan, and destination")
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / ".fetch.lock").open("a+b") as lock:
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `HistoricalRequest.request_id`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.historical`

**Purpose:** Return the deterministic scope identity of this request.

**Exact API:** {py:obj}`integrations.databento.historical.HistoricalRequest.request_id` · **Source:** [integrations/databento/historical.py:267](../../../../integrations/databento/historical.py#L267)

**Inputs and outputs:**

- **Returns:**

  ```text
  Stable artifact digest over the dataset and all validated request fields.
  ```

**Observed usage:**

1. [production caller: `_read_page`](../../../../integrations/databento/historical.py#L509)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def _read_page(
    page: Path, request: HistoricalRequest, bounds: tuple[int, int]
) -> tuple[str, Decimal]:
    payload = _manifest(page / "page.json")
    if payload.get("request_id") != request.request_id or payload.get("bounds_ns") != list(bounds):
        raise ValueError(f"historical page scope differs from the request at {page}")
    digest = file_sha256(page / "raw.dbn.zst")
    if payload.get("raw_sha256") != digest:
        raise ValueError(f"historical DBN checksum mismatch at {page}")
    return digest, _parse_cost(payload.get("quoted_cost_usd"))
```

2. [production caller: `quote`](../../../../integrations/databento/historical.py#L777)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def quote(self, request: HistoricalRequest) -> HistoricalQuote:
    return HistoricalQuote(
        request.request_id, tuple(self._quote_page(request, bounds) for bounds in request.pages)
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
