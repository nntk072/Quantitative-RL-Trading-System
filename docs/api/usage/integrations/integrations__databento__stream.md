# Integrations · `databento.stream`

This page contains 8 public callable records owned by `integrations.databento.stream`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `DatabentoLiveCapture`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Persist one SDK live session as a raw DBN archive with recovery evidence.

**Exact API:** {py:obj}`integrations.databento.stream.DatabentoLiveCapture` · **Source:** [integrations/databento/stream.py:526](../../../../integrations/databento/stream.py#L526)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DatabentoLiveCapture(client=..., entitlement_verifier=..., clock_ns=...)
```

**Lifecycle context:** Persist one SDK live session as a raw DBN archive with recovery evidence.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `EntitlementGrant`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Verified rights returned by an approved entitlement verifier.

**Exact API:** {py:obj}`integrations.databento.stream.EntitlementGrant` · **Source:** [integrations/databento/stream.py:101](../../../../integrations/databento/stream.py#L101)

**Inputs and outputs:**

- **Args:**

  ```text
  entitlement_id: Provider rights reference that was verified.
  dataset: Dataset covered by the grant.
  schemas: Feed schemas covered by the grant.
  raw_symbols: Raw symbols covered by the grant.
  valid_from_ns: Inclusive UTC nanosecond start of grant validity.
  valid_until_ns: Exclusive UTC nanosecond end of grant validity.
  order_ids_allowed: Whether the grant permits retaining MBO order identifiers.
  evidence_sha256: SHA-256 digest identifying the verifier's rights evidence.
  ```

- **Returns:**

  ```text
  A grant value containing the verified rights scope and evidence digest.
  ```

**Observed usage:**

1. [test fixture: `_grant`](../../../../tests/unit/integrations/databento/test_stream.py#L172)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "valid_until_ns": (1 << 63) - 1,
        "order_ids_allowed": True,
        "evidence_sha256": "a" * 64,
    }
    grant.update(changes)
    return EntitlementGrant(
        entitlement_id=cast(str, grant["entitlement_id"]),
        dataset=cast(str, grant["dataset"]),
        schemas=cast(tuple[str, ...], grant["schemas"]),
        raw_symbols=cast(tuple[str, ...], grant["raw_symbols"]),
        valid_from_ns=cast(int, grant["valid_from_ns"]),
        valid_until_ns=cast(int, grant["valid_until_ns"]),
        order_ids_allowed=cast(bool, grant["order_ids_allowed"]),
        evidence_sha256=cast(str, grant["evidence_sha256"]),
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `EntitlementVerifier`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Resolve an entitlement ID against the approved rights source.

**Exact API:** {py:obj}`integrations.databento.stream.EntitlementVerifier` · **Source:** [integrations/databento/stream.py:138](../../../../integrations/databento/stream.py#L138)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = EntitlementVerifier(...)
```

**Lifecycle context:** Resolve an entitlement ID against the approved rights source.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `LiveCaptureReceipt`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Identify a closed raw DBN capture and its reconnect journal.

**Exact API:** {py:obj}`integrations.databento.stream.LiveCaptureReceipt` · **Source:** [integrations/databento/stream.py:264](../../../../integrations/databento/stream.py#L264)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Validated live subscription represented by this capture.
  destination: Directory containing the capture and its manifest.
  raw_sha256: SHA-256 digest of the archived raw DBN stream.
  journal_sha256: SHA-256 digest of the reconnect journal.
  reconnect_count: Number of reconnect markers recorded in that journal.
  coverage_verified: Whether the captured source coverage is verified.
  sequence_gaps_checked: Whether record-level sequence gaps were checked.
  reconnect_coverage_verified: Whether reconnect continuity was verified.
  ```

- **Returns:**

  ```text
  A receipt value identifying the closed capture and its reconnect evidence.
  ```

**Observed usage:**

1. [production caller: `capture`](../../../../integrations/databento/stream.py#L814)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            }
            if type(dbn_version) is int and dbn_version >= 0:
                state["dbn_version"] = dbn_version
            write_json_atomic(manifest_path, state)
            fsync_directory(destination)
            return LiveCaptureReceipt(
                request=request,
                destination=destination,
                raw_sha256=cast(str, state["raw_sha256"]),
                journal_sha256=cast(str, state["reconnect_journal_sha256"]),
                reconnect_count=journal.count,
                coverage_verified=False,
                sequence_gaps_checked=False,
                reconnect_coverage_verified=False,
            )
        except Exception as exc:
            failure = failure or exc
            if timer is not None:
                timer.cancel()
            if writer is not None:
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `LiveStreamRequest`

**Kind:** class · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Bound one live subscription to explicit symbols, rights reference, and storage/time caps.

**Exact API:** {py:obj}`integrations.databento.stream.LiveStreamRequest` · **Source:** [integrations/databento/stream.py:162](../../../../integrations/databento/stream.py#L162)

**Inputs and outputs:**

- **Args:**

  ```text
  schema: Requested Databento feed schema.
  raw_symbols: One to 2000 distinct explicit raw symbols, stored sorted.
  entitlement_id: Non-empty identifier for the declared data rights.
  max_bytes: Positive total byte ceiling shared by DBN and reconnect evidence.
  start_ns: Optional positive UTC nanosecond subscription start.
  allow_order_ids: Whether the request seeks MBO order-ID rights; true exactly for MBO.
  max_duration_seconds: Positive finite session duration in seconds, at most one day.
  ```

- **Returns:**

  ```text
  A validated request with a normalized schema and sorted raw symbols.
  ```

- **Raises:**

  ```text
  ValueError: If symbols, rights fields, timestamps, byte limits, or duration are invalid.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = LiveStreamRequest(...)
```

**Lifecycle context:** Bound one live subscription to explicit symbols, rights reference, and storage/time caps.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `DatabentoLiveCapture.capture`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Capture one verified symbol subscription into an exclusive directory.

**Exact API:** {py:obj}`integrations.databento.stream.DatabentoLiveCapture.capture` · **Source:** [integrations/databento/stream.py:592](../../../../integrations/databento/stream.py#L592)

**Inputs and outputs:**

- **Args:**

  ```text
  request: Explicit schema, symbols, start time, and rights reference.
  destination: New directory for raw DBN, reconnect journal, and manifest.
  ```

- **Returns:**

  ```text
  A receipt binding the raw archive and reconnect journal hashes.
  ```

- **Raises:**

  ```text
  ValueError: If the injected clock does not return a valid UTC nanosecond timestamp.
  FileExistsError: If the destination already exists.
  PermissionError: If current schema, symbols, or MBO rights are not verified.
  RuntimeError: If the bounded live session or storage does not close cleanly.
  OSError: If the destination, initial manifest, or directory sync cannot be created.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = DatabentoLiveCapture(...)
result = instance.capture(request=..., destination=...)
```

**Lifecycle context:** This callable participates in `DatabentoLiveCapture`: Persist one SDK live session as a raw DBN archive with recovery evidence. Related public lifecycle methods: {py:obj}`integrations.databento.stream.DatabentoLiveCapture.capture`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `EntitlementVerifier.verify`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Return current provider-backed rights or fail closed.

**Exact API:** {py:obj}`integrations.databento.stream.EntitlementVerifier.verify` · **Source:** [integrations/databento/stream.py:145](../../../../integrations/databento/stream.py#L145)

**Inputs and outputs:**

- **Args:**

  ```text
  entitlement_id: Provider rights reference supplied with the request.
  now_ns: Current UTC time in nanoseconds used for expiry validation.
  ```

- **Returns:**

  ```text
  The verified dataset, schema, symbol and order-ID scope with evidence hash.
  ```

- **Raises:**

  ```text
  PermissionError: If the provider record is missing, stale, or unverified.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = EntitlementVerifier(...)
result = instance.verify(entitlement_id=..., now_ns=...)
```

**Lifecycle context:** This callable participates in `EntitlementVerifier`: Resolve an entitlement ID against the approved rights source. Related public lifecycle methods: {py:obj}`integrations.databento.stream.EntitlementVerifier.verify`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `LiveStreamRequest.request_id`

**Kind:** method · **Status:** stable · **Owner:** `integrations.databento.stream`

**Purpose:** Return a stable identity for this subscription and its declared rights.

**Exact API:** {py:obj}`integrations.databento.stream.LiveStreamRequest.request_id` · **Source:** [integrations/databento/stream.py:241](../../../../integrations/databento/stream.py#L241)

**Inputs and outputs:**

- **Returns:**

  ```text
  Artifact digest over dataset, schema, symbols, start, caps, and entitlement scope.
  ```

**Observed usage:**

1. [production caller: `capture`](../../../../integrations/databento/stream.py#L646)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        destination.mkdir(parents=True, exist_ok=False)
        raw_path = destination / "raw.dbn"
        journal_path = destination / "reconnects.jsonl"
        manifest_path = destination / "capture.json"
        request_payload = {
            "request_id": request.request_id,
            "dataset": DATASET,
            **asdict(request),
            "schema": request.schema.value,
            "stype_in": "raw_symbol",
            "capture_started_at_ns": started_ns,
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
