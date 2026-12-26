# Integrations · `rithmic.historical`

This page contains 4 public callable records owned by `integrations.rithmic.historical`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `RithmicM1ArchiveReceipt`

**Kind:** class · **Status:** stable · **Owner:** `integrations.rithmic.historical`

**Purpose:** Bind one local Rithmic Last M1 archive to a contract and half-open request.

**Exact API:** {py:obj}`integrations.rithmic.historical.RithmicM1ArchiveReceipt` · **Source:** [integrations/rithmic/historical.py:28](../../../../integrations/rithmic/historical.py#L28)

**Inputs and outputs:**

**Observed usage:**

1. [test fixture: `_write_archive`](../../../../tests/unit/integrations/rithmic/test_historical.py#L44)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    (root / "_audit_latest_run.csv").write_text(
        "contract,kind,start_utc,end_utc_exclusive,status,duplicate_rows,warnings\n"
        "NQH7,minutes,2026-12-17T23:00:00.000000Z,2026-12-17T23:02:00.000000Z,verified,0,[]\n",
        encoding="utf-8",
    )
    return RithmicM1ArchiveReceipt(
        root=root,
        provider_contract="NQH7",
        instrument_id=_INSTRUMENT,
        cme_contract_code="NQH27",
        start=_START,
        end=_END,
        source_version="async-rithmic==1.6.6",
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicM1HistorySource`

**Kind:** class · **Status:** stable · **Owner:** `integrations.rithmic.historical`

**Purpose:** Resolve local Rithmic M1 CSV archives through the market dataset contract.

**Exact API:** {py:obj}`integrations.rithmic.historical.RithmicM1HistorySource` · **Source:** [integrations/rithmic/historical.py:65](../../../../integrations/rithmic/historical.py#L65)

**Observed usage:**

1. [test fixture: `_source`](../../../../tests/unit/integrations/rithmic/test_historical.py#L87)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
                effective_to_ns=_ns(_END),
                source_ref="test-fixture",
            ),
        )
    )
    return RithmicM1HistorySource(archives={"nq-smoke": receipt}, instrument_master=master), receipt
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicM1HistorySource.load`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.historical`

**Purpose:** Verify and normalize Last M1 rows for one logical futures-bar request.

**Exact API:** {py:obj}`integrations.rithmic.historical.RithmicM1HistorySource.load` · **Source:** [integrations/rithmic/historical.py:131](../../../../integrations/rithmic/historical.py#L131)

**Inputs and outputs:**

- **Args:**

  ```text
  reference: Dataset identity, half-open UTC interval, schema, and expected provenance.
  ```

- **Returns:**

  ```text
  Validated futures-bar events; source sequence and receive time remain unset when the
  archived CSV does not supply them.
  ```

- **Raises:**

  ```text
  KeyError: If the dataset ID has no registered Rithmic archive.
  ValueError: If request identity, archive hashes, audit windows, mapping, timestamps,
      prices, volumes, or normalized bar rows are invalid.
  ```

**Observed usage:**

1. [test fixture: `test_rithmic_m1_source_verifies_archive_and_maps_bar_end_to_availability`](../../../../tests/unit/integrations/rithmic/test_historical.py#L112)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_rithmic_m1_source_verifies_archive_and_maps_bar_end_to_availability(
    tmp_path: Path,
) -> None:
    source, receipt = _source(tmp_path)

    dataset = source.load(_reference(source, receipt))

    assert len(dataset.events) == 2
    first, second = dataset.events
    assert first["event_time"] == _ns(_START)
    assert first["available_at"] == _ns(_START + timedelta(minutes=1))
# … caller assertions omitted …
```

2. [test fixture: `test_rithmic_m1_source_rejects_raw_file_changed_after_manifest`](../../../../tests/unit/integrations/rithmic/test_historical.py#L134)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_rithmic_m1_source_rejects_raw_file_changed_after_manifest(tmp_path: Path) -> None:
    source, receipt = _source(tmp_path)
    raw_path = tmp_path / "NQH7" / "LastM1" / "2026" / "12" / "NQH7_minutes_sample.csv"
    raw_path.write_text(raw_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checksum"):
        source.load(_reference(source, receipt))
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`

## `RithmicM1HistorySource.provenance_id`

**Kind:** method · **Status:** stable · **Owner:** `integrations.rithmic.historical`

**Purpose:** Hash the request identity together with its raw-file and audit manifests.

**Exact API:** {py:obj}`integrations.rithmic.historical.RithmicM1HistorySource.provenance_id` · **Source:** [integrations/rithmic/historical.py:98](../../../../integrations/rithmic/historical.py#L98)

**Inputs and outputs:**

- **Args:**

  ```text
  receipt: Local archive request whose manifest and audit are hashed.
  ```

- **Returns:**

  ```text
  Lowercase SHA-256 identity for the request, archive manifest, and audit bytes.
  ```

- **Raises:**

  ```text
  TypeError: If ``receipt`` is not a :class:`RithmicM1ArchiveReceipt`.
  OSError: If the receipt root or either identity file cannot be read.
  ValueError: If an identity file escapes the archive root or is not a file.
  ```

**Observed usage:**

1. [test fixture: `_reference`](../../../../tests/unit/integrations/rithmic/test_historical.py#L103)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            event_type="futures_bar",
            version=FUTURES_BAR_SCHEMA_ID,
            fields=tuple(FUTURES_BAR_SCHEMA.names),
            time_field="event_time",
        ),
        provenance_id=source.provenance_id(receipt),
    )
```

2. [production caller: `load`](../../../../integrations/rithmic/historical.py#L165)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        end_ns = _datetime_ns(reference.end)
        receipt_start_ns = _datetime_ns(receipt.start)
        receipt_end_ns = _datetime_ns(receipt.end)
        if start_ns < receipt_start_ns or end_ns > receipt_end_ns:
            raise ValueError("dataset reference is outside the Rithmic archive request")
        if reference.provenance_id != self.provenance_id(receipt):
            raise ValueError("dataset reference does not match Rithmic archive provenance")

        root = receipt.root.resolve(strict=True)
        m1_files = _verify_file_manifest(root, receipt.provider_contract)
        _verify_audit(root, receipt)
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/runtime`
- Generated package reference: {doc}`../../generated/integrations/index`
