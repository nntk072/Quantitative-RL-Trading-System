# Features · `market_data.futures.rollover`

This page contains 1 public callable records owned by `market_data.futures.rollover`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `FuturesFeatureIdentity`

**Kind:** class · **Status:** stable · **Owner:** `market_data.futures.rollover`

**Purpose:** Mapping, selected calendar revision, roll rule, and ledger identity for futures features.

**Exact API:** {py:obj}`market_data.futures.rollover.FuturesFeatureIdentity` · **Source:** [market_data/futures/rollover.py:113](../../../../market_data/futures/rollover.py#L113)

**Observed usage:**

1. [test fixture: `test_load_verified_futures_bars_converts_ticks_and_preserves_utc`](../../../../tests/unit/market_data/test_futures_training_loader.py#L69)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            "close_ticks": pa.array([1], type=pa.int64()),
            "volume": pa.array([3], type=pa.int64()),
        },
        schema=FUTURES_BAR_SCHEMA,
    )
    identity = FuturesFeatureIdentity(
        "a" * 64,
        "b" * 64,
        "fixture-v1",
        "c" * 64,
        "d" * 64,
        roll_opportunity_witness_set_sha256(()),
    )
    master = _master()
    published = partitioned_bars.publish_derived_futures_bar_dataset(
        table,
        tmp_path / "store",
        instrument_master=master,
# … caller assertions omitted …
```

2. [test fixture: `_intent`](../../../../tests/unit/simulation/test_futures_pending_order_admission.py#L193)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    )
    master_sha = "2" * 64
    policy = _policy(round_trip_fee_cents=round_trip_fee_cents, max_contracts=max_contracts)
    account_state = _account_view(decision_ns) if account is None else account
    instrument = _instrument()
    identity = FuturesFeatureIdentity(
        contract_mapping_sha256="4" * 64,
        calendar_revision_sha256="5" * 64,
        roll_rule_id="synthetic-roll-v1",
        roll_rule_sha256="6" * 64,
        roll_ledger_sha256="7" * 64,
    )
    mapping = FuturesLotMapping(
        mapping_id="synthetic-map",
        revision="1",
        source_reference="synthetic fixture only",
        source_sha256="8" * 64,
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/features/index`
