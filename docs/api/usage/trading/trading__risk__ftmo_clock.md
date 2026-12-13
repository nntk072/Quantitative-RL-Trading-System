# Trading · `risk.ftmo_clock`

This page contains 2 public callable records owned by `trading.risk.ftmo_clock`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `FTMOMidnightSnapshotUnavailable`

**Kind:** class · **Status:** stable · **Owner:** `trading.risk.ftmo_clock`

**Purpose:** Raised when the required midnight balance/valuation state cannot be reconstructed.

**Exact API:** {py:obj}`trading.risk.ftmo_clock.FTMOMidnightSnapshotUnavailable` · **Source:** [trading/risk/ftmo_clock.py:16](../../../../trading/risk/ftmo_clock.py#L16)

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = FTMOMidnightSnapshotUnavailable(...)
```

**Lifecycle context:** Raised when the required midnight balance/valuation state cannot be reconstructed.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`

## `ftmo_trading_day`

**Kind:** function · **Status:** stable · **Owner:** `trading.risk.ftmo_clock`

**Purpose:** Return the FTMO CE(S)T calendar date of an aware timestamp.

**Exact API:** {py:obj}`trading.risk.ftmo_clock.ftmo_trading_day` · **Source:** [trading/risk/ftmo_clock.py:20](../../../../trading/risk/ftmo_clock.py#L20)

**Inputs and outputs:**

- **Args:**

  ```text
  timestamp: A timezone-aware event time (never an unlabelled broker time).
  ```

- **Returns:**

  ```text
  The corresponding Prague local calendar date.
  ```

- **Raises:**

  ```text
  ValueError: If ``timestamp`` is not a ``datetime`` or ISO string, or
      is timezone-naive.
  ```

**Observed usage:**

1. [test fixture: `build_document`](../../../../tests/integration/parity/ftmo_clock_fixture.py#L55)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def build_document() -> dict[str, Any]:
    rng = random.Random(20261215)
    cases = []
    for seconds in _instants(rng):
        instant = datetime.fromtimestamp(seconds, tz=UTC)
        cases.append({"utc_seconds": seconds, "prague_date": ftmo_trading_day(instant).isoformat()})
    return {
        "version": 1,
        "source": "trading.risk.ftmo_clock.ftmo_trading_day (zoneinfo Europe/Prague)",
        "cases": cases,
    }
```

2. [test fixture: `_run_misc_case`](../../../../tests/integration/parity/test_semantic_oracle_fixture_replay.py#L183)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
    if op == "ftmo_trading_day":
        return str(ftmo_trading_day(args["timestamp"]))
    if op == "ny_session_mask_default":
        index = pd.DatetimeIndex(args["index"])
        return [bool(v) for v in ny_session_mask(index).to_numpy()]
    if op == "ny_session_mask":
        index = pd.DatetimeIndex(args["index"])
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/trading`
- Generated package reference: {doc}`../../generated/trading/index`
