# Market data

`market_data/` turns timestamped market inputs into validated datasets for
feature construction, simulation, and futures event replay. It owns loading,
cleaning, quality audits, timeframe resampling/alignment, immutable event
publication, sessions, and split boundaries; it does not define model features
or choose trading actions.

The main stages are:

```text
bar and tick files -> load/normalize -> validate time/order -> resample/align
                   -> session and split metadata -> feature/cache consumers
futures event tape -> exact-tick validation -> instrument-master resolution
                   -> immutable partitions -> deterministic DuckDB replay
```

The package is organized around loading pipelines, transformations, schemas,
input-quality reports, and command entry points. Timestamp timezone, completed-candle visibility,
missing-data handling, and split chronology are correctness contracts. A
change to resampling or alignment requires leakage and boundary tests.

## Internal stages

| Stage | Output contract | Main failure to detect |
|---|---|---|
| Loading | Normalized timestamped source tables | Wrong columns, timezone, duplicates, invalid quote fields |
| Transform | Resampled/aligned series with close-time semantics | Incomplete source bar becoming visible too early |
| Session/calendar | Context flags attached to retained timeline | Dropping bars because a session is short or closed |
| Split selection | Ordered training/evaluation views and masks | Period overlap or fitting preprocessing on evaluation rows |
| Cache | Prepared inputs tied to source/config identity | Reusing stale data after source or transform changes |

The stages keep market facts separate from policy interpretation. A
session/calendar label is context, not itself a trade filter. Missing intervals
remain explicit gaps. Resampling can aggregate extrema from multiple lower
timeframe bars, so a coarse bar's high/low need not equal one aligned fine
candle's high/low.

## Extension and validation

Add loaders or transforms behind existing package interfaces and preserve
timestamp, timezone, and sort-order contracts. Test boundary timestamps,
missing intervals, partial source windows, calendar transitions, and split
separation. Focused suites are under `tests/unit/market_data/`; feature
alignment and cache behavior are also covered in feature and integration tests.

Futures trade and depth rows use versioned Arrow contracts with integer ticks,
contract quantities, source/channel/sequence/event-index identity, and separate
event, receive, and availability clocks. Availability cannot precede event or
receive time. Exact duplicate rows are idempotent; conflicting reuse of the
same event identity is rejected. Publish through `market_data.partitioned_bars`;
the manifest binds contract and instrument-master identity, raw receipt and
request hashes, provider version, and normalized content. Raw records partition
by UTC event date until the calendar contract assigns trading dates. MBP records
keep `order_id` null; MBO retains actual order IDs and cancel/fill semantics.
Provider fetching remains a separate approved adapter operation.

See the [market-data guide](../docs/reference/packages/market_data.md),
[data flow](../docs/architecture/data_flow.md), and
[causal-feature concept](../docs/concepts/market_structure.md).

## Purpose

Market-data modules load, normalize, cache, and split bar and tick inputs for downstream features and simulation.

## Public API

Use the package loaders, transforms, cache interfaces, and chronological split helpers documented by their modules.

## Invariants

Keep timestamps and availability causal; higher-timeframe values become available after close; cache identity includes feature version and content hash.
## Module size exceptions

| Module | Reason |
| --- | --- |
| `loading/ticks.py` | Tick parsing shares vendor normalization, ordering, filtering, and cache identity; extraction needs schema and cache equivalence fixtures. |
| `partitioned_bars.py` | Schema validation, atomic publication, manifest identity, and resolution share the immutable dataset boundary across bar, quote, and depth partitions; extraction needs cross-format manifest parity tests. |
