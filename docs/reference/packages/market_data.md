# Market data module

## Purpose

Market data supplies the observations used to build features and simulate
trades. The repository works with time-stamped OHLC bars, tick-level bid/ask
quotes, and versioned futures trade/depth events. Bar data describes market
movement at a chosen interval; exact futures events retain signed integer ticks,
contract quantities, and source availability clocks for replay.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Time-stamped bar/tick files, versioned futures event tables, instrument master, calendar, and split rules | Validated and aligned datasets, immutable event manifests, chronological period selections, and reusable data caches |

## Data flow

```mermaid
flowchart LR
    Files[Bar and tick files] --> Load[Read and validate columns and time]
    Load --> Align[Align symbols and native timeframes]
    Align --> Labels[Attach session and calendar context]
    Labels --> Split[Select chronological train or test period]
    Split --> Cache[Prepared data and reusable caches]
    Cache --> Features[Feature construction]
    Cache --> Fills[Tick execution lookup]
    Futures[Futures event table] --> Spec[Resolve effective instrument]
    Spec --> Publish[Publish verified partitions]
    Publish --> Replay[DuckDB availability ordered replay]
```

## Time and timeframe model

The active configuration selects the symbols, the available timeframes, the
timestamp convention, and any explicitly allowed derived timeframe. A bar
timestamp may mark the start of its interval; code must not treat it as the
time at which the completed bar became observable. Higher-timeframe values are
usable only after that bar has closed.

The current default timeframe set is M1, M3, M5, M10, M15, M30, H1, H4, and
D1, with US100.cash as the primary instrument and US500.cash as auxiliary
market context. Each timeframe has its own input series unless the resolved
configuration explicitly declares a derived fallback.

The dataset retains available bars from short sessions. A known shortened
session can be represented by calendar context before the session starts; it
does not need to be inferred from a day ending early. Weekends and market
closures remain gaps in the timeline rather than being filled with invented
price observations.

## Train and test periods

Raw files and cache folders are storage locations, not the definition of a
scientific split. The configured chronological boundaries determine which
rows may train the policy and which rows are reserved for evaluation. Earlier
rows may be retained for feature warm-up while still excluded from policy
training.

The current default split trains from 2024-12-30 through 2025-12-31 and
evaluates from 2026-01-01 onward. The 2026 period has already been inspected in
prior work; treat it as exploratory/report-only rather than a fresh
confirmatory holdout.

## Public API

The [public API reference](../public_api.md) lists each documented
symbol in this package with its signature and source location. Console command:
`qrl-data` (`market_data.cli:main`).

For offline futures replay, `market_data.partitioned_bars` exposes
`publish_futures_trade_dataset()` and `publish_depth_event_dataset()`. Both
validate the versioned Arrow contract and resolve each event against the
effective-dated instrument master. `market_data.dataset_sql.futures_event_tape_sql()`
reads only verified manifest-listed files and orders rows by availability,
source, channel, source sequence, and stable event index. The manifest binds
the raw receipt checksum, canonical request checksum, source version, normalized
content, and instrument-master identity. Exact duplicate event rows collapse
idempotently; reuse of one event identity with different content fails closed.

## Configuration

Owns `data`. Shares `session` with features. Keys and defaults are in the
[configuration reference](../configuration.md). Ownership follows the
owner column there; a shared section is listed under each owner.

## Invariants

- Higher-timeframe values become available only after close and are forward
  aligned, never backward filled (`AGENTS.md`).
- `purged_walk_forward()` keeps test folds non-overlapping, purges the label
  horizon, and embargoes before each test fold
  ([`walkforward.py`](../../../market_data/splits/walkforward.py)).
- Futures trade prices are signed integer ticks; quantities are contract counts.
  Sequence numbers are scoped to a source/channel pair and disambiguated by
  event index. Availability cannot precede event or receive time.
  Market-by-price depth has no fabricated order ID; MBO cancel and fill events
  preserve their separate actions and actual order IDs.
- Raw futures events use UTC event-date partitions until WP03 supplies the
  as-of venue-calendar mapping needed to derive trading dates. The manifest
  binds venue, root, contract, schema, and instrument-master content hash.

## Failure modes

Code in `market_data/` raises `ValueError`, `RuntimeError`, `FileNotFoundError`,
`SystemExit`, most common first.

## Tests

Unit tests are in `tests/unit/market_data/`. Run them with:

```bash
python -m pytest tests/unit/market_data -q
```

## Limitations

- Bar prices summarize an interval and cannot reveal every within-bar price
  path.
- Tick records may have gaps, stale quotes, or broker-specific timestamps.
- Different symbols and timeframes can have different missing intervals.
- A cache is a derived convenience; it must be rebuilt when its source data or
  feature contract changes.
- File coverage alone does not prove feed identity, permission to redistribute,
  or realistic live execution.
- Futures event publication is offline and does not fetch provider data. Feed
  entitlement, historical/live adapters, durable capture, and calendar-based
  trading-date partitioning remain separate integration work.

## Diagrams

This domain UML shows the public data concepts and the pipeline boundaries.
It omits private parsing helpers and individual file formats.

```mermaid
classDiagram
    class DatasetSource {
      +load() MarketDataset
    }
    class MarketDataset {
      +bars_by_symbol_timeframe
      +ticks_by_symbol
      +calendar_context
    }
    class MarketEventSchema {
      +timestamp
      +symbol
      +timeframe
      +price_fields
    }
    class TickBook {
      +quotes_at(time) TickExecutionQuote
    }
    class WFSplit {
      +train_indices
      +test_indices
      +purge_indices
    }
    class Loader
    class TimeframeAligner
    class CacheStore
    DatasetSource --> Loader : supplies files
    Loader --> MarketDataset : validates and loads
    MarketDataset *-- MarketEventSchema : conforms to
    MarketDataset --> TimeframeAligner : aligned streams
    MarketDataset --> WFSplit : chronological selection
    MarketDataset --> TickBook : execution quotes
    TimeframeAligner --> CacheStore : prepared data
    CacheStore --> FeatureBuilder : feeds
    TickBook --> BacktestEngine : fill lookup
```

## Implementation reference

The market-data module owns file loading, timeframe alignment, split handling,
and cache preparation. Reusable bar/tick cache identity and completion checks
are described in the local [cache guide](https://github.com/nntk072/Quantitative-RL-Trading-System/blob/main/market_data/cache/README.md).
Data files and split settings are selected by the configuration module.
