# Ticks and resampling contract

**Source of truth:** `market_data/loading/ticks.py; market_data/transforms/resample.py`

## Purpose

This reference records the small set of input and behavior contracts needed to implement or review this subject. The linked implementation remains authoritative.

## Inputs

| Name | Type | Unit or meaning | Validation |
|---|---|---|---|
| Timestamp index | pandas index | Source row time in configured timezone | Must preserve chronology and availability semantics |
| Feature or market values | pandas Series/DataFrame | Values described in the subject guide | Validate schema at the source boundary |

## Outputs

| Contract | Meaning | Implementation |
|---|---|---|
| Quote lookup | First admissible quote at or after requested time | `TickBook.quote_at` |
| OHLC | First open, max high, min low, last close | `resample` |
| Activity | Sum activity fields; average spread | `resample` |

## Configuration and schemas

- Canonical settings: [configuration reference](../configuration.md) and `config/base/default.yaml`.
- Subject explanation: [subject guide](../../subjects/data-and-features/ticks-and-resampling.md).
- Tests and edge cases are listed in that guide's Verify section.

## Errors and limits

- The reference does not establish feed completeness or trading performance.
- Changes to the behavior above require updating the implementation tests and this contract together.

## Contract details

| Item | Contract | Source |
|---|---|---|
| Tick timestamp | Raw date/time strings are localized to the supplied broker timezone during TickBook construction | `market_data/loading/ticks.py::build_tick_book` |
| Quote sides | Positive bid and ask; crossed pairs are rejected by TickBook build logic | `market_data/loading/ticks.py::build_tick_book` |
| Quote lookup | First tick at or after the requested timestamp; no stale value after end | `market_data/loading/ticks.py::TickBook` |
| M1 passthrough | `resample(m1, "M1")` returns a copy | `market_data/transforms/resample.py` |
| OHLC aggregate | First, max, min, last within each interval | `market_data/transforms/resample.py` |
| Activity aggregate | Sum volume/tick activity; mean spread | `market_data/transforms/resample.py` |

Supported timeframe identifiers are defined by `_TF_TO_RULE` in
`market_data/transforms/resample.py`. The resampler expects a time-indexed M1
frame from the bar loader.
