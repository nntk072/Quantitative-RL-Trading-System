# Feature causality and normalization contract

**Source of truth:** `market_data/transforms/align.py; features/pipeline/normalization.py`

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
| HTF availability | Completed bar only; forward fill | `align_timeframes` |
| Fit mask | Unique, Boolean, full coverage, nonempty | `fit_rolling_zscore_state` |
| Inference | Apply stored fit state without fitting later rows | `apply_rolling_zscore_state` |

## Configuration and schemas

- Canonical settings: [configuration reference](../configuration.md) and `config/base/default.yaml`.
- Subject explanation: [subject guide](../../subjects/data-and-features/feature-causality-and-normalization.md).
- Tests and edge cases are listed in that guide's Verify section.

## Errors and limits

- The reference does not establish feed completeness or trading performance.
- Changes to the behavior above require updating the implementation tests and this contract together.

## Contract details

| Item | Contract | Source |
|---|---|---|
| M1 spine | Decision index is the reference timeline | `market_data/transforms/align.py` |
| Higher timeframe | Latest completed value only; forward fill, never backfill | `align_timeframes` |
| Explicit close time | Availability can use per-bar close timestamps | `timeframe_close_times` |
| Fit mask | Unique index, Boolean dtype, full coverage, nonempty train rows | `features/pipeline/normalization.py` |
| Fit state | Schema, mode, window, columns, as-of time, means and scales | `fit_rolling_zscore_state` |
| Later rows | Apply saved train state without refitting | `apply_rolling_zscore_state` |
