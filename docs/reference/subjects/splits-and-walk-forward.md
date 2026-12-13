# Splits and walk-forward contract

**Source of truth:** `market_data/splits/walkforward.py`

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
| Test folds | Contiguous, non-overlapping blocks | `purged_walk_forward` |
| Purge | purge_bars + max(0, label_horizon) | `purged_walk_forward` |
| Embargo | Gap immediately before test interval | `purged_walk_forward` |

## Configuration and schemas

- Canonical settings: [configuration reference](../configuration.md) and `config/base/default.yaml`.
- Subject explanation: [subject guide](../../subjects/data-and-features/splits-and-walk-forward.md).
- Tests and edge cases are listed in that guide's Verify section.

## Errors and limits

- The reference does not establish feed completeness or trading performance.
- Changes to the behavior above require updating the implementation tests and this contract together.

## Contract details

| Item | Contract | Source |
|---|---|---|
| Input | Positive row count and chronological index | `market_data/splits/walkforward.py` |
| Test blocks | Contiguous and non-overlapping | `purged_walk_forward` |
| Train end | `test_start - embargo - purge - label horizon` | `purged_walk_forward` |
| Fold feature context | Bars through validation end for causal warm-up | `features/pipeline/walkforward_feature_fitting.py` |
| Fit rows | Current fold training rows only | `features/pipeline/normalization.py` |
| Validation use | Apply fitted state; do not refit on validation data | `features/pipeline/normalization.py` |
