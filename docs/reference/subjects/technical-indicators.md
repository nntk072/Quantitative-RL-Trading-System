# Technical indicators contract

**Source of truth:** `features/technical/indicators.py`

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
| EMA | Trailing exponentially weighted average | `ema` |
| ATR | Trailing true range average | `atr` |
| VWAP | Session-reset activity-weighted price | `vwap_level` |

## Configuration and schemas

- Canonical settings: [configuration reference](../configuration.md) and `config/base/default.yaml`.
- Subject explanation: [subject guide](../../subjects/data-and-features/technical-indicators.md).
- Tests and edge cases are listed in that guide's Verify section.

## Errors and limits

- The reference does not establish feed completeness or trading performance.
- Changes to the behavior above require updating the implementation tests and this contract together.

## Contract details

| Function | Inputs | Output |
|---|---|---|
| `ema` | Series, positive span | Aligned exponentially weighted Series |
| `rsi` | Close Series, period | Aligned RSI Series |
| `macd` | Close Series, fast/slow/signal spans | MACD line, signal, histogram |
| `atr` | OHLC frame, period | Named `atr` Series |
| `adx` | OHLC frame, period | ADX, plus DI, minus DI columns |
| `bollinger` | Close Series, period and multiplier | Percent-B, normalized width, midpoint |
| `stochastic` | OHLC frame, K and D periods | K and D columns |
| `vwap_level` | OHLC, `session_id`, activity count | Session-reset tick-count VWAP |

Exact default periods and selected families are in `config/base/default.yaml`
and `docs/reference/feature_catalog.md`. The implementation owns behavior.
