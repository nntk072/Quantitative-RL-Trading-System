# Technical and price features

`features/technical/` computes measurements from bar series: indicators,
swings, and structural price levels. It describes price history and candidate
context; it does not decide whether the policy should enter or place an order.

Indicator periods and source timeframe are configuration inputs. Swing and
level outputs must be causal and carry enough timing/validity meaning for
consumers to distinguish active references from historical ones. Higher-time
frame calculations operate on that timeframe's own completed bars before
alignment to a decision clock.

Tests under `tests/unit/features/` cover indicators, pivots, swings,
structure, and alignment. Add new measurements with explicit units, warm-up,
missing-value rules, and source-candle availability. See the
[feature package guide](../README.md) and
[market-structure concept](../../docs/concepts/market_structure.md).

## UML module view

```mermaid
classDiagram
    class IndicatorsModule
    class SwingsModule
    class StructureModule
    class HtfSweepsModule
    class CompletedTimeframeBars
    class CausalTechnicalValues
    CompletedTimeframeBars ..> IndicatorsModule : indicator inputs
    CompletedTimeframeBars ..> SwingsModule : local extrema inputs
    SwingsModule ..> StructureModule : confirmed references
    StructureModule ..> HtfSweepsModule : timeframe context
    IndicatorsModule ..> CausalTechnicalValues : calculates
    HtfSweepsModule ..> CausalTechnicalValues : records availability
```

## Streaming state

`streaming.py` holds append-only state for the recursive and window indicators: EMA, ATR, RSI, MACD,
Bollinger bands, stochastic, log returns, realized volatility, time encoding, ATR-normalised price,
volume spike and Wilder ADX. Each update returns a new immutable snapshot. Each kernel matches its
batch function in `indicators.py` row for row, within a relative tolerance of 1e-10 to 1e-12, and it
refuses non-finite inputs instead of carrying them forward.

`streaming_levels.py` streams the session levels (Asian and London rolling ranges and the previous
day's range). It takes the batch's whole-history window gate as an explicit input, because the batch
decides it from the full series. Swing and structure families, higher-timeframe blocks and the
feature-graph integration of the streaming kernels are not implemented yet.

## Module size exceptions

| Module | Reason |
| --- | --- |
| `streaming.py` | The streaming kernels share one state object and its incremental update rules; splitting needs an equivalence test per family first. |
