# Features module

## Purpose

Features turn raw prices, quotes, and calendar information into the numerical
observations a policy can use. This module describes the market state; it does
not decide whether a trade should be placed.

## Inputs and outputs

| Receives | Produces |
|---|---|
| Aligned bars, quotes, session/calendar context, and feature settings | Causal feature matrix and the metadata needed to reuse or rebuild its cache |

## Feature construction

```mermaid
flowchart LR
    Bars[Completed bars by timeframe] --> Indicators[Price and indicator features]
    Bars --> Structure[Swings, gaps, and market structure]
    Calendar[Sessions and scheduled closes] --> Context[Calendar and session context]
    Indicators --> Matrix[Aligned feature matrix]
    Structure --> Matrix
    Context --> Matrix
    Matrix --> Normalize[Train-fitted normalization]
    Normalize --> Observation[Policy observation]
```

The available feature families include price and volatility measures,
technical indicators, session information, and structural context such as
swings, fair-value gaps, inverse gaps, liquidity references, and order blocks
when enabled by configuration. Their presence in the feature set does not mean
that the policy must trade from them.

Indicators and structural context are calculated on their source timeframe
and aligned to the M1 decision timeline only when the source candle is
complete. In the default setup the available streams are M1, M3, M5, M10,
M15, M30, H1, H4, and D1.

## Causality rules

- A feature at a decision time may use only information observable by that
  time.
- A higher-timeframe candle is not complete until its interval closes. Its
  final high, low, and close must not appear earlier.
- Normalization statistics are fitted using training observations only and
  then reused on later periods.
- Session eligibility is context for a decision; it must not silently delete
  market bars from the feature history.
- Historical levels need validity and invalidation rules. A broken or expired
  level must not remain an active reference merely because it is in a cache.

## Feature cache

Feature caches allow different model variants to reuse the same prepared
observations when their feature inputs and definitions match. A changed data
source, feature option, timeframe input, or normalization scope requires a
cache miss or rebuild. Cache identity is an internal correctness mechanism,
not part of the human explanation of a feature.

## Public API

The [public API reference](../reference/public_api.md) lists each documented
symbol in this package with its signature and source location. The package
defines no console command.

## Configuration

Owns `features`. Shares `session` with market data. Keys and defaults are in the
[configuration reference](../reference/configuration.md). Ownership follows the
owner column there; a shared section is listed under each owner.

## Invariants

- Features are causal. Higher-timeframe values become available only after their
  bar closes and are forward aligned, never backward filled
  ([AGENTS.md](../../AGENTS.md)).
- Normalization and fitted state use training rows only
  ([AGENTS.md](../../AGENTS.md)).
- Session is an eligibility mask; bars are not removed from the feature dataset.
- Cache identity includes the feature version and a content hash; a manual
  version bump alone is insufficient ([AGENTS.md](../../AGENTS.md)).
- VWAP code is kept but switched off: `features.vwap_session` is `false` in
  `config/base/default.yaml`.

## Failure modes

Code in `features/` raises `ValueError`, `TypeError`, `FileNotFoundError`,
`RuntimeError`, most common first.

## Tests

Unit tests are in `tests/unit/features/`. Run them with:

```bash
python -m pytest tests/unit/features -q
```

## Limitations

Features expose measurements and candidate context; they do not prove that a
pattern predicts future returns. More timeframes and feature families increase
input size and may increase computation without improving the policy.

## Diagrams

This domain UML maps the feature-building contract, derived context, and cache.
Internal indicator helpers are intentionally grouped by responsibility.

```mermaid
classDiagram
    class InputSchema {
      +timeframes
      +feature_names
      +normalization_contract
    }
    class InputView {
      +bars
      +quotes
      +calendar_context
    }
    class FeatureBuilder {
      +build(InputView) FeatureMatrix
    }
    class FeatureMatrix {
      +values
      +timestamps
      +feature_names
    }
    class IndicatorFeatures
    class StructureFeatures
    class SessionFeatures
    class TrainNormalizer {
      +fit(train_rows)
      +transform(rows)
    }
    class FeatureCache {
      +identity
      +load_or_build()
    }
    InputView --> FeatureBuilder
    InputSchema --> FeatureBuilder : validates
    FeatureBuilder --> IndicatorFeatures : derives
    FeatureBuilder --> StructureFeatures : derives
    FeatureBuilder --> SessionFeatures : derives
    FeatureBuilder --> FeatureMatrix : assembles
    FeatureMatrix --> TrainNormalizer : normalized by
    FeatureMatrix --> FeatureCache : persisted as
    FeatureMatrix --> ObservationSchema : supplies
```

## Implementation reference

Feature building and cache preparation live in the `features/` and
`market_data/` modules. The model receives the aligned matrix through the
observation contract.
