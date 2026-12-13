# Feature causality and normalization

**Use this when:** You need to decide which bar values are available to a
feature row or how fitted normalization state is carried into validation.

## Summary and use this when

Feature construction must preserve the information boundary at each decision
timestamp. Higher-timeframe values become available at their close. Normalizer
statistics are fitted only on allowed training rows and then applied to later
rows without refitting.

- Use this guide when adding a feature or aligning a higher timeframe.
- Use the split guide for the train/test partition that defines the fit mask.
- Use the cache identity guide when changing any feature input or semantics.

## Key terms

- [Availability time](../../reference/glossary.md)
- [Training mask](../../reference/glossary.md)
- [Normalization state](../../reference/glossary.md)

## Explanation

A feature is causal when the value exposed at decision time uses only data that
was available by that time. This is a timestamp contract, not just an
indicator formula.


### The rule

`market_data/transforms/align.py::align_timeframes` forward-fills completed
higher-timeframe values onto the M1 index. With default `completed_bars=True`,
it shifts the source series before alignment. Explicit `availability_times`
are used when a shortened or gapped bar has a known close time. Neither path
backfills future values.

`features/pipeline/normalization.py::fit_rolling_zscore_state` validates a
unique, complete Boolean training mask, fits rolling state on training rows,
and serializes the final state available at the last train timestamp.
Validation and live data apply that saved state rather than fitting on their
own observations.

### Why it works this way

An open-stamped H1 candle is not complete at its open. Its final high, low,
close, and indicator values cannot be available to an earlier M1 decision. A
normalizer fit over validation rows also uses distribution information from
the future relative to the training decision.

Indicator warm-up rows may precede a fold's training rows. They supply causal
history but are excluded from fitting by the fold's train mask. This keeps the
feature calculation continuous while restricting fitted state to the fold.

### Failure modes

- Backfill copies a later source candle into earlier decision rows.
- Aligning to the open timestamp makes a final candle value visible early.
- A nullable or misaligned mask changes which rows fit the normalizer.
- Fitting a new scaler on validation or live data changes the trained input
  contract.
- Dropping bars to enforce session eligibility alters rolling context.

### Completed higher-timeframe bars

The M1 spine is the decision-time reference. For open-stamped bars, a higher
timeframe candle becomes visible at its close, not at its open. The canonical
alignment helper shifts a higher-timeframe series before forward-filling it;
when availability timestamps are provided, it aligns the value at those
close times (including shortened scheduled-session bars). Secondary symbols
are joined backward as-of so the selected source timestamp is not later than
the primary timestamp.

```text
M1 decision time t → latest source bar with availability_time ≤ t
```

Never backward-fill market inputs. When a caller has already moved an event to
its actual availability timestamp, it must not accidentally shift that event a
second time; see the `completed_bars` contract in
[`market_data/transforms/align.py`](../../../market_data/transforms/align.py).

```{figure} ../../_static/figures/higher-timeframe-alignment.svg
:alt: A higher-timeframe bar is visible only after it closes: a decision at 10:30 uses the 09:00 H1 bar, which is available from 10:00, and not the 10:00 bar, which is available from 11:00.
:width: 100%

Higher-timeframe values follow the causality rule: visible only after the bar closes, with no backward fill.
```

### Fitting statistics

The `frozen_fold` normalization mode fits rolling statistics on training
observations only, then forward-fills the final available training statistics
through validation. `legacy_masked_window` keeps its historical calendar-row
window for fitting, then carries the last training statistics through held-out
rows. State the mode with the fold/split used.

### Causality audit

For each feature, identify:

1. the raw source columns and source timeframe;
2. the event/candle completion time needed to calculate it;
3. any confirmation or invalidation delay;
4. the alignment and missing-value behavior;
5. the fitting partition for normalization;
6. a prefix test showing that appending future rows does not change past
   feature values.

The repository has prefix-causality tests for assembled and real-market
features. See [data time and validation](../../concepts/data_time_and_validation.md),
[feature catalog](../../reference/feature_catalog.md), and
[causality tests](../../../tests/unit/features/test_assembled_causality.py).

### Cache identity

The content hash includes the feature-cache version, relevant resolved feature
and session configuration, full time indexes and selected OHLCV/spread fields
for both instruments, train mask, normalization mode when non-legacy, and
timeframe inputs. Cache invalidation therefore depends on content identity as
well as `FEATURE_CACHE_VERSION`.

### Decision-time sequence

```mermaid
sequenceDiagram
    participant H as Higher-timeframe candle
    participant F as Aligned feature row
    participant P as M1-close decision
    Note over H: The candle is still forming, and its final values are unknown.
    F->>P: Before H1 close: latest completed candle
    H-->>F: H1 closes, and its final values become available
    F->>P: Next M1-close decision: completed H1 value
```


## Worked example

The [causal-feature notebook](../../tutorials/notebooks/02_causal_features.ipynb)
compares a source timeframe with the values made visible on the decision
timeline. Its example uses a bounded fixture and does not claim predictive
value.

```{toctree}
:hidden:

examples/feature-causality-and-normalization
```

See the [contract reference](../../reference/subjects/feature-causality-and-normalization.md) for a compact input and output summary.

## Tasks

- Include a prefix-invariance check when a feature transformation uses
  future-sensitive operations.
- [Build a feature cache](../../how-to/build_feature_cache.md) after the
  feature semantics and identity inputs are defined.
- Choose train and validation rows with the
  [walk-forward guide](splits-and-walk-forward.md).

## Contract

The input and output contract is kept with the [reference page](../../reference/subjects/feature-causality-and-normalization.md).

## Verify

- `tests/unit/features/test_htf_alignment.py` checks completed-bar timing and
  shortened final bars.
- `tests/unit/features/test_alignment_properties.py` checks causal alignment
  properties over generated time indexes.
- `tests/unit/features/test_feature_cache_and_fit_scope.py` checks train-mask
  fitting and state reuse.
- `tests/research/test_feature_prefix_invariance.py` checks real-market prefix
  invariance for its registered configurations.
- Research evidence: prefix tests verify a software property for their named
  inputs; they do not establish profitable trading behavior.

## Limits and common mistakes

- Causal availability depends on correct source timestamps and timeframe
  boundaries; an incorrect feed clock cannot be repaired by forward filling.
- Keep warm-up bars in the feature timeline and exclude them from fitting by
  mask when necessary.
- Do not replace the training-only rule with full-series z-scores for
  convenience.
- Inspect output prefixes and mask coverage when changing alignment behavior.

## Change checklist

For every newly derived value, identify its source interval, its availability
time, the decision timestamp that consumes it, and the training rows allowed
to fit any parameters. Keep those choices visible in the feature implementation
and its tests.

- Use a causal merge direction and ensure incomplete higher-timeframe bars are
  unavailable until their close or explicit availability timestamp.
- Test a boundary row, a gap, and a shortened final bar when the source has
  irregular intervals.
- Require a unique, aligned Boolean training mask with at least one fit row.
- Fit means and scales from training rows only; reuse the serialized state on
  validation and later live rows.
- Keep warm-up context available to trailing calculations without allowing it
  into the fitted state unless it is part of training.
- Add future-append or prefix-invariance tests when new code could read beyond
  the current row.
- Update cache identity when availability, normalization mode, or feature
  semantics affect outputs.

These checks establish software causality for the tested boundaries. Incorrect
source clocks and missing upstream observations remain separate data-quality risks.

## Review procedure

Choose a decision timestamp that falls before a higher-timeframe candle closes
and inspect the aligned value at that timestamp and at its close. Repeat for a
gap or shortened bar when those occur in the feed. For normalization, perturb
only validation values and confirm the serialized training state does not
change; then apply the original state and confirm output rows remain aligned.
Keep those checks close to the transformation and split contract so a future
caller cannot bypass them. The example notebook illustrates timing only; the
unit and property tests provide broader software coverage.

## Maintainer note

- Verified commit: `c0d982f94ab9df8b2a9ddd013d2ae9a562573529`
- Verified date: 2026-11-15
- Owner: `data_scientist_engineer`
