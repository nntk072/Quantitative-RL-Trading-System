# Evaluation metrics

Metric functions summarize a chronological equity curve and trade ledger.
The core performance record is framework-neutral; specialized helpers cover
trade completion, return distributions, calibration, action diversity,
matched comparisons, cost/reward attribution, and leakage diagnostics.
`classification.py` provides weighted binary classification and calibration
metrics independently of any supervised model implementation.

Research inference lives beside the metrics. `inference.py` provides
predeclared moving-block and paired-unit intervals, paired sign-flip tests,
Holm and Benjamini-Hochberg adjustments, and seed or fold variability summaries
with explicit denominators. `study_design.py` validates frozen pre-registration
records and refuses selection use of the exposed report window, and
`study_findings.py` links each finding to a frozen design and reconciled
evidence while keeping engineering throughput separate from economic claims.
Interval and test choices are fixed by the design record before outcomes are
inspected.

Partial exits are fills within a position. Unless a question is specifically
about fills, trade statistics should aggregate realized legs once per
completed position and separately report open/incomplete positions. Metrics
must state units, annualization scale, costs, and sample size.

See the [metric reference](../../docs/reference/metrics.md) and
[`evaluation/README.md`](../README.md).

## Module size exceptions

| Module | Reason |
|---|---|
| `performance.py` | Core performance metric record, ratio availability guards, and account-path summary helpers live together to keep metric units and rounding aligned. |
| `evaluation/metrics/performance.py` | Core performance metric record, ratio availability guards, and account-path summary helpers live together to keep metric units and rounding aligned. |
