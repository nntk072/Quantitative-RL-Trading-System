# Evaluation module

## Purpose

Evaluation replays a saved model on a declared period and records what the
simulated account and policy did. It answers a different question from model
training: what results did this frozen model produce under the selected replay
rules?

## Inputs and outputs

| Receives | Produces |
|---|---|
| Saved model, compatible action schema, chosen period, market data, and replay rules | Equity path, trade/fill ledger, risk outcomes, metrics, plots, and a readable result report |

## Evaluation flow

```mermaid
flowchart LR
    Checkpoint[Saved model and action schema] --> Replay[Replay decisions on a chosen period]
    Data[Bars, context, and executable quotes] --> Replay
    Replay --> Ledger[Orders, fills, trades, account and risk path]
    Ledger --> Metrics[Return, drawdown, expectancy, costs, and behavior]
    Ledger --> Figures[Equity and trade figures]
    Metrics --> Report[Human-readable result]
    Figures --> Report
```

Reports should cover both trading outcomes and how the policy produced them:
equity path, drawdown, survival, trade count, action behavior, entry ideas,
stop/target behavior, execution costs, and meaningful winning and losing
examples. Report unavailable plots or missing data as a failed report
requirement, not as if the figure existed.

## Period roles

Training data is used to fit model parameters. A validation period may support
predeclared selection. A final test is confirmatory only if it has not already
influenced architecture, configuration, or analysis decisions. Previously
inspected periods must be labeled exploratory/report-only.

## Public API

The [public API reference](../reference/public_api.md) lists each documented
symbol in this package with its signature and source location. Console command:
`qrl-evaluate` (`evaluation.cli:main`).

## Configuration

Owns `evaluation`. Shares `output` with artifacts and `quality_diagnostics` with
training. Keys and defaults are in the [configuration
reference](../reference/configuration.md). Ownership follows the owner column
there; a shared section is listed under each owner.

## Invariants

- The locked report period is never used to choose models, checkpoints, or
  thresholds ([validation protocol](../research/validation_protocol.md)).
- A session is an eligibility mask; evaluation does not remove bars to enforce
  it ([AGENTS.md](../../AGENTS.md)).
- The comment above the `evaluation` settings in `config/base/default.yaml` says
  the bars-per-session convention is recorded with every run's metrics.

## Failure modes

Code in `evaluation/` raises `ValueError`, `TypeError`, `RuntimeError`,
`FileNotFoundError`, most common first.

## Tests

Unit tests are in `tests/unit/evaluation/`. Run them with:

```bash
python -m pytest tests/unit/evaluation -q
```

## Limitations

Backtests are conditional on data quality, quote coverage, fill assumptions,
fees, risk rules, and action interpretation. A strong result on one interval or
seed does not establish robust performance. Use uncertainty estimates and
matched comparisons for claims that go beyond description.

## Diagrams

This UML connects a frozen model and evaluation case to replay outputs, metrics,
plots, and the human report.

```mermaid
classDiagram
    class EvaluationCase {
      +checkpoint
      +period
      +execution_rules
    }
    class RolloutRunner {
      +run(EvaluationCase) ReportDataset
    }
    class ModelProvider {
      +predict(observation)
    }
    class EvaluationLedger {
      +orders
      +fills
      +trades
      +equity_path
    }
    class PerformanceMetrics
    class TradeChartMetrics
    class PlotBuilder
    class ReportDataset
    class ReportRenderer {
      +render(ReportDataset)
    }
    class MetricResult {
      +name
      +value
      +sample_size
    }
    EvaluationCase --> RolloutRunner
    RolloutRunner --> ModelProvider : queries
    RolloutRunner --> EvaluationLedger : records
    EvaluationLedger --> PerformanceMetrics : summarizes
    EvaluationLedger --> TradeChartMetrics : summarizes
    PerformanceMetrics --> MetricResult
    TradeChartMetrics --> PlotBuilder
    EvaluationLedger --> ReportDataset
    MetricResult --> ReportDataset
    PlotBuilder --> ReportDataset
    ReportDataset --> ReportRenderer : rendered by
```

## Implementation reference

The `evaluation/` module owns rollouts, metrics, report assembly, and plots.
Training, validation, exploratory, and confirmatory period roles are defined
in the [validation protocol](../research/validation_protocol.md).
