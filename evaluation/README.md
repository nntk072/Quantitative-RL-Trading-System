# Evaluation

`evaluation/` applies a saved decision provider to chronological data and
turns transitions into trade, equity, metric, plot, and report evidence. It is
backend-neutral at the rollout boundary and must use compatible observation,
action, execution, and account semantics.

| Area | Responsibility |
|---|---|
| `rollout/` | Run policy decisions against a supplied environment/provider. |
| `metrics/` | Compute trade and account outcome measures. |
| `plotting/`, `reporting/` | Render equity, trade, and summary outputs. |
| `metrics/trade_setup_policy.py`, `reporting/trade_setup_plots.py` | Analyze and plot setup choice and execution behavior. |
| `reanalysis/` | Recompute analysis from preserved run evidence. |
| `ledger/` | Chunked, checksummed episode ledgers and the offline engine that turns one into a typed `EvaluationRecord` with explicit invalid, breached, incomplete, and no-trade outcomes. Shares metric definitions with `metrics/performance.py`. Also: batch evaluation of independent ledgers (`batch.py`), converter from legacy run CSVs (`legacy.py`), reconciliation with the account-state trace (`reconciliation.py`), compaction of small chunks (`compaction.py`), and a chunk-layout-independent logical fingerprint with content-addressed storage through `artifacts.BlobStore` (`fingerprint.py`, `blobs.py`). |
| `rollout/decision_tape.py`, `rollout/ledger_episode.py` | Record the action sequence of one episode as a decision tape, replay it deterministically, and write one episode as a chunked ledger. Tested on synthetic environments only. |
| `cli.py` | Evaluation command entry point. |

Evaluation should reconcile from trade/equity ledgers. It reports observed
historical outcomes, not a guarantee of future performance. Previously
exposed periods must not be represented as untouched confirmation.

The supervised candidate controls use the upstream CPU LightGBM classifier
through the optional `supervised` project extra (`uv sync --extra supervised`).
Their model bundle stores LightGBM's native model string with feature order,
calibration, threshold, and data/config identities; it does not use pickle.

See the [evaluation guide](../docs/reference/packages/evaluation.md),
[evaluation flow](../docs/architecture/data_flow.md), and
[validation protocol](../docs/research/validation_protocol.md).

## Replay and reporting path

The rollout layer obtains an action from a backend-neutral decision provider
and advances the configured environment. It records account and trade events;
metrics, diagnostic breakdowns, plots, and Markdown/JSON exports should be
derived from these same ledgers. Reanalysis reads preserved artifacts and
recomputes selected views without retraining the policy.

Chart inputs and shared overlay models are described in the local
[plotting guide](plotting/README.md).

Evaluation configuration must identify the data interval, observation/action
schema, tick or bar execution mode, costs, and account guardrails. If any of
these differ from training, declare the difference and its purpose. A summary
metric is not a substitute for examining trade exits, exposure, cost, and
drawdown paths. Focused tests live in `tests/unit/evaluation/`; backtest and
end-to-end reporting tests are under `tests/integration/`.

## Purpose

Evaluation replays trained policies and produces metrics, reports, charts, and reconciliation outputs.

## Public API

Package-level exports cover `WFSplit` and `purged_walk_forward`; bootstrap,
calibration, distribution, performance, and temporal metrics; run-summary and
comparison builders; `run_episode` and `evaluate_provider`; and the
always-no-trade and random-eligible-setup baselines. Candidate replay also
exports `RegisteredHorizonMapping`, `CandidateConditionalOutcome`,
`CandidateBinaryLabel`, and `CandidateLabelCriterion` for identity-bearing
execution horizons and resolved supervised labels. The complete supported
re-export list is declared in `evaluation/__init__.py`. Plotting, artifact
writing, and checkpoint reanalysis APIs remain in their documented
subpackages rather than being re-exported here.

## Invariants

Do not select models, checkpoints, or thresholds on the locked report period. Reports must preserve source, split, and run identity.
## Module size exceptions

| Module | Reason |
| --- | --- |
| `reporting/account_state_trace_reconciliation.py` | The report compares account, trade, and provider traces through one reconciliation pipeline; split boundaries need fixture coverage for each artifact shape. |
| `reporting/policy_decision_reconciliation.py` | Policy decisions, eligibility masks, action schemas, and ledger rows are reconciled together; extraction needs a characterized cross-artifact fixture set. |
| `plotting/order_chart_data.py` | Order and fill annotations share timestamp normalization and chart joins; separating them needs export and order-chart golden comparisons. |
| `rollout/trained_policy_rollout.py` | Checkpoint restoration, vector rollout, and artifact writing share lifecycle state; split only after a complete rollout fixture exercises failure and success paths. |
| `reanalysis/checkpoint_reanalysis.py` | Checkpoint schema, deterministic action mode, split evaluation, and output provenance form one entry workflow; extraction needs frozen train-only fixtures. |
| `plotting/orders/charts.py` | Price-with-orders and per-trade charts share position, fill, and price helpers; separating them needs the order-chart golden comparisons. |
| `trade_ideas/report.py` | `TradeIdeaPages` renders every page of the trade-idea report from one `ReportInputs` object; splitting by page needs a rendered-page comparison for each page. |
| `supervised_controls.py` | Model fitting, development calibration, threshold freeze, and bundle reload are one reusable supervised lifecycle; extraction needs shared caller fixtures for every model family. |
