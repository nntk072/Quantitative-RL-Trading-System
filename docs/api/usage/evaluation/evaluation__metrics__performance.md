# Evaluation · `metrics.performance`

This page contains 14 public callable records owned by `evaluation.metrics.performance`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `PerformanceMetrics`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Aggregate returns, trade statistics, and risk-breach measures for a run.

**Exact API:** {py:obj}`evaluation.metrics.performance.PerformanceMetrics` · **Source:** [evaluation/metrics/performance.py:61](../../../../evaluation/metrics/performance.py#L61)

**Observed usage:**

1. [test fixture: `test_dashboard_eval_uses_training_prefix_and_reports_metrics`](../../../../tests/unit/training/test_seed_runtime_additional_coverage.py#L412)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "equity": [100.0, 101.0],
        "trades": [],
        "n_steps": 2,
        "reward_sum": 4.0,
    }
    metrics = PerformanceMetrics(
        total_return_pct=1.0,
        total_pnl=1.0,
        sharpe=2.0,
        sortino=3.0,
        max_drawdown=0.1,
        profit_factor=1.5,
        win_rate=0.5,
        avg_trade=1.0,
        n_trades=2,
        turnover=4.0,
        ratio_availability={
            "sharpe": "available",
            "sortino": "available",
            "profit_factor": "available",
        },
        ratio_denominators={"sharpe": 1.0, "sortino": 1.0, "profit_factor": 2.0},
        ratio_sample_counts={"sharpe": 2, "sortino": 2, "profit_factor": 2},
    )
    captured: dict[str, Any] = {}

    class DashboardCallback:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
# … caller assertions omitted …
```

2. [test fixture: `test_walk_forward_validation_trains_evaluates_and_persists_one_fold`](../../../../tests/unit/training/test_walk_forward_validation_coverage.py#L181)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    monkeypatch.setattr(module, "_evaluate_final_split", fake_evaluate)
    monkeypatch.setattr(
        module,
        "calculate_metrics",
        lambda *_args, **_kwargs: PerformanceMetrics(
            sharpe=0.5,
            max_drawdown=0.0,
            total_return_pct=1.0,
            n_trades=0,
            ratio_availability={"sharpe": "available"},
            ratio_denominators={"sharpe": 1.0},
            ratio_sample_counts={"sharpe": 2},
        ),
    )
    monkeypatch.setattr(module, "evaluation_periods_per_year", lambda _cfg: 252.0)
    monkeypatch.setattr(module, "account_path_metric_inputs", lambda _result: {})
    monkeypatch.setattr(module, "strict_nonnegative_int", lambda value: max(0, int(value or 0)))
    monkeypatch.setattr(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `account_path_metric_inputs`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Return only complete, typed account-path evidence for metric calculation.

**Exact API:** {py:obj}`evaluation.metrics.performance.account_path_metric_inputs` · **Source:** [evaluation/metrics/performance.py:913](../../../../evaluation/metrics/performance.py#L913)

**Inputs and outputs:**

- **Args:**

  ```text
  result: Evaluation result containing account trace and breach evidence.
  ```

- **Returns:**

  ```text
  Validated trace, breach events, and completion flag for metric calculation.
  ```

**Observed usage:**

1. [test fixture: `existing_metrics`](../../../../tests/unit/evaluation/ledger_engine_support.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        trades=trades,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        periods_per_year=fixture.spec.periods_per_year,
        initial_balance=fixture.spec.initial_balance,
        **account_path_metric_inputs(result),
    )
```

2. [production caller: `evaluate_sampled_episodes`](../../../../evaluation/rollout/sampled_episodes.py#L109)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            result["equity"],
            trades=result["trades"],
            n_sessions=result.get("n_sessions", 1),
            n_breach_sessions=result.get("n_breach_sessions", 0),
            periods_per_year=periods_per_year,
            **account_path_metric_inputs(result),
        )
        n_steps = int(len(result["equity"]))
        n_breaches = len(result.get("breach_events") or [])
        if n_breaches:
            ended_by = "breach"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `calculate_metrics`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Pandas-friendly adapter matching the legacy ``eval.metrics`` signature.

**Exact API:** {py:obj}`evaluation.metrics.performance.calculate_metrics` · **Source:** [evaluation/metrics/performance.py:942](../../../../evaluation/metrics/performance.py#L942)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Bar-level equity curve (``pd.Series`` or sequence).
  trades: Trade records or lifecycle event ledger (typically a ``pd.DataFrame``), or None.
  n_sessions: Number of trading sessions, for ``breach_rate``.
  n_breach_sessions: Sessions in which a guardrail breach occurred.
  periods_per_year: Bars per year for annualisation.  Defaults to M1
      bars (``252 * 390``) to match the legacy evaluation runs.
  initial_balance: Account balance before the first bar.  When ``None``,
      the first value of the equity curve is used as the initial balance.
  account_state_trace: Complete per-step account snapshot DataFrame or
      sequence, when available.
  breach_events: Ordered hard-breach records from the evaluation.
  completed_data_split: Whether evaluation reached the declared split end.
  ```

- **Returns:**

  ```text
  A frozen :class:`PerformanceMetrics` instance.
  ```

- **Raises:**

  ```text
  ValueError: If ``equity`` is empty.
  ```

**Observed usage:**

1. [test fixture: `test_model_choice_probabilities_survive_rollout_and_artifact_export`](../../../../tests/integration/evaluation/test_random_eligible_setup_rollout.py#L271)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        trade_setup_actions=True,
    )
    run_dir = save_run(
        run_dir=tmp_path / "model-choice-trace",
        train_result=result,
        train_metrics=calculate_metrics(
            result["equity"],
            trades=result["trades"],
            initial_balance=100_000.0,
        ),
        train_bars=bars,
        save_plots=False,
        save_html=False,
        save_csv=True,
        report_profile="experiment_run_fast",
# … caller assertions omitted …
```

2. [test fixture: `existing_metrics`](../../../../tests/unit/evaluation/ledger_engine_support.py#L191)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "account_state_trace": trace,
        "account_state_trace_complete": fixture.spec.account_state_trace_complete,
        "breach_events": None if fixture.breach_events is None else list(fixture.breach_events),
        "completed_data_split": fixture.spec.completed_data_split,
    }
    return calculate_metrics(
        pd.Series(list(fixture.equity), dtype=float),
        trades=trades,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        periods_per_year=fixture.spec.periods_per_year,
        initial_balance=fixture.spec.initial_balance,
        **account_path_metric_inputs(result),
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `compute_metrics`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Compute the standard metric set for one evaluation run.

**Exact API:** {py:obj}`evaluation.metrics.performance.compute_metrics` · **Source:** [evaluation/metrics/performance.py:642](../../../../evaluation/metrics/performance.py#L642)

**Inputs and outputs:**

- **Args:**

  ```text
  equity_curve: Equity after each bar, starting at ``initial_balance``.
  initial_balance: Account balance before the first bar.
  trade_pnls: Per-trade PnL of closed trades, if available.
  periods_per_year: Bars per year used to annualise ratios.
  breach_count: Caller-supplied breach count retained for compatibility.
  n_sessions: Number of trading sessions in the run; used for
      ``breach_rate`` (fraction of sessions with a breach).
  n_breach_sessions: Number of distinct sessions containing a breach.
      If omitted, it is derived from ``breach_events`` when available.
  extras: Caller-specific metrics (e.g. sweep delay) merged into output.
  account_state_trace: Complete per-step account snapshots, when retained.
      Supplied session IDs and opening equity define daily returns.
  breach_events: Ordered hard-breach events, used to measure observed
      time-to-ruin or right-censor a surviving path.
  completed_data_split: Whether evaluation reached the declared split end;
      required before including its final partial session return.
  ```

- **Returns:**

  ```text
  A frozen :class:`PerformanceMetrics` instance.
  ```

- **Raises:**

  ```text
  ValueError: If the equity curve is empty or the initial balance is
      not strictly positive.
  ```

**Observed usage:**

1. [test fixture: `existing_compute_metrics`](../../../../tests/unit/evaluation/ledger_engine_support.py#L221)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    records = [dict(row) for row in fixture.trades]
    pnls, _, _ = completed_position_trade_pnls(records)
    trace = [dict(row) for row in fixture.account_state] if fixture.account_state else None
    if not fixture.spec.account_state_trace_complete:
        trace = None
    return compute_metrics(
        np.asarray(list(fixture.equity), dtype=float),
        initial_balance=fixture.spec.initial_balance,
        trade_pnls=pnls,
        periods_per_year=fixture.spec.periods_per_year,
        breach_count=fixture.spec.breach_count,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        account_state_trace=trace,
        breach_events=None if fixture.breach_events is None else list(fixture.breach_events),
        completed_data_split=fixture.spec.completed_data_split,
    )
```

2. [tutorial example: `05_evaluation · code cell 2`](../../../../docs/tutorials/notebooks/05_evaluation.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
import matplotlib.pyplot as plt
import numpy as np

from evaluation.metrics.performance import compute_metrics

equity = np.array([10_000, 10_120, 10_060, 10_240, 10_190, 10_360], dtype=float)
trade_pnls = [120.0, -60.0, 180.0, -50.0, 170.0]
metrics = compute_metrics(
    equity, initial_balance=equity[0], trade_pnls=trade_pnls, periods_per_year=5
)
print(
    {
        "return_pct": round(metrics.total_return_pct, 2),
        "max_drawdown": round(metrics.max_drawdown, 4),
        "profit_factor": round(metrics.profit_factor, 2),
        "win_rate": round(metrics.win_rate, 2),
        "trades": metrics.n_trades,
    }
)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `evaluation_periods_per_year`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Resolve annualization basis, preserving legacy M1 values for old configs.

**Exact API:** {py:obj}`evaluation.metrics.performance.evaluation_periods_per_year` · **Source:** [evaluation/metrics/performance.py:884](../../../../evaluation/metrics/performance.py#L884)

**Inputs and outputs:**

- **Args:**

  ```text
  config: Configuration values used by this operation.
  ```

- **Returns:**

  ```text
  Bars per year used to annualise returns, from the configured timeframe.
  ```

- **Raises:**

  ```text
  ValueError: If ``evaluation.periods_per_year`` is missing, not an integer, or not positive.
  ```

**Observed usage:**

1. [production caller: `_paired_interval_record`](../../../../evaluation/reporting/matched_setup_baseline_bundle.py#L318)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    intervals = paired_equity_metric_differences(
        equity,
        control_equity,
        initial_balance=float(account["initial_balance"]),
        periods_per_year=evaluation_periods_per_year(resolved_cfg),
        n_boot=int(treatment_protocol.get("n_boot", 2000)),
        level=float(treatment_protocol.get("level", 0.95)),
        rng_seed=int(treatment_protocol.get("seed", 42)),
        block_len=int(treatment_protocol.get("block_length_bars", 8)),
    )
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `max_drawdown`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Return peak-to-trough decline as a positive fraction.

**Exact API:** {py:obj}`evaluation.metrics.performance.max_drawdown` · **Source:** [evaluation/metrics/performance.py:470](../../../../evaluation/metrics/performance.py#L470)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Equity values ordered in time.
  ```

- **Returns:**

  ```text
  Largest relative decline from a running peak, in ``[0, 1]``.
  ```

**Observed usage:**

1. [tutorial example: `evaluation-metrics-inference · code cell 2`](../../../../docs/subjects/evaluation-and-research/examples/evaluation-metrics-inference.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
from math import isclose

import numpy as np

from evaluation.metrics.bootstrap import paired_metric_difference_ci
from evaluation.metrics.performance import completed_position_trade_pnls, max_drawdown

legs = [
    {"position_id": "A", "type": "tp_partial_close", "net_pnl": 4, "position_complete": False},
    {"position_id": "A", "type": "close", "net_pnl": 6, "position_complete": True},
    {"position_id": "B", "type": "tp_partial_close", "net_pnl": -2, "position_complete": False},
]
pnls, realized_fills, open_positions = completed_position_trade_pnls(legs)
assert (pnls, realized_fills, open_positions) == ([10], 3, 1)

equity = [100, 120, 90, 110]
drawdown = max_drawdown(equity)
payout = 5
economic_return = (equity[-1] + payout - equity[0]) / equity[0]
assert isclose(drawdown, 0.25)
assert isclose(economic_return, 0.15)

treatment = np.array([0.03, 0.00, 0.04, 0.01])
control = np.array([0.02, -0.01, 0.03, 0.00])
interval = paired_metric_difference_ci(
    treatment, control, np.mean, n_boot=32, rng_seed=42, block_len=2
)
assert all(isclose(value, 0.01) for value in interval.as_tuple())

print(
    f"Synthetic counts: {len(pnls)} completed, {realized_fills} realized fills, {open_positions} open"
)
print(f"Synthetic drawdown: {drawdown:.0%}, payout-aware return: {economic_return:.0%}")
print(f"Synthetic paired return difference: {interval.estimate:.2%}")
```

2. [production caller: `max_drawdown_stat`](../../../../evaluation/metrics/bootstrap.py#L247)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def max_drawdown_stat(equity: NDArray[np.float64]) -> float:
    eq = np.asarray(equity, dtype=np.float64)
    if eq.size == 0:
        return float("nan")
    return max_drawdown(eq)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `sweep_delay_breakdown`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Summarise Sweep Delay and Asian-vs-London targeting from open trades.

**Exact API:** {py:obj}`evaluation.metrics.performance.sweep_delay_breakdown` · **Source:** [evaluation/metrics/performance.py:227](../../../../evaluation/metrics/performance.py#L227)

**Inputs and outputs:**

- **Args:**

  ```text
  trade_log: The environment's ``trade_log`` list.
  delay_key: Trade-log key holding the delay in seconds.
  level_key: Trade-log key holding the swept level name.
  ```

- **Returns:**

  ```text
  Dict with ``sweep_delay_mean_s``, ``sweep_delay_median_s``,
  ``n_entries``, ``london_pct`` and ``asian_pct`` (percent of
  entries attributed to London/Asian levels). Delay statistics are
  ``None`` when no finite delay was observed; level percentages are
  ``None`` when no entry was attributed to either level family.
  ```

**Observed usage:**

1. [production caller: `build_run_report`](../../../../evaluation/reporting/run_summary.py#L482)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def build_run_report(
    metrics: PerformanceMetrics,
    trade_log: Sequence[dict[str, Any]] | None = None,
    **context: Any,
) -> dict[str, Any]:
    report = performance_metrics_payload(metrics)
    report["sweep_delay"] = sweep_delay_breakdown(trade_log or [])
    report.update(context)
    return report
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `PerformanceMetrics`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Aggregate returns, trade statistics, and risk-breach measures for a run.

**Exact API:** {py:obj}`evaluation.metrics.performance.PerformanceMetrics` · **Source:** [evaluation/metrics/performance.py:61](../../../../evaluation/metrics/performance.py#L61)

**Observed usage:**

1. [test fixture: `test_dashboard_eval_uses_training_prefix_and_reports_metrics`](../../../../tests/unit/training/test_seed_runtime_additional_coverage.py#L412)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "equity": [100.0, 101.0],
        "trades": [],
        "n_steps": 2,
        "reward_sum": 4.0,
    }
    metrics = PerformanceMetrics(
        total_return_pct=1.0,
        total_pnl=1.0,
        sharpe=2.0,
        sortino=3.0,
        max_drawdown=0.1,
        profit_factor=1.5,
        win_rate=0.5,
        avg_trade=1.0,
        n_trades=2,
        turnover=4.0,
        ratio_availability={
            "sharpe": "available",
            "sortino": "available",
            "profit_factor": "available",
        },
        ratio_denominators={"sharpe": 1.0, "sortino": 1.0, "profit_factor": 2.0},
        ratio_sample_counts={"sharpe": 2, "sortino": 2, "profit_factor": 2},
    )
    captured: dict[str, Any] = {}

    class DashboardCallback:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
# … caller assertions omitted …
```

2. [test fixture: `test_walk_forward_validation_trains_evaluates_and_persists_one_fold`](../../../../tests/unit/training/test_walk_forward_validation_coverage.py#L181)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    monkeypatch.setattr(module, "_evaluate_final_split", fake_evaluate)
    monkeypatch.setattr(
        module,
        "calculate_metrics",
        lambda *_args, **_kwargs: PerformanceMetrics(
            sharpe=0.5,
            max_drawdown=0.0,
            total_return_pct=1.0,
            n_trades=0,
            ratio_availability={"sharpe": "available"},
            ratio_denominators={"sharpe": 1.0},
            ratio_sample_counts={"sharpe": 2},
        ),
    )
    monkeypatch.setattr(module, "evaluation_periods_per_year", lambda _cfg: 252.0)
    monkeypatch.setattr(module, "account_path_metric_inputs", lambda _result: {})
    monkeypatch.setattr(module, "strict_nonnegative_int", lambda value: max(0, int(value or 0)))
    monkeypatch.setattr(
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `account_path_metric_inputs`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Return only complete, typed account-path evidence for metric calculation.

**Exact API:** {py:obj}`evaluation.metrics.performance.account_path_metric_inputs` · **Source:** [evaluation/metrics/performance.py:913](../../../../evaluation/metrics/performance.py#L913)

**Inputs and outputs:**

- **Args:**

  ```text
  result: Evaluation result containing account trace and breach evidence.
  ```

- **Returns:**

  ```text
  Validated trace, breach events, and completion flag for metric calculation.
  ```

**Observed usage:**

1. [test fixture: `existing_metrics`](../../../../tests/unit/evaluation/ledger_engine_support.py#L198)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        trades=trades,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        periods_per_year=fixture.spec.periods_per_year,
        initial_balance=fixture.spec.initial_balance,
        **account_path_metric_inputs(result),
    )
```

2. [production caller: `evaluate_sampled_episodes`](../../../../evaluation/rollout/sampled_episodes.py#L109)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
            result["equity"],
            trades=result["trades"],
            n_sessions=result.get("n_sessions", 1),
            n_breach_sessions=result.get("n_breach_sessions", 0),
            periods_per_year=periods_per_year,
            **account_path_metric_inputs(result),
        )
        n_steps = int(len(result["equity"]))
        n_breaches = len(result.get("breach_events") or [])
        if n_breaches:
            ended_by = "breach"
# … caller assertions omitted …
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `calculate_metrics`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Pandas-friendly adapter matching the legacy ``eval.metrics`` signature.

**Exact API:** {py:obj}`evaluation.metrics.performance.calculate_metrics` · **Source:** [evaluation/metrics/performance.py:942](../../../../evaluation/metrics/performance.py#L942)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Bar-level equity curve (``pd.Series`` or sequence).
  trades: Trade records or lifecycle event ledger (typically a ``pd.DataFrame``), or None.
  n_sessions: Number of trading sessions, for ``breach_rate``.
  n_breach_sessions: Sessions in which a guardrail breach occurred.
  periods_per_year: Bars per year for annualisation.  Defaults to M1
      bars (``252 * 390``) to match the legacy evaluation runs.
  initial_balance: Account balance before the first bar.  When ``None``,
      the first value of the equity curve is used as the initial balance.
  account_state_trace: Complete per-step account snapshot DataFrame or
      sequence, when available.
  breach_events: Ordered hard-breach records from the evaluation.
  completed_data_split: Whether evaluation reached the declared split end.
  ```

- **Returns:**

  ```text
  A frozen :class:`PerformanceMetrics` instance.
  ```

- **Raises:**

  ```text
  ValueError: If ``equity`` is empty.
  ```

**Observed usage:**

1. [test fixture: `test_model_choice_probabilities_survive_rollout_and_artifact_export`](../../../../tests/integration/evaluation/test_random_eligible_setup_rollout.py#L271)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        trade_setup_actions=True,
    )
    run_dir = save_run(
        run_dir=tmp_path / "model-choice-trace",
        train_result=result,
        train_metrics=calculate_metrics(
            result["equity"],
            trades=result["trades"],
            initial_balance=100_000.0,
        ),
        train_bars=bars,
        save_plots=False,
        save_html=False,
        save_csv=True,
        report_profile="experiment_run_fast",
# … caller assertions omitted …
```

2. [test fixture: `existing_metrics`](../../../../tests/unit/evaluation/ledger_engine_support.py#L191)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        "account_state_trace": trace,
        "account_state_trace_complete": fixture.spec.account_state_trace_complete,
        "breach_events": None if fixture.breach_events is None else list(fixture.breach_events),
        "completed_data_split": fixture.spec.completed_data_split,
    }
    return calculate_metrics(
        pd.Series(list(fixture.equity), dtype=float),
        trades=trades,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        periods_per_year=fixture.spec.periods_per_year,
        initial_balance=fixture.spec.initial_balance,
        **account_path_metric_inputs(result),
    )
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `compute_metrics`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Compute the standard metric set for one evaluation run.

**Exact API:** {py:obj}`evaluation.metrics.performance.compute_metrics` · **Source:** [evaluation/metrics/performance.py:642](../../../../evaluation/metrics/performance.py#L642)

**Inputs and outputs:**

- **Args:**

  ```text
  equity_curve: Equity after each bar, starting at ``initial_balance``.
  initial_balance: Account balance before the first bar.
  trade_pnls: Per-trade PnL of closed trades, if available.
  periods_per_year: Bars per year used to annualise ratios.
  breach_count: Caller-supplied breach count retained for compatibility.
  n_sessions: Number of trading sessions in the run; used for
      ``breach_rate`` (fraction of sessions with a breach).
  n_breach_sessions: Number of distinct sessions containing a breach.
      If omitted, it is derived from ``breach_events`` when available.
  extras: Caller-specific metrics (e.g. sweep delay) merged into output.
  account_state_trace: Complete per-step account snapshots, when retained.
      Supplied session IDs and opening equity define daily returns.
  breach_events: Ordered hard-breach events, used to measure observed
      time-to-ruin or right-censor a surviving path.
  completed_data_split: Whether evaluation reached the declared split end;
      required before including its final partial session return.
  ```

- **Returns:**

  ```text
  A frozen :class:`PerformanceMetrics` instance.
  ```

- **Raises:**

  ```text
  ValueError: If the equity curve is empty or the initial balance is
      not strictly positive.
  ```

**Observed usage:**

1. [test fixture: `existing_compute_metrics`](../../../../tests/unit/evaluation/ledger_engine_support.py#L221)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
    records = [dict(row) for row in fixture.trades]
    pnls, _, _ = completed_position_trade_pnls(records)
    trace = [dict(row) for row in fixture.account_state] if fixture.account_state else None
    if not fixture.spec.account_state_trace_complete:
        trace = None
    return compute_metrics(
        np.asarray(list(fixture.equity), dtype=float),
        initial_balance=fixture.spec.initial_balance,
        trade_pnls=pnls,
        periods_per_year=fixture.spec.periods_per_year,
        breach_count=fixture.spec.breach_count,
        n_sessions=fixture.spec.n_sessions,
        n_breach_sessions=fixture.spec.n_breach_sessions,
        account_state_trace=trace,
        breach_events=None if fixture.breach_events is None else list(fixture.breach_events),
        completed_data_split=fixture.spec.completed_data_split,
    )
```

2. [tutorial example: `05_evaluation · code cell 2`](../../../../docs/tutorials/notebooks/05_evaluation.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
import matplotlib.pyplot as plt
import numpy as np

from evaluation.metrics.performance import compute_metrics

equity = np.array([10_000, 10_120, 10_060, 10_240, 10_190, 10_360], dtype=float)
trade_pnls = [120.0, -60.0, 180.0, -50.0, 170.0]
metrics = compute_metrics(
    equity, initial_balance=equity[0], trade_pnls=trade_pnls, periods_per_year=5
)
print(
    {
        "return_pct": round(metrics.total_return_pct, 2),
        "max_drawdown": round(metrics.max_drawdown, 4),
        "profit_factor": round(metrics.profit_factor, 2),
        "win_rate": round(metrics.win_rate, 2),
        "trades": metrics.n_trades,
    }
)
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `evaluation_periods_per_year`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Resolve annualization basis, preserving legacy M1 values for old configs.

**Exact API:** {py:obj}`evaluation.metrics.performance.evaluation_periods_per_year` · **Source:** [evaluation/metrics/performance.py:884](../../../../evaluation/metrics/performance.py#L884)

**Inputs and outputs:**

- **Args:**

  ```text
  config: Configuration values used by this operation.
  ```

- **Returns:**

  ```text
  Bars per year used to annualise returns, from the configured timeframe.
  ```

- **Raises:**

  ```text
  ValueError: If ``evaluation.periods_per_year`` is missing, not an integer, or not positive.
  ```

**Observed usage:**

1. [production caller: `_paired_interval_record`](../../../../evaluation/reporting/matched_setup_baseline_bundle.py#L318)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …

    intervals = paired_equity_metric_differences(
        equity,
        control_equity,
        initial_balance=float(account["initial_balance"]),
        periods_per_year=evaluation_periods_per_year(resolved_cfg),
        n_boot=int(treatment_protocol.get("n_boot", 2000)),
        level=float(treatment_protocol.get("level", 0.95)),
        rng_seed=int(treatment_protocol.get("seed", 42)),
        block_len=int(treatment_protocol.get("block_length_bars", 8)),
    )
# … caller assertions omitted …
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `max_drawdown`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Return peak-to-trough decline as a positive fraction.

**Exact API:** {py:obj}`evaluation.metrics.performance.max_drawdown` · **Source:** [evaluation/metrics/performance.py:470](../../../../evaluation/metrics/performance.py#L470)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Equity values ordered in time.
  ```

- **Returns:**

  ```text
  Largest relative decline from a running peak, in ``[0, 1]``.
  ```

**Observed usage:**

1. [tutorial example: `evaluation-metrics-inference · code cell 2`](../../../../docs/subjects/evaluation-and-research/examples/evaluation-metrics-inference.ipynb)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
from math import isclose

import numpy as np

from evaluation.metrics.bootstrap import paired_metric_difference_ci
from evaluation.metrics.performance import completed_position_trade_pnls, max_drawdown

legs = [
    {"position_id": "A", "type": "tp_partial_close", "net_pnl": 4, "position_complete": False},
    {"position_id": "A", "type": "close", "net_pnl": 6, "position_complete": True},
    {"position_id": "B", "type": "tp_partial_close", "net_pnl": -2, "position_complete": False},
]
pnls, realized_fills, open_positions = completed_position_trade_pnls(legs)
assert (pnls, realized_fills, open_positions) == ([10], 3, 1)

equity = [100, 120, 90, 110]
drawdown = max_drawdown(equity)
payout = 5
economic_return = (equity[-1] + payout - equity[0]) / equity[0]
assert isclose(drawdown, 0.25)
assert isclose(economic_return, 0.15)

treatment = np.array([0.03, 0.00, 0.04, 0.01])
control = np.array([0.02, -0.01, 0.03, 0.00])
interval = paired_metric_difference_ci(
    treatment, control, np.mean, n_boot=32, rng_seed=42, block_len=2
)
assert all(isclose(value, 0.01) for value in interval.as_tuple())

print(
    f"Synthetic counts: {len(pnls)} completed, {realized_fills} realized fills, {open_positions} open"
)
print(f"Synthetic drawdown: {drawdown:.0%}, payout-aware return: {economic_return:.0%}")
print(f"Synthetic paired return difference: {interval.estimate:.2%}")
```

2. [production caller: `max_drawdown_stat`](../../../../evaluation/metrics/bootstrap.py#L247)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def max_drawdown_stat(equity: NDArray[np.float64]) -> float:
    eq = np.asarray(equity, dtype=np.float64)
    if eq.size == 0:
        return float("nan")
    return max_drawdown(eq)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `sweep_delay_breakdown`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.metrics.performance`

**Purpose:** Summarise Sweep Delay and Asian-vs-London targeting from open trades.

**Exact API:** {py:obj}`evaluation.metrics.performance.sweep_delay_breakdown` · **Source:** [evaluation/metrics/performance.py:227](../../../../evaluation/metrics/performance.py#L227)

**Inputs and outputs:**

- **Args:**

  ```text
  trade_log: The environment's ``trade_log`` list.
  delay_key: Trade-log key holding the delay in seconds.
  level_key: Trade-log key holding the swept level name.
  ```

- **Returns:**

  ```text
  Dict with ``sweep_delay_mean_s``, ``sweep_delay_median_s``,
  ``n_entries``, ``london_pct`` and ``asian_pct`` (percent of
  entries attributed to London/Asian levels). Delay statistics are
  ``None`` when no finite delay was observed; level percentages are
  ``None`` when no entry was attributed to either level family.
  ```

**Observed usage:**

1. [production caller: `build_run_report`](../../../../evaluation/reporting/run_summary.py#L482)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def build_run_report(
    metrics: PerformanceMetrics,
    trade_log: Sequence[dict[str, Any]] | None = None,
    **context: Any,
) -> dict[str, Any]:
    report = performance_metrics_payload(metrics)
    report["sweep_delay"] = sweep_delay_breakdown(trade_log or [])
    report.update(context)
    return report
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
