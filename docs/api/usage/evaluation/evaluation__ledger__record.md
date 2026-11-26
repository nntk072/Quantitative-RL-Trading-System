# Evaluation · `ledger.record`

This page contains 3 public callable records owned by `evaluation.ledger.record`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `EpisodeMetrics`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.record`

**Purpose:** Standard metric set for one valid episode.

**Exact API:** {py:obj}`evaluation.ledger.record.EpisodeMetrics` · **Source:** [evaluation/ledger/record.py:24](../../../../evaluation/ledger/record.py#L24)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `_episode_metrics`](../../../../evaluation/ledger/engine.py#L309)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
# … caller setup omitted …
        trace,
        breach_events,
        breach_count=breach_count,
        completed_data_split=completed_data_split,
    )
    return EpisodeMetrics(
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_drawdown,
        total_return_pct=float(total_pnl / initial_balance * 100.0),
        total_pnl=total_pnl,
        profit_factor=profit_factor,
        win_rate=win_rate,
        expectancy=expectancy,
        n_trades=int(pnls.size),
        fill_count=fill_count,
        incomplete_positions=incomplete_positions,
        breach_count=breach_count,
        breach_event_count=breach["breach_event_count"],
        breach_event_count_availability=breach["breach_event_count_availability"],
        breach_session_count=breach["breach_session_count"],
        breach_rate=breach["breach_rate"],
        breach_rate_availability=breach["breach_rate_availability"],
        turnover=float(pnls.size / equity.curve_length),
        max_consec_loss=_max_consecutive_losses(pnls),
        avg_trade=expectancy,
        daily_return_count=path["daily_return_count"],
        daily_return_mean_pct=path["daily_return_mean_pct"],
        daily_return_std_pct=path["daily_return_std_pct"],
        daily_return_min_pct=path["daily_return_min_pct"],
        daily_return_max_pct=path["daily_return_max_pct"],
        daily_return_availability=path["daily_return_availability"],
        time_to_ruin_sessions=path["time_to_ruin_sessions"],
        ruin_event_observed=path["ruin_event_observed"],
        ruin_time_censored=path["ruin_time_censored"],
        time_to_ruin_availability=path["time_to_ruin_availability"],
        periods_per_year=periods_per_year,
    )
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `EvaluationRecord`

**Kind:** class · **Status:** stable · **Owner:** `evaluation.ledger.record`

**Purpose:** Outcome of evaluating one episode ledger, including non-scientific outcomes.

**Exact API:** {py:obj}`evaluation.ledger.record.EvaluationRecord` · **Source:** [evaluation/ledger/record.py:97](../../../../evaluation/ledger/record.py#L97)

**Inputs and outputs:**

**Observed usage:**

1. [production caller: `_record`](../../../../evaluation/ledger/engine.py#L216)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
return EvaluationRecord(
    schema_version=RECORD_SCHEMA_VERSION,
    engine_version=ENGINE_VERSION,
    metric_definition_version=METRIC_DEFINITION_VERSION,
    ledger_identity=ledger.identity,
    ledger_rows=dict(ledger.table_rows),
    status=status,
    reasons=reasons,
    is_invalid=status == "invalid",
    is_breached=is_breached,
    is_incomplete=is_incomplete,
    is_no_trade=is_no_trade,
    is_negative=is_negative,
    trade_statistics_defined=trade_statistics_defined,
    metrics=metrics,
)
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `EvaluationRecord.to_dict`

**Kind:** method · **Status:** stable · **Owner:** `evaluation.ledger.record`

**Purpose:** Return a plain mapping with JSON-compatible scalar types.

**Exact API:** {py:obj}`evaluation.ledger.record.EvaluationRecord.to_dict` · **Source:** [evaluation/ledger/record.py:137](../../../../evaluation/ledger/record.py#L137)

**Inputs and outputs:**

- **Returns:**

  ```text
  Nested dictionary; ``metrics`` is ``None`` for invalid episodes.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
instance = EvaluationRecord(...)
result = instance.to_dict()
```

**Lifecycle context:** This callable participates in `EvaluationRecord`: Outcome of evaluating one episode ledger, including non-scientific outcomes. Related public lifecycle methods: {py:obj}`evaluation.ledger.record.EvaluationRecord.to_dict`

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
