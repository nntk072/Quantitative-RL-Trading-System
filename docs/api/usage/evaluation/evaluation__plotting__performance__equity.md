# Evaluation · `plotting.performance.equity`

This page contains 2 public callable records owned by `evaluation.plotting.performance.equity`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `plot_drawdown`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.plotting.performance.equity`

**Purpose:** Two-panel chart: peak-to-trough DD (%) and daily DD (USD).

**Exact API:** {py:obj}`evaluation.plotting.performance.equity.plot_drawdown` · **Source:** [evaluation/plotting/performance/equity.py:248](../../../../evaluation/plotting/performance/equity.py#L248)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Current account equity in account currency.
  out_path: Destination file path. ``None`` skips writing to disk.
  dpi: Resolution of generated plots, in dots per inch.
  daily_loss_limit: Daily loss cap in account currency (USD).
  ```

- **Returns:**

  ```text
  Figure with two panels: peak-to-trough drawdown in percent and daily drawdown in USD.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = plot_drawdown(equity=..., out_path=..., dpi=..., daily_loss_limit=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`

## `plot_equity_curve`

**Kind:** function · **Status:** stable · **Owner:** `evaluation.plotting.performance.equity`

**Purpose:** Equity over time with peak line, FTMO threshold lines, and breach markers.

**Exact API:** {py:obj}`evaluation.plotting.performance.equity.plot_equity_curve` · **Source:** [evaluation/plotting/performance/equity.py:43](../../../../evaluation/plotting/performance/equity.py#L43)

**Inputs and outputs:**

- **Args:**

  ```text
  equity: Current account equity in account currency.
  breaches: Breach labels to mark on the chart.
  breach_events: Breach event records to mark on the chart.
  initial_balance: Numeric value used for the initial balance.
  daily_loss_limit: Daily loss cap in account currency (USD).
  max_loss_limit: Maximum total loss cap in account currency (USD).
  profit_target: Profit target in account currency (USD).
  trades: Trade table, one row per trade.
  out_path: Destination file path. ``None`` skips writing to disk.
  dpi: Resolution of generated plots, in dots per inch.
  ```

- **Returns:**

  ```text
  Figure with the equity over time, the peak line, FTMO threshold lines and breach markers.
  ```

**Usage status:** No statically resolved project call site or source example was found. This entry is documented as an available contract, not as a tested end-user recipe.

**Invocation shape (placeholders):**

Replace `...` with values that satisfy the input contract. This syntax guide is not a runnable example; the linked project call sites above are the verified recipes when available.

```python
result = plot_equity_curve(equity=..., breaches=..., breach_events=..., initial_balance=..., daily_loss_limit=..., max_loss_limit=..., profit_target=..., trades=..., out_path=..., dpi=...)
```

**Lifecycle context:** This is a standalone API owned by the module shown above. Use its documented inputs, outputs, and failure behavior together with the linked domain guide.

The input, output, and error contract above is the safe boundary for a caller. Follow the source and domain guide before integrating it; this page does not invent example values or side effects.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/workflows`
- Generated package reference: {doc}`../../generated/evaluation/index`
