# Market data · `loading.market_data_ingestion`

This page contains 2 public callable records owned by `market_data.loading.market_data_ingestion`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `run_pipeline`

**Kind:** function · **Status:** stable · **Owner:** `market_data.loading.market_data_ingestion`

**Purpose:** Load, resample, clean, label and cache all symbols / timeframes.

**Exact API:** {py:obj}`market_data.loading.market_data_ingestion.run_pipeline` · **Source:** [market_data/loading/market_data_ingestion.py:141](../../../../market_data/loading/market_data_ingestion.py#L141)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: OmegaConf config (config/base/default.yaml).
  force: If True, ignore existing parquet cache and reprocess from CSV.
  datasets: Optional configured dataset names to process; None selects all datasets.
  end_inclusive: Optional last local calendar date returned to the caller.
  ```

- **Returns:**

  ```text
  Mapping from ``str`` keys to ``dict[str, pd.DataFrame]`` values.
  ```

**Observed usage:**

1. [production caller: `gap_table`](../../../../evaluation/trade_ideas/outcomes.py#L282)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if tf not in gap_cache:
            if not tf_bars:
                tf_bars.update(run_pipeline(cfg)[str(cfg.data.primary)])
            b = tf_bars[tf].sort_index()
            b = b[~b.index.duplicated(keep="last")]
            h, low = b.high.to_numpy(float), b.low.to_numpy(float)
            minutes = {"M": 1, "H": 60, "D": 1440}[tf[0]] * int(tf[1:])
            close = (
# … caller assertions omitted …
```

2. [production caller: `load_m1_bars`](../../../../evaluation/trade_ideas/settings.py#L193)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def load_m1_bars(cfg: DictConfig, settings: TradeIdeaSettings) -> pd.DataFrame:
    bars = run_pipeline(cfg)[str(cfg.data.primary)]["M1"].sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    return bars[
        wall_clock(pd.DatetimeIndex(bars.index), settings.wall_clock_tz) < settings.bars_end
    ]
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`

## `run_pipeline`

**Kind:** function · **Status:** stable · **Owner:** `market_data.loading.market_data_ingestion`

**Purpose:** Load, resample, clean, label and cache all symbols / timeframes.

**Exact API:** {py:obj}`market_data.loading.market_data_ingestion.run_pipeline` · **Source:** [market_data/loading/market_data_ingestion.py:141](../../../../market_data/loading/market_data_ingestion.py#L141)

**Inputs and outputs:**

- **Args:**

  ```text
  cfg: OmegaConf config (config/base/default.yaml).
  force: If True, ignore existing parquet cache and reprocess from CSV.
  datasets: Optional configured dataset names to process; None selects all datasets.
  end_inclusive: Optional last local calendar date returned to the caller.
  ```

- **Returns:**

  ```text
  Mapping from ``str`` keys to ``dict[str, pd.DataFrame]`` values.
  ```

**Observed usage:**

1. [production caller: `gap_table`](../../../../evaluation/trade_ideas/outcomes.py#L282)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
        if tf not in gap_cache:
            if not tf_bars:
                tf_bars.update(run_pipeline(cfg)[str(cfg.data.primary)])
            b = tf_bars[tf].sort_index()
            b = b[~b.index.duplicated(keep="last")]
            h, low = b.high.to_numpy(float), b.low.to_numpy(float)
            minutes = {"M": 1, "H": 60, "D": 1440}[tf[0]] * int(tf[1:])
            close = (
# … caller assertions omitted …
```

2. [production caller: `load_m1_bars`](../../../../evaluation/trade_ideas/settings.py#L193)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def load_m1_bars(cfg: DictConfig, settings: TradeIdeaSettings) -> pd.DataFrame:
    bars = run_pipeline(cfg)[str(cfg.data.primary)]["M1"].sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    return bars[
        wall_clock(pd.DatetimeIndex(bars.index), settings.wall_clock_tz) < settings.bars_end
    ]
```

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/data`
- Generated package reference: {doc}`../../generated/market_data/index`
