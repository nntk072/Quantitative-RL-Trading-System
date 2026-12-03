"""Empty equity-ledger summary and optional-float coercion in market_data.dataset_views."""

from __future__ import annotations

import pyarrow as pa  # type: ignore[import-untyped]

from market_data.dataset_views import EquityRunMetrics, _optional_float, equity_run_metrics


def test_empty_equity_table_summarizes_to_zero_rows_and_no_values() -> None:
    equity = pa.table(
        {
            "bar_index": pa.array([], type=pa.int64()),
            "equity": pa.array([], type=pa.float64()),
        }
    )

    metrics = equity_run_metrics(equity)

    assert metrics == EquityRunMetrics(0, 0, None, None, None, None, None)


def test_optional_float_maps_missing_values_to_none() -> None:
    assert _optional_float(None) is None
    assert _optional_float(float("nan")) is None
    assert _optional_float(2) == 2.0
