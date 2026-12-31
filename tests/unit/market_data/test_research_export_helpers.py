"""Pure helpers of the research exporters: passive drawdown summary and quote-spread quantile."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load(relative: str) -> ModuleType:
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_drawdown_summary_reports_the_largest_peak_to_trough_fall() -> None:
    passive = _load("research_tools/market_data/market_data/export_passive_benchmark.py")
    index = pd.date_range("2026-01-02", periods=5, freq="min")
    close = pd.Series([100.0, 120.0, 90.0, 110.0, 130.0], index=index)

    summary = passive.drawdown_summary(close)

    assert summary["peak_close"] == pytest.approx(120.0)
    assert summary["trough_close"] == pytest.approx(90.0)
    assert summary["max_drawdown"] == pytest.approx(90.0 / 120.0 - 1.0)
    assert summary["price_return"] == pytest.approx(0.3)
    assert summary["bars"] == 5


def test_histogram_quantile_returns_the_lower_edge_of_the_quantile_bin() -> None:
    quotes = _load("research_tools/market_data/market_data/export_training_quote_spread.py")
    counts = np.zeros(quotes.N_BINS)
    counts[10] = 3
    counts[20] = 1

    assert quotes.histogram_quantile(counts, 0.5) == round(10 * quotes.BIN_WIDTH, 2)
    assert np.isnan(quotes.histogram_quantile(np.zeros(quotes.N_BINS), 0.5))
