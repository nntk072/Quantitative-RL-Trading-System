"""Polars aggregates agree with the ledger engine on generated episodes and fixed edge cases."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from evaluation.ledger.engine import _trade_statistics, evaluate_episode_ledger
from evaluation.ledger.polars_aggregates import max_drawdown, trade_statistics
from evaluation.rollout.ledger_episode import run_episode_to_ledger
from tests.unit.evaluation.ledger_engine_support import lifecycle
from tests.unit.evaluation.test_ledger_engine_rollout import FakeEnv


def _close_match(got: float | None, want: float | None) -> bool:
    if got is None or want is None:
        return got is want
    if math.isnan(want):
        return math.isnan(got)
    if math.isinf(want):
        return got == want
    return got == pytest.approx(want, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("seed", range(12))
def test_polars_trade_statistics_match_the_engine_convention(seed: int) -> None:
    rng = np.random.default_rng(seed)
    pnls = [float(x) for x in rng.normal(0.5, 4.0, size=int(rng.integers(1, 30)))]
    want = _trade_statistics(np.asarray(pnls, dtype=float))
    got = trade_statistics(pnls)
    assert all(_close_match(g, w) for g, w in zip(got, want, strict=True))


@pytest.mark.parametrize(
    ("pnls", "expected"),
    [
        ([], (None, 0.0, 0.0)),
        ([2.0, 3.0], (math.inf, 1.0, 2.5)),
        ([0.0, 0.0], (None, 0.0, 0.0)),
        ([4.0, -2.0], (2.0, 0.5, 1.0)),
    ],
)
def test_edge_conventions_match_the_engine(
    pnls: list[float], expected: tuple[float | None, ...]
) -> None:
    got = trade_statistics(pnls)
    assert all(_close_match(g, w) for g, w in zip(got, expected, strict=True))
    assert all(
        _close_match(g, w) for g, w in zip(got, _trade_statistics(np.asarray(pnls)), strict=True)
    )


@pytest.mark.parametrize("seed", range(12))
def test_polars_drawdown_and_statistics_match_a_committed_episode(
    seed: int, tmp_path: Path
) -> None:
    rng = np.random.default_rng(100 + seed)
    equity = [float(x) for x in 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=40))]
    pnls = [float(x) for x in rng.normal(0.3, 3.0, size=int(rng.integers(1, 6)))]
    trade_log: list[dict[str, object]] = []
    for index, pnl in enumerate(pnls):
        position = f"p{index}"
        trade_log.append(lifecycle(position, "open"))
        trade_log.append(lifecycle(position, "close", pnl=pnl, net_pnl=pnl, complete=True))

    result = run_episode_to_ledger(
        FakeEnv(equity, trade_log=trade_log, initial_balance=100.0),
        lambda observation: 0,
        tmp_path / f"ledger_{seed}",
    )
    record = evaluate_episode_ledger(result.ledger_directory)
    metrics = record.metrics
    assert metrics is not None

    assert _close_match(max_drawdown(equity, 100.0), metrics.max_drawdown)
    profit_factor, win_rate, expectancy = trade_statistics(pnls)
    assert _close_match(profit_factor, metrics.profit_factor)
    assert _close_match(win_rate, metrics.win_rate)
    assert _close_match(expectancy, metrics.expectancy)
