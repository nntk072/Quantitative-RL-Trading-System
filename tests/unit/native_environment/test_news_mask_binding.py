"""News and spike guard mask: the reference function computes it, the native environment attaches it.

The mask is ``market_data.news.guard.news_block_mask``. Attaching a mask of the wrong length is refused, and
a correct mask attaches before the first reset. The gate's refusal of a blocked decision bar is pinned by the
Rust tests in ``native/environment/tests/decided.rs``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

qrl_native = pytest.importorskip("qrl_native")

from market_data.news.guard import NewsGuardConfig, news_block_mask  # noqa: E402
from tests.unit.native_environment.env_differential_cases import build_cases  # noqa: E402
from tests.unit.native_environment.test_native_binding_differential import _make  # noqa: E402

CASE = next(case for case in build_cases() if case["name"] == "eod_ratchet_floor")
RELEASE_INDEX = 10


def _reference_mask() -> np.ndarray[Any, Any]:
    bars = CASE["bars"]
    times = [datetime.fromtimestamp(bar["time_ns"] / 1e9, tz=UTC) for bar in bars]
    count = len(bars)
    close = np.array([bar["close"] * 0.25 for bar in bars], dtype=float)
    atr = np.ones(count, dtype=float)
    session_ids = np.zeros(count, dtype=np.int64)
    labels = np.array(["ny"] * count, dtype=object)
    config = NewsGuardConfig(calendar_path=Path("unused.csv"))
    return news_block_mask(
        times,
        close,
        atr,
        session_ids,
        labels,
        [times[RELEASE_INDEX]],
        config,
        open_manipulation_bars=0,
    )


def test_reference_mask_blocks_the_release_bar() -> None:
    mask = _reference_mask()
    assert mask.shape == (len(CASE["bars"]),)
    assert bool(mask[RELEASE_INDEX])


def test_mask_of_the_wrong_length_is_refused() -> None:
    env = _make(CASE)
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_news_mask([False] * (len(CASE["bars"]) - 1))


def test_reference_mask_attaches_before_reset_and_not_after() -> None:
    env = _make(CASE)
    env.attach_news_mask([bool(value) for value in _reference_mask()])
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_news_mask([False] * len(CASE["bars"]))


def test_entry_evidence_attaches_one_tuple_per_bar_before_reset() -> None:
    env = _make(CASE)
    count = len(CASE["bars"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_entry_evidence([(False, False, False, False, 1)] * (count - 1))
    env.attach_entry_evidence([(False, False, False, False, 1)] * count)
    env.reset(CASE["seed"])
    with pytest.raises((ValueError, RuntimeError)):
        env.attach_entry_evidence([(False, False, False, False, 1)] * count)
