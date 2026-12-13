"""Step-level parity of the fill-time target check on the tick path, trade-setup actions (D-101, D-120).

A trade-setup market entry is decided on bar ``t`` and filled at the first tick after bar ``t``. Its target is placed at the
decision quote, so a fill that has moved past the target is refused. Production re-places the order from the fill quote and
refuses it as ``no_valid_tp``; the native kernel refuses the same fill (``ProtectionSide``, the target on the wrong side of the
executable price). The tape moves by a random step on every bar, so fills land past their targets. Each step's equity is compared
with production.

Non-vacuity: across the seeds, production must refuse at least one entry as ``no_valid_tp``, so the comparison covers the
fill-time target refusal and not only fills.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

import simulation.environment.native_facade as facade
from market_data.loading.ticks import TickBook
from simulation.environment.env import TradingEnv
from tests.unit.native_environment.test_step_parity_production_bar_mode import BARS, COST, _bars
from tests.unit.native_environment.test_step_parity_production_stop_modes import (
    EOD_RISK,
    _explicit_actions,
    _features,
    _ReferenceStrategy,
)

pytest.importorskip("qrl_native")

SEEDS = list(range(1, 9))
# Half the stop-to-target distance of a typical trade: a random step of this size moves the fill past the target often.
JUMP = 12.0


def _jump_bars(seed: int) -> pd.DataFrame:
    """The bar fixture with a random step of ``JUMP`` points added cumulatively, so each bar opens away from the last close."""
    rng = np.random.default_rng(seed + 500)
    bars = _bars(seed).copy()
    jumps = np.cumsum(rng.choice([-JUMP, JUMP], BARS))
    for column in ("open", "high", "low", "close"):
        bars[column] = bars[column].to_numpy() + jumps
    return bars


def _tape(bars: pd.DataFrame) -> TickBook:
    """Two quotes per bar, at 5 s and 40 s, both at the bar close (integral one-sided quotes on the price grid)."""
    ts, bid, ask = [], [], []
    for stamp, close in zip(bars.index, bars["close"].to_numpy(), strict=True):
        base = pd.Timestamp(stamp).value
        for offset_s in (5, 40):
            ts.append(base + offset_s * 1_000_000_000)
            bid.append(float(round(close)))
            ask.append(float(round(close)))
    return TickBook(np.asarray(ts, dtype=np.int64), np.asarray(bid), np.asarray(ask))


def _env(native: bool, bars: pd.DataFrame, features: pd.DataFrame, book: TickBook) -> TradingEnv:
    return TradingEnv(
        bars=bars,
        features=features,
        obs_window=1,
        initial_balance=100_000.0,
        episodic=True,
        use_sweep_reward=False,
        cost_model=COST,
        tickbook=book,
        tick_execution_required=True,
        allow_ema_exit=False,
        open_manipulation_bars=0,
        block_overnight=False,
        max_episode_steps=BARS,
        native_environment=native,
        strategy_actions=True,
        trade_setup_actions=True,
        agent_entry_execution=True,
        allow_agent_sl_mode=True,
        strategy=_ReferenceStrategy(),
        eod_risk=EOD_RISK,
        reward_mode="pnl",
    )


def _run(monkeypatch: pytest.MonkeyPatch, seed: int) -> Counter[str]:
    """Equity parity per step for one seed. Returns production's reject reasons over the episode."""
    bars = _jump_bars(seed)
    features = _features(bars)
    book = _tape(bars)
    reference = _env(False, bars, features, book)
    original = facade.refusals
    monkeypatch.setattr(
        facade,
        "refusals",
        lambda env: [name for name in original(env) if name != facade.ENTRY_DECODING],
    )
    try:
        native = _env(True, bars, features, book)
    finally:
        monkeypatch.setattr(facade, "refusals", original)
    reference.reset(seed=seed)
    native.reset(seed=seed)
    for step, action in enumerate(_explicit_actions(seed)):
        _, _, done_py, trunc_py, info_py = reference.step(action)
        _, _, done_native, trunc_native, info_native = native.step(action)
        assert round(float(info_py["equity"]) * 100) == int(info_native["equity_cents"]), (
            f"seed {seed} step {step} equity"
        )
        assert (bool(done_native), bool(trunc_native)) == (bool(done_py), bool(trunc_py)), (
            f"seed {seed} step {step}: termination flags"
        )
        if done_py or trunc_py or done_native or trunc_native:
            break
    return Counter(
        str(entry.get("entry_rejection_reason"))
        for entry in reference.trade_log
        if entry.get("type") == "reject"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_fill_time_target_refusal_matches_production_step_by_step(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    _run(monkeypatch, seed)


def test_fill_time_target_refusal_is_exercised(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe is not vacuous: production refuses fills whose target has passed (``no_valid_tp``) across the seeds."""
    reasons: Counter[str] = Counter()
    for seed in SEEDS:
        reasons.update(_run(monkeypatch, seed))
    assert reasons["no_valid_tp"] > 0, f"production never refused a passed target: {dict(reasons)}"
