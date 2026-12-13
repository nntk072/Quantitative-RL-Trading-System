"""Recorded inputs of the candidate-geometry observation, for the Rust ports (NATIVE-DECISIONING item 5).

The committed ``tests/fixtures/parity/native/decisioning/env_candidate_inputs_v1.json`` records, from the same real
``TradingEnv`` as ``env_candidate_snapshot_v1.json`` and at the same decision steps, the inputs that
the Rust ports consume:

- the full tick book (timestamps, bid and ask) and the tick-book bar window length;
- per step: the bar time, the bar close and raw spread, the decision ATR, the reference quote, the
  trade-setup mask, the session clock and the configured environment constants;
- per active candidate: the source zone, the age fraction, the raw signal quality and the
  protective distance bounds at the market and passive-limit entry prices.

The resolutions that stay in Python are recorded here as values, not ported: the session clock
(``_session_remaining``, which needs the session calendar and time zones, DATA), the source zone
(``_source_zone``), the candidate age (``_candidate_age_fraction``) and the protective distances
(``_geometry_distances``, which runs ``place_strategy_order`` on the env's strategy). The Rust ports
take them as inputs and do not re-derive them.

Recording is read-only, through the reference helpers used by the observation builder; TradingEnv is
not modified. Encoding: a float is a JSON number, NaN is ``"nan"``, infinities are ``"inf"`` and
``"-inf"``, and ``null`` is ``None``.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_ENV_CANDIDATE_INPUTS=1`` to rewrite the file.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from decisioning.trade_setup import TRADE_SETUP_CANDIDATES
from features.context.entry_ideas import entry_idea_context
from simulation.environment import candidate_geometry_observation as geometry
from simulation.environment.env import TradingEnv
from tests.integration.parity.test_native_env_candidate_snapshot_fixture import (
    RECORDED_STEPS,
    _env,
)
from trading.orders import limit_price_from_atr_offset

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (
    REPO
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "decisioning"
    / "env_candidate_inputs_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_ENV_CANDIDATE_INPUTS"


def _encode(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return number


def _distances(env: TradingEnv, row: Any, candidate: Any, price: float, atr: float) -> Any:
    try:
        bounds = geometry._geometry_distances(env, row, candidate, price, atr)
    except ValueError:
        return "refused"
    return None if bounds is None else [_encode(v) for v in bounds]


def _candidate_inputs(
    env: TradingEnv,
    step: int,
    row: Any,
    bar: Any,
    quote: Any,
    atr: Any,
    active: list[int],
    contexts: dict[int, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for candidate_id in active:
        candidate = TRADE_SETUP_CANDIDATES[int(candidate_id)]
        direction = int(candidate.direction)
        zone = geometry._source_zone(row, candidate, contexts.get(direction))
        age = geometry._candidate_age_fraction(env, row, int(candidate_id), step)
        side = "long" if direction == 1 else "short"
        quality = geometry._finite(
            row.get(f"entry_idea_{candidate.idea}_{candidate.setup_timeframe}_{side}", np.nan)
        )
        entry: dict[str, Any] = {
            "candidate_id": int(candidate_id),
            "direction": direction,
            "zone": None if zone is None else [_encode(zone[0]), _encode(zone[1])],
            "age_fraction": None if age is None else _encode(age),
            "raw_quality": None if quality is None else _encode(quality),
            "distances": [],
        }
        if (
            zone is not None
            and age is not None
            and quality is not None
            and quality > 0.0
            and quote is not None
            and atr is not None
        ):
            bid, ask = quote
            market_entry = ask if direction == 1 else bid
            entry["distances"].append(
                {
                    "entry_price": _encode(market_entry),
                    "bounds": _distances(env, row, candidate, market_entry, atr),
                }
            )
            midpoint = 0.5 * (float(zone[0]) + float(zone[1]))
            passive = direction * (float(bar.close) - midpoint) / atr
            if np.isfinite(passive) and 0.0 < passive <= float(env.limit_order_max_offset_atr):
                try:
                    limit_entry = limit_price_from_atr_offset(
                        direction=direction,
                        reference_price=float(bar.close),
                        atr=float(atr),
                        offset_atr=float(passive),
                        point_size=float(env.cost_model.point_size),
                    )
                except ValueError:
                    limit_entry = None
                if limit_entry is not None:
                    entry["distances"].append(
                        {
                            "entry_price": _encode(limit_entry),
                            "bounds": _distances(env, row, candidate, limit_entry, atr),
                        }
                    )
        out.append(entry)
    return out


def _step(env: TradingEnv, step: int) -> dict[str, Any]:
    before = env.step_idx
    env.step_idx = step
    bar = env._bar_at(step)
    row = env._feature_row_at(step)
    bar_time = pd.Timestamp(env._bar_time(step))
    quote = geometry._reference_quote(env, step)
    atr = geometry._resolve_atr(row)
    session = geometry._session_remaining(env, step)
    mask = np.asarray(env._trade_setup_mask_for_step(step), dtype=float)
    active = [int(value) for value in (np.flatnonzero(mask[1:] > 0.0) + 1)]
    active_directions = {int(TRADE_SETUP_CANDIDATES[cid].direction) for cid in active}
    contexts = {d: entry_idea_context(row, d, include_zones=True) for d in active_directions}
    record = {
        "step_index": step,
        "in_range": bool(0 <= step < int(env._n_bars)),
        "bar_time_ns": bar_time.value,
        "bar_close": _encode(bar.close),
        "bar_spread_points": _encode(bar.spread),
        "atr": None if atr is None else _encode(atr),
        "reference_quote": None if quote is None else [_encode(quote[0]), _encode(quote[1])],
        "session_clock": None
        if session is None
        else {"bars_remaining": int(session[0]), "fraction": _encode(session[1])},
        "trade_setup_mask": [_encode(v) for v in mask.tolist()],
        "candidates": _candidate_inputs(env, step, row, bar, quote, atr, active, contexts),
    }
    env.step_idx = before
    return record


def _document() -> dict[str, Any]:
    env = _env()
    tickbook = env._tickbook
    if tickbook is None:
        raise AssertionError("the recorded env must carry a tick book")
    setup_ids = getattr(env, "_trade_setup_candidate_ids", None)
    return {
        "schema_version": "native_env_candidate_inputs.v1",
        "semantics_version": "native-decisioning.env-candidate-inputs.v1",
        "generator": "tests/integration/parity/test_native_env_candidate_inputs_fixture.py",
        "source_snapshot": "tests/fixtures/parity/native/decisioning/env_candidate_snapshot_v1.json",
        "constants": {
            "minutes_per_step": _encode(env._minutes_per_step),
            "tick_bar_minutes": max(1, int(round(float(env._minutes_per_step)))),
            "point_size": _encode(env.cost_model.point_size),
            "spread_points": _encode(env.cost_model.spread_points),
            "commission_per_lot": _encode(env.cost_model.commission_per_lot),
            "point_value": _encode(env.cost_model.point_value),
            "contract_size": _encode(env.contract_size),
            "tick_fill_slippage_points": _encode(env.tick_fill_slippage_points),
            "limit_order_max_ttl_bars": int(env.limit_order_max_ttl_bars),
            "limit_order_max_offset_atr": _encode(env.limit_order_max_offset_atr),
            "candidate_max_age_bars": int(getattr(env, "candidate_max_age_bars", 1)),
            "tick_execution_required": bool(getattr(env, "tick_execution_required", False)),
            "candidate_geometry_actions": bool(env.candidate_geometry_actions),
            "setup_ids": None if setup_ids is None else [int(v) for v in setup_ids],
        },
        "tick_book": {
            "ts_ns": [int(v) for v in tickbook._ts.tolist()],
            "bid": [_encode(v) for v in tickbook._bid.tolist()],
            "ask": [_encode(v) for v in tickbook._ask.tolist()],
        },
        "steps": [_step(env, step) for step in RECORDED_STEPS],
    }


def test_committed_inputs_equal_the_python_reference() -> None:
    document = _document()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document


def test_inputs_cover_live_candidates_and_both_entry_prices() -> None:
    steps = _document()["steps"]
    live = [step for step in steps if any(c["distances"] for c in step["candidates"])]
    assert len(live) >= 3
    prices = [
        entry["entry_price"]
        for step in steps
        for c in step["candidates"]
        for entry in c["distances"]
    ]
    assert len(prices) >= 6
