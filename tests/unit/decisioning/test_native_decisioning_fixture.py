"""Cross-language schema fixture for the native decisioning crate.

The committed file ``native/decisioning/fixtures/decisioning_schema_v1.json`` is the contract the
Rust decoders must reproduce. This module regenerates it from the Python reference and requires
exact equality:

- schema layouts, canonical identity text and fingerprints come from ``decisioning.actions``,
  ``decisioning.trade_setup`` and ``decisioning.observations``;
- overlay and trade-setup action tapes come from the real ``TradingEnv`` action runtime (the
  trade-setup eligibility mask is patched per case because its source is feature-dependent);
- strict trade-setup decoders and the box decoder come from ``decisioning.trade_setup``.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_FIXTURE=1`` to rewrite the file after an intentional
change to the Python reference. Regeneration must be reviewed like any other contract change.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from decisioning.actions import (
    DISCRETE_TRADING_SCHEMA_VERSION,
    build_action_schema,
    build_discrete_trading_action_schema,
)
from decisioning.actions import (
    SCHEMA_VERSION as OVERLAY_SCHEMA_VERSION,
)
from decisioning.observation_state import ENTRY_STATES
from decisioning.observations import (
    OBSERVATION_SCHEMA_V1,
    OBSERVATION_SCHEMA_V2,
    V1_COORDINATES,
    V2_COORDINATES,
    build_observation_schema,
)
from decisioning.regime_observations import REGIME_FEATURES
from decisioning.trade_setup import (
    CANDIDATE_GEOMETRY_ENTRY_TYPES,
    CANDIDATE_GEOMETRY_FEATURE_NAMES,
    NO_TRADE_ID,
    TRADE_SETUP_CANDIDATES,
    TRADE_SETUP_CATEGORY_COUNT,
    TRADE_SETUP_DIRECTIONS,
    TRADE_SETUP_IDEAS,
    TRADE_SETUP_TIMEFRAMES,
    build_trade_setup_action_schema,
    candidate_geometry_slot,
    candidate_geometry_slot_count,
    candidate_geometry_slot_semantics,
    decode_trade_setup_execution_choice,
    decode_trade_setup_geometry_choice,
    trade_setup_center,
    trade_setup_id_from_box,
)
from simulation.environment.candidate_geometry_observation import _feature_vector

FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / "native"
    / "decisioning"
    / "fixtures"
    / "decisioning_schema_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_FIXTURE"
SEED = 20261126


def _fnv1a64(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def _canonical(version: str, key: str, names: tuple[str, ...] | list[str]) -> str:
    return f"{version}\n{key}\n{len(names)}\n{','.join(names)}"


def _fingerprint_hex(canonical: str) -> str:
    return f"{_fnv1a64(canonical.encode('utf-8')):016x}"


def _overlay_flag_sets() -> list[dict[str, bool]]:
    combos = []
    for direction in (False, True):
        for sl in (False, True):
            for tp in (False, True):
                for multi in (False, True):
                    for simplex in (False, True):
                        if simplex and not multi:
                            continue
                        combos.append(
                            {
                                "has_direction": direction,
                                "has_sl_mode": sl,
                                "has_tp_mode": tp,
                                "has_multi_tp": multi,
                                "has_simplex": simplex,
                            }
                        )
    return combos


def _trade_setup_flag_sets() -> list[dict[str, bool]]:
    combos = []
    for sl in (False, True):
        for tp in (False, True):
            for multi in (False, True):
                for simplex in (False, True):
                    for entry in (False, True):
                        if simplex and not multi:
                            continue
                        combos.append(
                            {
                                "has_sl_mode": sl,
                                "has_tp_mode": tp,
                                "has_multi_tp": multi,
                                "has_simplex": simplex,
                                "has_entry_execution": entry,
                            }
                        )
    return combos


def _bars(n: int = 200) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01 16:30", periods=n, freq="1min")
    rng = np.random.default_rng(0)
    close = np.clip(100.0 + np.cumsum(rng.normal(0, 0.02, n)), 99.0, 101.0)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    return pd.DataFrame(
        {
            "open": open_,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": rng.integers(1000, 5000, n),
            "session_id": np.zeros(n, dtype=int),
            "session": "ny",
        },
        index=idx,
    )


def _features(bars: pd.DataFrame) -> pd.DataFrame:
    # Minimal causal feature frame with the columns the PO3 strategy reads on every row.
    n = len(bars)
    ones, zeros = np.ones(n), np.zeros(n)
    return pd.DataFrame(
        {
            "asian_high": np.full(n, 102.0),
            "asian_low": np.full(n, 98.0),
            "london_high": np.full(n, 103.0),
            "london_low": np.full(n, 97.0),
            "sweep_high": zeros,
            "sweep_low": ones,
            "po3_manipulation_low": np.full(n, 95.0),
            "po3_manipulation_high": np.full(n, 105.0),
            "po3_manipulation_end": ones,
            "po3_distribution": zeros,
            "po3_distribution_direction": zeros,
            "ifvg_bull_low": np.full(n, 98.0),
            "ifvg_bull_high": np.full(n, 99.0),
            "price_in_ifvg_bull": zeros,
            "price_in_ifvg_bear": zeros,
            "ifvg_retest_bull": zeros,
            "ifvg_retest_bear": zeros,
            "ifvg_bear_low": zeros,
            "ifvg_bear_high": zeros,
            "ifvg_bull_active": zeros,
            "ifvg_bear_active": zeros,
            "last_swing_high": np.full(n, np.nan),
            "last_swing_low": np.full(n, np.nan),
            "htf_day_bias": ones,
            "context_trade_direction": ones,
            "manip_reverses_htf": zeros,
            "atr_5": ones,
            "prev_day_high": np.full(n, 150.0),
            "prev_day_low": np.full(n, 50.0),
        },
        index=bars.index,
    )


def _overlay_env(flags: dict[str, bool], allow_ema: bool) -> Any:
    from simulation.environment.env import TradingEnv
    from trading.strategies import PO3IFVGStrategy

    bars = _bars()
    env = TradingEnv(
        bars,
        _features(bars),
        strategy_actions=True,
        strategy=PO3IFVGStrategy(enforce_gate=False),
        obs_window=10,
        risk_frac_range=(0.005, 0.02),
        rr_ratio_range=(1.5, 5.0),
        allow_agent_sl_mode=flags["has_sl_mode"],
        allow_agent_tp_mode=flags["has_tp_mode"],
        agent_direction_control=flags["has_direction"],
        allow_multi_tp=flags["has_multi_tp"],
        allow_simplex=flags["has_simplex"],
        allow_ema_exit=allow_ema,
    )
    env.reset()
    return env


_TRADE_SETUP_BASE: pd.DataFrame | None = None


def _trade_setup_base_features() -> pd.DataFrame:
    """Feature frame with the per-timeframe entry-idea columns that the trade-setup env requires.

    The missing columns are zero-filled; the env's own mask is replaced per case, so their values
    do not reach any recorded expectation.
    """
    global _TRADE_SETUP_BASE
    if _TRADE_SETUP_BASE is not None:
        return _TRADE_SETUP_BASE
    from simulation.environment.env import TradingEnv
    from trading.strategies import PO3IFVGStrategy

    bars = _bars()
    feats = _features(bars).copy()
    for _ in range(64):
        try:
            TradingEnv(
                bars,
                feats,
                strategy_actions=True,
                strategy=PO3IFVGStrategy(enforce_gate=False),
                obs_window=10,
                trade_setup_actions=True,
                allow_agent_sl_mode=True,
                allow_agent_tp_mode=True,
                allow_multi_tp=True,
                allow_simplex=True,
                agent_entry_execution=True,
                limit_order_max_offset_atr=2.0,
                limit_order_max_ttl_bars=5,
            )
            break
        except ValueError as exc:
            match = re.search(r"missing \[(.*)\]", str(exc))
            if match is None:
                raise
            for column in (item.strip().strip("'") for item in match.group(1).split(",")):
                feats[column] = 0.0
    else:  # pragma: no cover - guards against an unbounded fill loop
        raise AssertionError("trade-setup feature columns did not converge")
    _TRADE_SETUP_BASE = feats
    return feats


def _trade_setup_env(flags: dict[str, bool], allow_ema: bool) -> Any:
    from simulation.environment.env import TradingEnv
    from trading.strategies import PO3IFVGStrategy

    bars = _bars()
    env = TradingEnv(
        bars,
        _trade_setup_base_features(),
        strategy_actions=True,
        strategy=PO3IFVGStrategy(enforce_gate=False),
        obs_window=10,
        trade_setup_actions=True,
        allow_agent_sl_mode=flags["has_sl_mode"],
        allow_agent_tp_mode=flags["has_tp_mode"],
        allow_multi_tp=flags["has_multi_tp"],
        allow_simplex=flags["has_simplex"],
        agent_entry_execution=flags["has_entry_execution"],
        limit_order_max_offset_atr=2.0,
        limit_order_max_ttl_bars=5,
        allow_ema_exit=allow_ema,
    )
    env.reset()
    return env


# Boundary inputs: the band edges of the unit maps, the EMA-exit tie (a value just below zero
# rounds to exactly 0.5 in float32 but not in float64), and out-of-range values that clip.
SPECIAL_VALUES = (-1.0, 1.0, 0.0, -1e-8, 1e-8, -3.0, 2.5)


def _action_cases(rng: np.random.Generator, width: int) -> list[list[float]]:
    cases: list[list[float]] = []
    for value in SPECIAL_VALUES:
        cases.append([value] * width)
    # Four-decimal inputs are stored exactly as written; both sides cast them to float32 the same way.
    for _ in range(9):
        cases.append([float(v) for v in np.round(rng.uniform(-1.2, 1.2, width), 4)])
    return cases


def _mask_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    eligible_all = list(range(TRADE_SETUP_CATEGORY_COUNT))
    kinds: list[dict[str, Any]] = [
        {"kind": "no_feature_row", "eligible_ids": None},
        {"kind": "no_trade_only", "eligible_ids": [NO_TRADE_ID]},
        {"kind": "all_eligible", "eligible_ids": eligible_all},
    ]
    for _ in range(5):
        chosen = [NO_TRADE_ID] + [
            i for i in range(1, TRADE_SETUP_CATEGORY_COUNT) if rng.random() < 0.2
        ]
        kinds.append({"kind": "random_subset", "eligible_ids": chosen})
    return kinds


def _overlay_params(env: Any, flags: dict[str, bool]) -> dict[str, Any]:
    return {
        "risk_frac_range": [float(v) for v in env.risk_frac_range],
        "allow_ema_exit": bool(env.allow_ema_exit),
        "default_sl_mode": env._default_sl_mode(),
        "config_sl_mode": env.sl_mode,
        "config_tp_mode": env.tp_mode,
        "allow_agent_tp_mode": bool(env.allow_agent_tp_mode),
        "sl_mode_defer_threshold": float(env.sl_mode_defer_threshold),
        "tp_mode_defer_threshold": float(env.tp_mode_defer_threshold),
    }


def _overlay_tape(flags: dict[str, bool], combo_index: int, allow_ema: bool) -> dict[str, Any]:
    expected_schema = build_action_schema(
        has_direction=flags["has_direction"],
        has_sl_mode=flags["has_sl_mode"],
        has_tp_mode=flags["has_tp_mode"],
        has_multi_tp=flags["has_multi_tp"],
        has_simplex=flags["has_simplex"],
    )
    env = _overlay_env(flags, allow_ema)
    assert tuple(env.action_schema.names) == expected_schema.names
    rng = np.random.default_rng([SEED, combo_index, int(allow_ema)])
    row = _reference_row()
    cases = []
    for action in _action_cases(rng, expected_schema.width):
        arr = np.asarray(action, dtype=np.float32)
        out = env._decode_strategy_action(arr, row)
        cases.append(
            {
                "action": action,
                "expected": {
                    "risk_frac": float(out[1]),
                    "rr_ratio": float(out[2]),
                    "tp_mode": out[3],
                    "stop_anchor_fraction": float(env._selected_sl_anchor),
                    "target_fraction": float(env._selected_tp_fraction),
                    "target_selections": [float(v) for v in env._selected_tp_selections],
                    "simplex_logits": [float(v) for v in env._selected_tp_z],
                    "exit_mode": env._selected_exit_mode if allow_ema else None,
                    "sl_mode": env._selected_sl_mode,
                    "sl_mode_explicit": bool(env._sl_mode_explicit),
                    "tp_mode_selected": env._selected_tp_mode,
                    "tp_mode_explicit": bool(env._tp_mode_explicit),
                },
            }
        )
    return {
        "flags": flags,
        "allow_ema_exit": allow_ema,
        "schema": {
            "version": expected_schema.version,
            "key": expected_schema.key,
            "width": expected_schema.width,
            "names": list(expected_schema.names),
        },
        "params": _overlay_params(env, flags),
        "cases": cases,
    }


def _reference_row() -> pd.Series:
    """The feature row used for every tape case; the decoders read it only for eligibility."""
    return _features(_bars()).iloc[10]


def _trade_setup_tape(flags: dict[str, bool], combo_index: int, allow_ema: bool) -> dict[str, Any]:
    expected_schema = build_trade_setup_action_schema(
        has_sl_mode=flags["has_sl_mode"],
        has_tp_mode=flags["has_tp_mode"],
        has_multi_tp=flags["has_multi_tp"],
        has_simplex=flags["has_simplex"],
        has_entry_execution=flags["has_entry_execution"],
    )
    env = _trade_setup_env(flags, allow_ema)
    assert tuple(env.action_schema.names) == expected_schema.names
    rng = np.random.default_rng([SEED, 1, combo_index, int(allow_ema)])
    row = _trade_setup_base_features().iloc[10]
    cases = []
    masks = _mask_cases(rng)
    actions = _action_cases(rng, expected_schema.width)
    for position, action in enumerate(actions):
        mask_case = masks[position % len(masks)]
        mask_ids = mask_case["eligible_ids"]
        full_mask = np.zeros(TRADE_SETUP_CATEGORY_COUNT, dtype=np.float32)
        full_mask[NO_TRADE_ID] = 1.0
        if mask_ids is not None:
            full_mask[mask_ids] = 1.0
        env._trade_setup_mask_for_step = lambda step_idx=None, _m=full_mask: _m.copy()
        feat_row = None if mask_ids is None else row
        out = env._decode_strategy_action(np.asarray(action, dtype=np.float32), feat_row)
        candidate_id = env._last_action_trade_setup_candidate_id
        status = (
            "no_trade"
            if candidate_id == NO_TRADE_ID
            else ("active" if env._last_action_trade_setup_eligible else "inactive")
        )
        cases.append(
            {
                "action": action,
                "mask": mask_case,
                "expected": {
                    "candidate_id": int(candidate_id),
                    "status": status,
                    "direction": int(out[0]),
                    "risk_frac": float(out[1]),
                    "rr_ratio": float(out[2]),
                    "tp_mode": out[3],
                    "stop_anchor_fraction": float(env._selected_sl_anchor),
                    "target_fraction": float(env._selected_tp_fraction),
                    "target_selections": [float(v) for v in env._selected_tp_selections],
                    "simplex_logits": [float(v) for v in env._selected_tp_z],
                    "exit_mode": env._selected_exit_mode,
                    "sl_mode": env._selected_sl_mode,
                    "sl_mode_explicit": bool(env._sl_mode_explicit),
                    "tp_mode_selected": env._selected_tp_mode,
                    "tp_mode_explicit": bool(env._tp_mode_explicit),
                    "entry_order_type": env._selected_entry_execution,
                    "limit_offset_atr": float(env._selected_limit_offset_atr),
                    "limit_ttl_bars": int(env._selected_limit_ttl_bars),
                },
            }
        )
    return {
        "flags": flags,
        "allow_ema_exit": allow_ema,
        "schema": {
            "version": expected_schema.version,
            "key": expected_schema.key,
            "width": expected_schema.width,
            "names": list(expected_schema.names),
        },
        "params": {
            "risk_frac_range": [float(v) for v in env.risk_frac_range],
            "allow_ema_exit": bool(env.allow_ema_exit),
            "default_sl_mode": env._default_sl_mode(),
            "config_tp_mode": env.tp_mode,
            "allow_agent_tp_mode": bool(env.allow_agent_tp_mode),
            "sl_mode_defer_threshold": float(env.sl_mode_defer_threshold),
            "tp_mode_defer_threshold": float(env.tp_mode_defer_threshold),
            "entry_limits": {
                "max_offset_atr": float(env.limit_order_max_offset_atr),
                "max_ttl_bars": int(env.limit_order_max_ttl_bars),
            },
        },
        "cases": cases,
    }


def _strict_trade_setup_tape() -> list[dict[str, Any]]:
    """Direct calls to the Python strict decoders, on in-range vectors for every entry layout."""
    tape = []
    rng = np.random.default_rng([SEED, 2])
    for flags in _trade_setup_flag_sets():
        schema = build_trade_setup_action_schema(
            has_sl_mode=flags["has_sl_mode"],
            has_tp_mode=flags["has_tp_mode"],
            has_multi_tp=flags["has_multi_tp"],
            has_simplex=flags["has_simplex"],
            has_entry_execution=flags["has_entry_execution"],
        )
        for _ in range(4):
            values = [float(v) for v in rng.uniform(-1.0, 1.0, schema.width)]
            entry = None
            if flags["has_entry_execution"]:
                choice = decode_trade_setup_execution_choice(
                    values, schema, max_limit_offset_atr=2.0, max_limit_ttl_bars=5
                )
                entry = {
                    "order_type": choice.order_type,
                    "limit_offset_atr": choice.limit_offset_atr,
                    "ttl_bars": choice.ttl_bars,
                }
            geometry = decode_trade_setup_geometry_choice(
                values,
                schema,
                allow_ema_exit=True,
                default_sl_mode="fixed",
                default_tp_mode="fixed",
            )
            tape.append(
                {
                    "flags": flags,
                    "values": values,
                    "entry": entry,
                    "geometry": {
                        "stop_anchor_fraction": geometry.stop_anchor_fraction,
                        "target_fraction": geometry.target_fraction,
                        "target_selections": list(geometry.target_selections)
                        if geometry.target_selections is not None
                        else None,
                        "simplex_logits": list(geometry.simplex_logits)
                        if geometry.simplex_logits is not None
                        else None,
                        "exit_mode": geometry.exit_mode,
                        "sl_mode": geometry.sl_mode,
                        "sl_mode_explicit": bool(geometry.sl_mode_explicit),
                        "tp_mode": geometry.tp_mode,
                        "tp_mode_explicit": bool(geometry.tp_mode_explicit),
                    },
                }
            )
    return tape


def _invalid_cases() -> list[dict[str, Any]]:
    """Inputs the Python environment refuses; the native decoder must refuse them too."""
    cases = []
    for flags in (_overlay_flag_sets()[0], _overlay_flag_sets()[-1]):
        env = _overlay_env(flags, True)
        width = env.action_schema.width
        cases.append(
            {
                "path": "overlay",
                "flags": flags,
                "action": [0.0] * (width + 1),
                "expect": "width_mismatch",
            }
        )
        bad = [0.0] * width
        bad[1] = float("nan")
        cases.append({"path": "overlay", "flags": flags, "action": bad, "expect": "non_finite"})
    for flags in (_trade_setup_flag_sets()[0], _trade_setup_flag_sets()[-1]):
        schema = build_trade_setup_action_schema(
            has_sl_mode=flags["has_sl_mode"],
            has_tp_mode=flags["has_tp_mode"],
            has_multi_tp=flags["has_multi_tp"],
            has_simplex=flags["has_simplex"],
            has_entry_execution=flags["has_entry_execution"],
        )
        cases.append(
            {
                "path": "trade_setup",
                "flags": flags,
                "action": [0.0] * (schema.width - 1),
                "expect": "width_mismatch",
            }
        )
        bad = [0.0] * schema.width
        bad[0] = float("inf")
        cases.append({"path": "trade_setup", "flags": flags, "action": bad, "expect": "non_finite"})
    return cases


def _verify_invalid_cases(cases: list[dict[str, Any]]) -> None:
    """Confirm that the Python reference raises for every recorded invalid input."""
    for case in cases:
        if case["path"] == "overlay":
            env = _overlay_env(case["flags"], True)
            row = _reference_row()
        else:
            env = _trade_setup_env(case["flags"], True)
            row = _trade_setup_base_features().iloc[10]
        action = np.asarray(case["action"], dtype=np.float32)
        with pytest.raises(ValueError):
            env._decode_strategy_action(action, row)


def _schema_entries() -> dict[str, Any]:
    overlay = []
    for flags in _overlay_flag_sets():
        schema = build_action_schema(**flags)
        canonical = _canonical(schema.version, schema.key, schema.names)
        overlay.append(
            {
                "flags": flags,
                "version": schema.version,
                "key": schema.key,
                "width": schema.width,
                "names": list(schema.names),
                "canonical": canonical,
                "fingerprint": _fingerprint_hex(canonical),
            }
        )
    trade_setup = []
    for flags in _trade_setup_flag_sets():
        ts_schema = build_trade_setup_action_schema(
            has_sl_mode=flags["has_sl_mode"],
            has_tp_mode=flags["has_tp_mode"],
            has_multi_tp=flags["has_multi_tp"],
            has_simplex=flags["has_simplex"],
            has_entry_execution=flags["has_entry_execution"],
        )
        canonical = _canonical(ts_schema.version, ts_schema.key, ts_schema.names)
        trade_setup.append(
            {
                "flags": flags,
                "version": ts_schema.version,
                "key": ts_schema.key,
                "width": ts_schema.width,
                "names": list(ts_schema.names),
                "canonical": canonical,
                "fingerprint": _fingerprint_hex(canonical),
            }
        )
    discrete = build_discrete_trading_action_schema(20)
    discrete_canonical = _canonical(DISCRETE_TRADING_SCHEMA_VERSION, "discrete-20", discrete.names)
    return {
        "fingerprint_algorithm": "fnv1a-64",
        "discrete": {
            "version": DISCRETE_TRADING_SCHEMA_VERSION,
            "key": "discrete-20",
            "width": discrete.width,
            "names": list(discrete.names),
            "canonical": discrete_canonical,
            "fingerprint": _fingerprint_hex(discrete_canonical),
        },
        "overlay": overlay,
        "trade_setup": trade_setup,
    }


def _discrete_decode_tape() -> list[dict[str, Any]]:
    """Legacy Discrete(20) decode, recorded from the environment's ``_decode_discrete_action``.

    Only menu indices 0 to 19 are recorded: the reference maps every other integer to hold, which
    the native decoder refuses instead (a deliberate fail-closed divergence, see the ledger).
    """
    from simulation.environment.env import TradingEnv

    tape = []
    for risk_range, rr_range in (((0.005, 0.02), (1.5, 5.0)), ((0.01, 0.03), (2.0, 4.0))):
        bars = _bars()
        env = TradingEnv(
            bars,
            _features(bars),
            risk_frac_range=risk_range,
            rr_ratio_range=rr_range,
        )
        env.reset()
        cases = []
        for index in range(20):
            direction, risk_frac, rr_ratio, tp_mode = env._decode_discrete_action(index)
            cases.append(
                {
                    "index": index,
                    "direction": int(direction),
                    "risk_frac": float(risk_frac),
                    "rr_ratio": float(rr_ratio),
                    "tp_mode": tp_mode,
                }
            )
        tape.append(
            {
                "risk_frac_range": list(risk_range),
                "rr_ratio_range": list(rr_range),
                "cases": cases,
            }
        )
    return tape


def _catalog_entries() -> dict[str, Any]:
    slots = []
    for slot in range(candidate_geometry_slot_count()):
        setup_id, entry = candidate_geometry_slot_semantics(slot)
        slots.append([setup_id, entry])
    return {
        "category_count": TRADE_SETUP_CATEGORY_COUNT,
        "slot_count": candidate_geometry_slot_count(),
        "no_trade_id": NO_TRADE_ID,
        "ideas": list(TRADE_SETUP_IDEAS),
        "timeframes": list(TRADE_SETUP_TIMEFRAMES),
        "directions": list(TRADE_SETUP_DIRECTIONS),
        "candidates": [
            [c.candidate_id, c.idea, c.setup_timeframe, c.direction] for c in TRADE_SETUP_CANDIDATES
        ],
        "centers": [trade_setup_center(i) for i in range(TRADE_SETUP_CATEGORY_COUNT)],
        "slot_semantics": slots,
        "entry_types": list(CANDIDATE_GEOMETRY_ENTRY_TYPES),
        "box_tape": [
            [float(v), trade_setup_id_from_box(float(v))]
            for v in np.random.default_rng([SEED, 3]).uniform(-1.0, 1.0, 200)
        ]
        + [[1.0, trade_setup_id_from_box(1.0)], [-1.0, trade_setup_id_from_box(-1.0)]],
        "slot_check": [candidate_geometry_slot(1, "market"), candidate_geometry_slot(1, "limit")],
    }


def _observation_entries() -> dict[str, Any]:
    v1 = build_observation_schema(OBSERVATION_SCHEMA_V1)
    v2 = build_observation_schema(OBSERVATION_SCHEMA_V2)
    assert tuple(v1.coordinates) == V1_COORDINATES
    assert tuple(v2.coordinates) == V2_COORDINATES
    return {
        "account_state_v1": {"names": list(V1_COORDINATES), "width": len(V1_COORDINATES)},
        "account_state_v2": {"names": list(V2_COORDINATES), "width": len(V2_COORDINATES)},
        "entry_states": list(ENTRY_STATES),
        "candidate_geometry_features": list(CANDIDATE_GEOMETRY_FEATURE_NAMES),
        "candidate_geometry_entry_types": list(CANDIDATE_GEOMETRY_ENTRY_TYPES),
        "regime_features": list(REGIME_FEATURES),
        "versions": {
            "overlay_action": OVERLAY_SCHEMA_VERSION,
            "discrete_action": DISCRETE_TRADING_SCHEMA_VERSION,
            "account_state_v1": OBSERVATION_SCHEMA_V1,
            "account_state_v2": OBSERVATION_SCHEMA_V2,
        },
    }


_GATE_THRESHOLDS = (0.0, 0.25, 0.5)
_GATE_OVERRIDES = (0.0, 0.1, 0.3)
_GATE_CONTEXTS = (-1, 0, 1, 2)


def _gating_tape(flags: dict[str, bool], combo_index: int) -> dict[str, Any]:
    """Reference outcomes of the overlay direction gate, driven through the real action runtime.

    Each case sets the environment's intensity threshold and direction-override threshold and
    replaces the strategy's context direction. The discrete outcome and the reason are read back
    from the reference's own decision path and diagnostics.
    """
    env = _overlay_env(flags, True)
    width = env.action_schema.width
    rng = np.random.default_rng([SEED, 7, combo_index])
    row = _reference_row()
    cases = []
    for action in _action_cases(rng, width):
        threshold = _GATE_THRESHOLDS[int(rng.integers(len(_GATE_THRESHOLDS)))]
        override = _GATE_OVERRIDES[int(rng.integers(len(_GATE_OVERRIDES)))]
        context = _GATE_CONTEXTS[int(rng.integers(len(_GATE_CONTEXTS)))]
        has_row = bool(rng.random() < 0.8)
        env.entry_intensity_threshold = threshold
        env.direction_override_threshold = override
        env.strategy.context_direction = lambda _row, _c=context: _c
        low_before = env._entry_diag.get("hold_low_intensity", 0)
        ctx_before = env._entry_diag.get("hold_no_context", 0)
        out = env._decode_strategy_action(
            np.asarray(action, dtype=np.float32), row if has_row else None
        )
        if not has_row:
            reason = "no_feature_row"
        elif env._entry_diag.get("hold_low_intensity", 0) > low_before:
            reason = "low_intensity"
        elif env._entry_diag.get("hold_no_context", 0) > ctx_before:
            reason = "no_context"
        else:
            reason = "decided"
        cases.append(
            {
                "action": action,
                "has_feature_row": has_row,
                "context_direction": context,
                "entry_intensity_threshold": threshold,
                "direction_override_threshold": override,
                "expected": {"discrete_action": int(out[0]), "reason": reason},
            }
        )
    return {"flags": flags, "names": list(env.action_schema.names), "cases": cases}


def _candidate_feature_tape(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Reference feature vectors of the candidate-geometry arithmetic, in schema order."""
    cases = []
    for index in range(48):
        direction = 1 if index % 2 == 0 else -1
        entry_type = "limit" if rng.random() < 0.5 else "market"
        reference_price = float(np.round(rng.uniform(50.0, 150.0), 4))
        atr = float(np.round(rng.uniform(0.5, 5.0), 4))
        low = float(np.round(reference_price + rng.uniform(-4.0, 1.0), 4))
        high = float(np.round(low + rng.uniform(0.1, 3.0), 4))
        entry_price = float(np.round(reference_price + rng.uniform(-2.0, 2.0), 4))
        spread = float(np.round(rng.uniform(0.0, 0.5), 4))
        round_trip = float(np.round(spread + rng.uniform(0.0, 1.0), 4))
        distances = [float(np.round(rng.uniform(0.1, 3.0), 4)) for _ in range(4)]
        ttl = float(np.round(rng.uniform(0.0, 1.0), 4))
        age = float(np.round(rng.uniform(0.0, 1.0), 4))
        session = float(np.round(rng.uniform(0.0, 1.0), 4))
        width_atr = (high - low) / atr
        values = _feature_vector(
            candidate=SimpleNamespace(direction=direction),
            entry_type=entry_type,
            entry_price=entry_price,
            reference_price=reference_price,
            zone=(low, high),
            atr=atr,
            spread=spread,
            round_trip_cost=round_trip,
            distances=(distances[0], distances[1], distances[2], distances[3]),
            ttl_fraction=ttl,
            age_fraction=age,
            session_fraction=session,
            source_zone_width_atr=width_atr,
        )
        cases.append(
            {
                "direction": direction,
                "entry_type": entry_type,
                "entry_price": entry_price,
                "reference_price": reference_price,
                "zone": [low, high],
                "atr": atr,
                "spread": spread,
                "round_trip_cost": round_trip,
                "distances": distances,
                "ttl_fraction": ttl,
                "age_fraction": age,
                "session_fraction": session,
                "source_zone_width_atr": width_atr,
                "expected": [float(value) for value in values],
            }
        )
    return cases


def _checkpoint_cases() -> list[dict[str, Any]]:
    """Reference accept or refuse outcomes of ``validate_model_action_schema`` for versioned metadata.

    Only the no-legacy path is recorded: the native boundary never migrates, so the legacy
    opt-in is covered by an explicit refusal test in Rust instead of a reference tape.
    """
    from learning.rl.agent import validate_model_action_schema

    families: list[list[Any]] = [
        [build_action_schema(**flags) for flags in _overlay_flag_sets()],
        [
            build_trade_setup_action_schema(
                has_sl_mode=flags["has_sl_mode"],
                has_tp_mode=flags["has_tp_mode"],
                has_multi_tp=flags["has_multi_tp"],
                has_simplex=flags["has_simplex"],
                has_entry_execution=flags["has_entry_execution"],
            )
            for flags in _trade_setup_flag_sets()
        ],
    ]
    cases: list[dict[str, Any]] = []
    for family in families:
        for expected in family:
            other = next(
                (
                    schema
                    for schema in family
                    if schema.width == expected.width and schema.key != expected.key
                ),
                None,
            )
            variants: list[tuple[str, int, str | None, str | None]] = [
                ("exact", expected.width, expected.version, expected.key),
                ("wrong_version", expected.width, "unknown-version", expected.key),
                ("missing_version", expected.width, None, None),
                ("missing_layout", expected.width, expected.version, None),
                ("wrong_width", expected.width + 1, expected.version, expected.key),
            ]
            if other is not None:
                # Width alone is not identity: a different layout of the same width must refuse.
                variants.insert(
                    1, ("same_width_other_layout", other.width, other.version, other.key)
                )
            for label, width, version, key in variants:
                model = SimpleNamespace(
                    action_space=SimpleNamespace(shape=(width,)),
                    _action_schema_version=version,
                    _action_layout_key=key,
                )
                try:
                    validate_model_action_schema(model, expected)
                    accept = True
                except ValueError:
                    accept = False
                cases.append(
                    {
                        "case": label,
                        "expected": {
                            "version": expected.version,
                            "key": expected.key,
                            "width": expected.width,
                        },
                        "record": {"width": width, "version": version, "layout_key": key},
                        "accept": accept,
                    }
                )
    return cases


def build_fixture() -> dict[str, Any]:
    overlay_tapes = []
    for index, flags in enumerate(_overlay_flag_sets()):
        for allow_ema in (True, False):
            overlay_tapes.append(_overlay_tape(flags, index, allow_ema))
    # The trade-setup exit is always decoded, so only the EMA-enabled configuration is recorded.
    trade_setup_tapes = [
        _trade_setup_tape(flags, index, True)
        for index, flags in enumerate(_trade_setup_flag_sets())
    ]
    invalid = _invalid_cases()
    _verify_invalid_cases(invalid)
    discrete = build_discrete_trading_action_schema(20)
    invalid_for_json = [
        {**case, "action": [_json_number(value) for value in case["action"]]} for case in invalid
    ]
    return {
        "fixture": "qrl-decisioning-schema",
        "version": 1,
        "source": "generated from the Python reference by tests/unit/decisioning/test_native_decisioning_fixture.py",
        "schemas": _schema_entries(),
        "catalog": _catalog_entries(),
        "observations": _observation_entries(),
        "discrete_tape": [{"index": i, "name": discrete.names[i]} for i in range(discrete.width)],
        "discrete_decode_tape": _discrete_decode_tape(),
        "overlay_tapes": overlay_tapes,
        "trade_setup_tapes": trade_setup_tapes,
        "strict_trade_setup_tapes": _strict_trade_setup_tape(),
        "invalid_cases": invalid_for_json,
        "overlay_gating_tapes": [
            _gating_tape(flags, index) for index, flags in enumerate(_overlay_flag_sets())
        ],
        "candidate_feature_tape": _candidate_feature_tape(np.random.default_rng([SEED, 5])),
        "checkpoint_identity_cases": _checkpoint_cases(),
    }


def _json_number(value: float) -> float | str:
    """Non-finite values are not JSON numbers; they are stored as text that Rust parses."""
    if np.isfinite(value):
        return float(value)
    return repr(float(value))


def _load_committed() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return loaded


@pytest.fixture(scope="module")
def generated_fixture() -> dict[str, Any]:
    fixture = build_fixture()
    if os.environ.get(REGENERATE_ENV) == "1":
        FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE_PATH.write_text(
            json.dumps(fixture, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    # Round-trip through JSON so that the comparison sees exactly what the file stores.
    round_tripped: dict[str, Any] = json.loads(json.dumps(fixture))
    return round_tripped


def test_committed_fixture_equals_the_python_reference(generated_fixture: dict[str, Any]) -> None:
    assert FIXTURE_PATH.exists(), (
        "run with QRL_REGENERATE_NATIVE_DECISIONING_FIXTURE=1 to create it"
    )
    assert _load_committed() == generated_fixture


def test_catalog_counts_and_slot_layout_match_the_python_source(
    generated_fixture: dict[str, Any],
) -> None:
    catalog = generated_fixture["catalog"]
    assert catalog["category_count"] == 109 == len(TRADE_SETUP_CANDIDATES)
    assert catalog["slot_count"] == 217
    assert catalog["slot_semantics"][0] == [NO_TRADE_ID, "market"]
    assert catalog["slot_check"] == [1, 2]


def test_schema_fingerprints_recompute_from_their_canonical_text(
    generated_fixture: dict[str, Any],
) -> None:
    schemas = generated_fixture["schemas"]
    entries = [schemas["discrete"], *schemas["overlay"], *schemas["trade_setup"]]
    assert len(schemas["overlay"]) == 24
    assert len(schemas["trade_setup"]) == 24
    for entry in entries:
        assert entry["fingerprint"] == _fingerprint_hex(entry["canonical"])


def test_fingerprint_function_matches_fnv1a_reference_vectors() -> None:
    assert _fnv1a64(b"") == 0xCBF29CE484222325
    assert _fnv1a64(b"a") == 0xAF63DC4C8601EC8C


def test_invalid_inputs_are_refused_by_the_python_reference(
    generated_fixture: dict[str, Any],
) -> None:
    assert generated_fixture["invalid_cases"]
    _verify_invalid_cases(generated_fixture["invalid_cases"])


def test_gating_tapes_exercise_every_gate_reason(generated_fixture: dict[str, Any]) -> None:
    reasons = {
        case["expected"]["reason"]
        for tape in generated_fixture["overlay_gating_tapes"]
        for case in tape["cases"]
    }
    assert reasons == {"decided", "no_context", "no_feature_row", "low_intensity"}
    for tape in generated_fixture["overlay_gating_tapes"]:
        for case in tape["cases"]:
            assert case["expected"]["discrete_action"] in (-1, 0, 1)


def test_candidate_feature_tape_is_finite_and_schema_ordered(
    generated_fixture: dict[str, Any],
) -> None:
    cases = generated_fixture["candidate_feature_tape"]
    assert len(cases) >= 32
    width = len(CANDIDATE_GEOMETRY_FEATURE_NAMES)
    for case in cases:
        assert len(case["expected"]) == width
        assert all(np.isfinite(value) for value in case["expected"])
        assert case["expected"][0] == float(case["direction"])
        assert case["expected"][1] == (1.0 if case["entry_type"] == "limit" else 0.0)


def test_checkpoint_cases_exercise_every_refusal_kind(generated_fixture: dict[str, Any]) -> None:
    cases = generated_fixture["checkpoint_identity_cases"]
    labels = {case["case"] for case in cases}
    assert labels >= {
        "exact",
        "wrong_version",
        "missing_version",
        "missing_layout",
        "wrong_width",
        "same_width_other_layout",
    }
    accepted = {case["case"] for case in cases if case["accept"]}
    assert accepted == {"exact"}
