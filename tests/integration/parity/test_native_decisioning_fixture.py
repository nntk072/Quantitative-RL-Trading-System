"""Cross-language schema fixture for the native decisioning crate.

The committed file ``tests/fixtures/parity/native/decisioning/decisioning_schema_v1.json`` is the contract the
Rust decoders must reproduce. This module regenerates it from the Python reference and requires
exact equality:

- schema layouts, canonical identity text and fingerprints come from ``decisioning.actions``,
  ``decisioning.trade_setup`` and ``decisioning.observations``;
- overlay tapes come from the real ``TradingEnv`` action runtime with patched thresholds;
- trade-setup tapes come from the real ``TradingEnv`` action runtime over a feature frame whose
  entry-idea columns are produced by ``features.context.entry_ideas.build_entry_idea_features``.
  Each case reads the eligibility mask of one real frame row, and the fixture records that row's
  candidate feature values so the Rust decoder derives the same mask from features;
- the entry lifecycle (``simulation.entry_state.EntryStateMachine``) and the pure input-resolution
  helpers of the candidate-geometry observation are recorded as operation tapes and input tables.

Set ``QRL_REGENERATE_NATIVE_DECISIONING_FIXTURE=1`` to rewrite the file after an intentional
change to the Python reference. Regeneration must be reviewed like any other contract change.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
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
from features.context.entry_ideas import build_entry_idea_features
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from simulation.entry_state import EntryCandidate, EntryEvidence, EntryStateMachine
from simulation.environment.candidate_geometry_observation import (
    _age_fraction_from_sources,
    _distance_bounds,
    _feature_vector,
    _resolve_atr,
    _select_reference_quote,
    _select_zone,
    _standard_deviation_zone,
)
from trading.orders import limit_price_from_atr_offset

FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "parity"
    / "native"
    / "decisioning"
    / "decisioning_schema_v1.json"
)
REGENERATE_ENV = "QRL_REGENERATE_NATIVE_DECISIONING_FIXTURE"
SEED = 20261126
_REFERENCE_ROW = 10
_TIMEFRAMES = TRADE_SETUP_TIMEFRAMES
_ABSENT = object()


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


def _json_number(value: float) -> float | str:
    """Non-finite values are not JSON numbers; they are stored as text that Rust parses."""
    if np.isfinite(value):
        return float(value)
    return repr(float(value))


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


# Source events of the entry-idea pipeline. Each prefix is one timeframe (M1 is unprefixed).
_SOURCE_PREFIXES = ("", "M3_", "M5_", "M10_", "M15_", "M30_", "H1_", "H4_", "D1_")
_TRADE_SETUP_FRAME: pd.DataFrame | None = None
_ROW_MASKS: np.ndarray[Any, Any] | None = None


def _event_column(rng: np.random.Generator, n: int, rate: float) -> np.ndarray[Any, Any]:
    return (rng.random(n) < rate).astype(float)


def _trade_setup_source_frame(index: pd.Index) -> pd.DataFrame:
    """Causal per-bar source events that the entry-idea builder turns into setup flags.

    Each event is a bar-close state of one structure family and timeframe. Rates are chosen so
    that most bars carry a few eligible setups and some carry none.
    """
    rng = np.random.default_rng([SEED, 9])
    n = len(index)
    columns: dict[str, np.ndarray[Any, Any]] = {}
    for prefix in _SOURCE_PREFIXES:
        for side in ("bull", "bear"):
            columns[f"{prefix}ob_{side}_retest"] = _event_column(rng, n, 0.03)
            columns[f"{prefix}fvg_retest_{side}"] = _event_column(rng, n, 0.03)
            columns[f"{prefix}ifvg_retest_{side}"] = _event_column(rng, n, 0.03)
            columns[f"{prefix}ifvg_{side}_confirmed"] = _event_column(rng, n, 0.03)
            columns[f"{prefix}ifvg_{side}_active"] = _event_column(rng, n, 0.5)
        for side in ("long", "short"):
            columns[f"{prefix}standard_deviation_entry_{side}"] = _event_column(rng, n, 0.03)
        columns[f"{prefix}po3_distribution"] = _event_column(rng, n, 0.1)
        columns[f"{prefix}po3_distribution_direction"] = rng.choice([-1.0, 0.0, 1.0], n)
        columns[f"{prefix}po3_distribution_after_ifvg"] = _event_column(rng, n, 0.5)
    return pd.DataFrame(columns, index=index)


def _trade_setup_frame() -> pd.DataFrame:
    """Real feature frame for the trade-setup env: entry-idea columns come from the builder.

    The source events replace the base frame's placeholder columns of the same names. No column
    is zero-filled, and every per-timeframe eligibility column of the catalog is produced by
    ``build_entry_idea_features``.
    """
    global _TRADE_SETUP_FRAME
    if _TRADE_SETUP_FRAME is None:
        bars = _bars()
        base = _features(bars)
        source = _trade_setup_source_frame(bars.index)
        base = base.drop(columns=[name for name in source.columns if name in base.columns])
        frame = pd.concat([base, source], axis=1)
        frame = pd.concat([frame, build_entry_idea_features(frame)], axis=1).copy()
        _TRADE_SETUP_FRAME = frame
    return _TRADE_SETUP_FRAME


def _entry_idea_frame_entries(rows: Sequence[int]) -> dict[str, Any]:
    """Candidate feature values of the frame rows that the trade-setup cases read.

    ``values`` holds one entry per candidate in ``candidate_columns`` order (candidate 1 first);
    the eligibility of a row is the set of its positive finite values plus no-trade.
    """
    frame = _trade_setup_frame()
    names = [name for _, name in _candidate_columns()]
    matrix = frame[names].to_numpy(dtype=float)
    return {
        "candidate_columns": names,
        "rows": [{"row": int(row), "values": [float(v) for v in matrix[row]]} for row in rows],
    }


def _trade_setup_env(flags: dict[str, bool], allow_ema: bool) -> Any:
    from simulation.environment.env import TradingEnv
    from trading.strategies import PO3IFVGStrategy

    bars = _bars()
    env = TradingEnv(
        bars,
        _trade_setup_frame(),
        strategy_actions=True,
        strategy=PO3IFVGStrategy(enforce_gate=False),
        obs_window=10,
        trade_setup_actions=True,
        open_manipulation_bars=0,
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


def _row_eligibility() -> np.ndarray[Any, Any]:
    """Env eligibility mask of every frame row, read through the environment's own method."""
    global _ROW_MASKS
    if _ROW_MASKS is None:
        env = _trade_setup_env(_trade_setup_flag_sets()[0], True)
        frame = _trade_setup_frame()
        _ROW_MASKS = np.stack(
            [env._trade_setup_mask_for_step(index) for index in range(len(frame))]
        ).astype(np.float32)
    return _ROW_MASKS


def _candidate_columns() -> tuple[tuple[int, str], ...]:
    columns = trade_setup_candidate_feature_columns()
    assert [candidate_id for candidate_id, _ in columns] == list(
        range(1, TRADE_SETUP_CATEGORY_COUNT)
    )
    return columns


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


def _row_choices(rng: np.random.Generator, masks: np.ndarray[Any, Any]) -> list[int | None]:
    """Frame rows that the trade-setup cases read, plus one case without a feature row.

    The rows are chosen from the real frame: the no-trade-only row, a row with one eligible setup,
    a row with several, the densest row, and a few seeded rows. Their eligibility sets differ.
    """
    counts = masks[:, 1:].sum(axis=1)
    zero_rows = np.flatnonzero(counts == 0)
    single_rows = np.flatnonzero(counts == 1)
    several_rows = np.flatnonzero(counts >= 2)
    assert zero_rows.size and single_rows.size and several_rows.size
    extra = [int(value) for value in rng.choice(len(counts), size=4, replace=False)]
    return [
        None,
        int(zero_rows[0]),
        int(single_rows[0]),
        int(several_rows[0]),
        int(np.argmax(counts)),
        *extra,
    ]


def _row_kind(row: int | None, masks: np.ndarray[Any, Any]) -> str:
    if row is None:
        return "no_feature_row"
    count = int(masks[row, 1:].sum())
    if count == 0:
        return "no_trade_only"
    if count == 1:
        return "single_eligible"
    if count == int(masks[:, 1:].sum(axis=1).max()):
        return "most_eligible"
    return "several_eligible"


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
    row = _overlay_reference_row()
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


def _overlay_reference_row() -> pd.Series:
    """The feature row used for every overlay tape case; the decoders read it only for eligibility."""
    return _features(_bars()).iloc[_REFERENCE_ROW]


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
    frame = _trade_setup_frame()
    masks = _row_eligibility()
    rng = np.random.default_rng([SEED, 1, combo_index, int(allow_ema)])
    choices = _row_choices(rng, masks)
    cases = []
    for position, action in enumerate(_action_cases(rng, expected_schema.width)):
        row = choices[position % len(choices)]
        arr = np.asarray(action, dtype=np.float32)
        mask: dict[str, Any]
        if row is None:
            env.step_idx = _REFERENCE_ROW
            out = env._decode_strategy_action(arr, None)
            mask = {"kind": "no_feature_row", "row": None, "eligible_ids": None}
        else:
            env.step_idx = row
            out = env._decode_strategy_action(arr, frame.iloc[row])
            mask = {
                "kind": _row_kind(row, masks),
                "row": row,
                "eligible_ids": [int(value) for value in np.flatnonzero(masks[row])],
            }
        candidate_id = env._last_action_trade_setup_candidate_id
        status = (
            "no_trade"
            if candidate_id == NO_TRADE_ID
            else ("active" if env._last_action_trade_setup_eligible else "inactive")
        )
        cases.append(
            {
                "action": action,
                "mask": mask,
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
            row = _overlay_reference_row()
        else:
            env = _trade_setup_env(case["flags"], True)
            row = _trade_setup_frame().iloc[_REFERENCE_ROW]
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
        "candidate_feature_columns": [[cid, name] for cid, name in _candidate_columns()],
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
    row = _overlay_reference_row()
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


# ---------------------------------------------------------------------------------------------
# Entry lifecycle: EntryStateMachine operation tapes.
# ---------------------------------------------------------------------------------------------

_ENTRY_OPS = (
    "observe",
    "request_trigger",
    "mark_entered",
    "mark_external_entry",
    "mark_position_opened",
    "mark_closed",
    "invalidate",
    "reset",
)
_ENTRY_OP_WEIGHTS = (0.66, 0.08, 0.04, 0.03, 0.08, 0.05, 0.05, 0.01)
_ENTRY_CONFIGS = tuple((age, retest) for age in (0, 1, 3) for retest in (False, True))
_ENTRY_SETUP_TYPES = ("sweep", "po3", "order_block")
_ENTRY_LEVEL_KEYS = ("asian_high", "asian_low", "ifvg_low")
_ENTRY_COUNTERS = (
    "candidate_created",
    "candidate_expired",
    "candidate_invalidated",
    "trigger_requested",
    "trigger_refused",
    "entered",
    "closed",
    "armed_bars",
)


def _encode_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "bar": int(evidence["bar"]),
        "evidence_detected": bool(evidence["evidence_detected"]),
        "invalidated": bool(evidence["invalidated"]),
        "arm_condition": bool(evidence["arm_condition"]),
        "retest_confirmed": bool(evidence["retest_confirmed"]),
        "direction": int(evidence["direction"]),
        "setup_types": list(evidence["setup_types"]),
        "setup_levels": [
            [key, _json_number(float(value))] for key, value in evidence["setup_levels"]
        ],
    }


def _random_evidence(rng: np.random.Generator, bar: int) -> dict[str, Any]:
    levels = []
    for key in _ENTRY_LEVEL_KEYS:
        if rng.random() < 0.6:
            value = float(np.round(rng.uniform(90.0, 110.0), 2))
            if rng.random() < 0.05:
                value = float("nan")
            levels.append((key, value))
    return _encode_evidence(
        {
            "bar": bar,
            "evidence_detected": bool(rng.random() < 0.4),
            "invalidated": bool(rng.random() < 0.1),
            "arm_condition": bool(rng.random() < 0.35),
            "retest_confirmed": bool(rng.random() < 0.3),
            "direction": int(rng.choice([-1, 0, 1])),
            "setup_types": [t for t in _ENTRY_SETUP_TYPES if rng.random() < 0.5],
            "setup_levels": levels,
        }
    )


def _random_entry_steps(rng: np.random.Generator, length: int) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    bar = 0
    ops = rng.choice(len(_ENTRY_OPS), size=length, p=np.asarray(_ENTRY_OP_WEIGHTS))
    for index in ops:
        op = _ENTRY_OPS[int(index)]
        if op == "observe":
            # Bars mostly advance; an occasional repeat or step back exercises the order check.
            bar += int(rng.choice([0, 1, 1, 2], p=[0.05, 0.5, 0.3, 0.15]))
            if rng.random() < 0.03:
                bar -= 1
            steps.append({"op": op, "evidence": _random_evidence(rng, bar)})
        else:
            steps.append({"op": op, "evidence": None})
    return steps


def _scripted_entry_steps() -> list[dict[str, Any]]:
    """Hand-written path through every transition, refusal and expiry of the lifecycle."""

    def obs(bar: int, **flags: Any) -> dict[str, Any]:
        base = {
            "bar": bar,
            "evidence_detected": False,
            "invalidated": False,
            "arm_condition": False,
            "retest_confirmed": False,
            "direction": 0,
            "setup_types": [],
            "setup_levels": [],
        }
        base.update(flags)
        return {"op": "observe", "evidence": _encode_evidence(base)}

    def op(name: str) -> dict[str, Any]:
        return {"op": name, "evidence": None}

    levels = [("asian_high", 101.0), ("asian_low", float("nan"))]
    return [
        obs(0, evidence_detected=True, direction=1, setup_types=["sweep"], setup_levels=levels),
        obs(1, arm_condition=True, retest_confirmed=True, direction=1),
        op("request_trigger"),
        op("mark_entered"),
        op("mark_position_opened"),
        op("mark_closed"),
        op("mark_closed"),
        obs(2, evidence_detected=True, direction=-1),
        obs(2, arm_condition=True, retest_confirmed=True, direction=-1),
        obs(1),
        obs(9),
        op("invalidate"),
        obs(10, evidence_detected=True, direction=1),
        obs(10, retest_confirmed=True, direction=-1),
        op("mark_external_entry"),
        op("mark_external_entry"),
        op("mark_closed"),
        obs(11, evidence_detected=True, direction=1),
        op("reset"),
        obs(12, evidence_detected=True, direction=-1, setup_types=["po3"]),
        op("mark_position_opened"),
        op("mark_closed"),
    ]


def _entry_candidate_record(candidate: EntryCandidate) -> dict[str, Any]:
    return {
        "direction": int(candidate.direction),
        "origin_bar": int(candidate.origin_bar),
        "setup_types": list(candidate.setup_types),
        "setup_levels": [
            [key, _json_number(value)] for key, value in candidate.setup_levels_snapshot
        ],
    }


def _entry_snapshot(fsm: EntryStateMachine) -> dict[str, Any]:
    return {
        "state": fsm.state,
        "candidate": None if fsm.candidate is None else _entry_candidate_record(fsm.candidate),
        "visits": [fsm.visits[state] for state in ENTRY_STATES],
        "counters": [
            fsm.candidate_created,
            fsm.candidate_expired,
            fsm.candidate_invalidated,
            fsm.trigger_requested,
            fsm.trigger_refused,
            fsm.entered,
            fsm.closed,
            fsm.armed_bars,
        ],
    }


def _evidence_from_record(record: Mapping[str, Any]) -> EntryEvidence:
    return EntryEvidence(
        bar=int(record["bar"]),
        evidence_detected=bool(record["evidence_detected"]),
        invalidated=bool(record["invalidated"]),
        arm_condition=bool(record["arm_condition"]),
        retest_confirmed=bool(record["retest_confirmed"]),
        direction=int(record["direction"]),
        setup_types=tuple(record["setup_types"]),
        setup_levels_snapshot=tuple((key, float(value)) for key, value in record["setup_levels"]),
    )


def _replay_entry_steps(config: tuple[int, bool], steps: list[dict[str, Any]]) -> dict[str, Any]:
    fsm = EntryStateMachine(config[0], config[1])
    recorded = []
    for step in steps:
        value: Any = None
        error: str | None = None
        try:
            if step["op"] == "observe":
                value = fsm.observe(_evidence_from_record(step["evidence"]))
            elif step["op"] == "request_trigger":
                candidate = fsm.request_trigger()
                value = None if candidate is None else _entry_candidate_record(candidate)
            elif step["op"] == "reset":
                fsm.reset()
            else:
                getattr(fsm, step["op"])()
        except ValueError:
            error = "evidence_out_of_order"
        except RuntimeError:
            error = "invalid_transition"
        recorded.append(
            {**step, "result": {"value": value, "error": error}, "after": _entry_snapshot(fsm)}
        )
    return {
        "config": {"candidate_max_age_bars": config[0], "arm_requires_retest": config[1]},
        "steps": recorded,
    }


def _entry_refusals() -> list[dict[str, Any]]:
    """Constructor refusals of the lifecycle; each is confirmed against the Python reference."""
    cases: list[dict[str, Any]] = []
    try:
        EntryStateMachine(-1)
        refused = False
    except ValueError:
        refused = True
    cases.append({"case": "negative_max_age", "call": "state_machine", "refused": refused})
    for direction in (0, 2):
        try:
            EntryCandidate(
                direction=direction, setup_types=(), origin_bar=0, setup_levels_snapshot=()
            )
            refused = False
        except ValueError:
            refused = True
        cases.append(
            {"case": f"candidate_direction_{direction}", "call": "candidate", "refused": refused}
        )
    assert all(case["refused"] for case in cases)
    return cases


def _entry_state_entries() -> dict[str, Any]:
    rng = np.random.default_rng([SEED, 11])
    tapes = []
    for config in _ENTRY_CONFIGS:
        tapes.append(_replay_entry_steps(config, _scripted_entry_steps()))
        for _ in range(3):
            tapes.append(_replay_entry_steps(config, _random_entry_steps(rng, 40)))
    return {
        "counter_names": list(_ENTRY_COUNTERS),
        "tapes": tapes,
        "refusals": _entry_refusals(),
    }


# ---------------------------------------------------------------------------------------------
# Input resolution: the pure selection and arithmetic steps of the candidate-geometry slot.
# ---------------------------------------------------------------------------------------------


def _atr_entries() -> list[dict[str, Any]]:
    cases = []
    for atr_5 in (_ABSENT, 2.5, 0.0, -1.0, float("nan"), float("inf")):
        for atr in (_ABSENT, 3.0, 0.0, float("nan")):
            row: dict[str, Any] = {}
            if atr_5 is not _ABSENT:
                row["atr_5"] = atr_5
            if atr is not _ABSENT:
                row["atr"] = atr
            expected = _resolve_atr(row)
            cases.append(
                {
                    "row": {key: _json_number(float(value)) for key, value in row.items()},
                    "expected": None if expected is None else float(expected),
                }
            )
    return cases


def _quote_reader(quote: tuple[float, float]) -> Callable[[], tuple[float, float]]:
    return lambda: quote


def _quote_entries() -> list[dict[str, Any]]:
    cases = []
    for tickbook_present in (False, True):
        for last_quote in (None, (99.9, 100.1), (100.2, 100.1)):
            for required in (False, True):
                for bar_quote in ((99.0, 99.5), (float("nan"), 99.5), (99.6, 99.5), (0.0, 1.0)):
                    expected = _select_reference_quote(
                        tickbook_present=tickbook_present,
                        last_quote=last_quote,
                        tick_execution_required=required,
                        bar_quote=_quote_reader(bar_quote),
                    )
                    cases.append(
                        {
                            "tickbook_present": tickbook_present,
                            "last_quote": None
                            if last_quote is None
                            else [_json_number(v) for v in last_quote],
                            "tick_execution_required": required,
                            "bar_quote": [_json_number(v) for v in bar_quote],
                            "expected": None
                            if expected is None
                            else [float(expected[0]), float(expected[1])],
                        }
                    )
    return cases


def _zone_entries(rng: np.random.Generator) -> dict[str, Any]:
    zone_ideas = list(TRADE_SETUP_IDEAS)
    zone_timeframes = [*_TIMEFRAMES, "m5"]
    families = ["ifvg", "IFVG", "fvg", ""]
    zone_cases = []
    for _ in range(60):
        zones = []
        for _ in range(int(rng.integers(0, 7))):
            low = float(np.round(rng.uniform(90.0, 110.0), 3))
            high = low + float(np.round(rng.uniform(-0.5, 3.0), 3))
            start = None if rng.random() < 0.2 else int(rng.integers(0, 4)) * 60_000_000_000
            zones.append(
                {
                    "idea": str(rng.choice(zone_ideas)),
                    "timeframe": str(rng.choice(zone_timeframes)),
                    "family": str(rng.choice(families)),
                    "start_time_ns": start,
                    "low": low,
                    "high": high,
                }
            )
        for _ in range(2):
            idea = str(rng.choice(zone_ideas))
            timeframe = str(rng.choice(_TIMEFRAMES))
            expected = _select_zone(zones, idea, timeframe)
            zone_cases.append(
                {
                    "zones": zones,
                    "idea": idea,
                    "timeframe": timeframe,
                    "expected": None if expected is None else [float(v) for v in expected],
                }
            )
    band_cases = []
    for band_low, band_high in (
        (99.0, 101.0),
        (101.0, 99.0),
        (None, 101.0),
        (99.0, None),
        (float("nan"), 1.0),
        (2.0, 2.0),
    ):
        expected = _standard_deviation_zone(band_low, band_high)
        band_cases.append(
            {
                "low": None if band_low is None else _json_number(band_low),
                "high": None if band_high is None else _json_number(band_high),
                "expected": None if expected is None else [float(v) for v in expected],
            }
        )
    return {"select": zone_cases, "standard_deviation": band_cases}


def _age_entries(rng: np.random.Generator) -> list[dict[str, Any]]:
    cases = []
    base_ns = 1_700_000_000_000_000_000
    for _ in range(60):
        minutes = float(rng.choice([1.0, 5.0]))
        bar_ns = int(minutes * 60 * 1_000_000_000)
        decision_ns = base_ns + int(rng.integers(0, 10**12))
        max_age = int(rng.choice([0, 1, 2, 3, 8]))
        sources = [
            decision_ns - int(rng.integers(-2 * bar_ns, 12 * bar_ns))
            for _ in range(int(rng.integers(0, 4)))
        ]
        expected = _age_fraction_from_sources(sources, decision_ns, minutes, max_age)
        cases.append(
            {
                "decision_ns": decision_ns,
                "source_ns": sources,
                "minutes_per_step": minutes,
                "max_age_bars": max_age,
                "expected": None if expected is None else float(expected),
            }
        )
    return cases


def _distance_entries(rng: np.random.Generator) -> list[dict[str, Any]]:
    cases = []
    for index in range(40):
        entry = float(np.round(rng.uniform(50.0, 150.0), 3))
        atr = float(np.round(rng.uniform(0.5, 5.0), 3))
        stops = [
            float(np.round(entry + rng.uniform(-3.0, 3.0), 3))
            for _ in range(int(rng.integers(0, 4)))
        ]
        targets = [
            float(np.round(entry + rng.uniform(-3.0, 3.0), 3))
            for _ in range(int(rng.integers(0, 4)))
        ]
        if index == 0:
            stops, targets = [], [entry + 1.0]
        if index == 1:
            stops, targets = [entry], [entry + 1.0]
        expected = _distance_bounds(entry, atr, stops, targets)
        cases.append(
            {
                "entry": entry,
                "atr": atr,
                "stop_prices": stops,
                "target_prices": targets,
                "expected": None if expected is None else [float(v) for v in expected],
            }
        )
    return cases


def _limit_entries(rng: np.random.Generator) -> list[dict[str, Any]]:
    inputs: list[tuple[int, float, float, float, float]] = []
    for _ in range(60):
        inputs.append(
            (
                int(rng.choice([1, -1])),
                float(np.round(rng.uniform(50.0, 150.0), 4)),
                float(np.round(rng.uniform(0.5, 5.0), 4)),
                float(np.round(rng.uniform(0.0, 3.0), 4)),
                float(rng.choice([0.01, 0.05, 0.25])),
            )
        )
    inputs.extend(
        [
            (0, 100.0, 1.0, 1.0, 0.01),
            (2, 100.0, 1.0, 1.0, 0.01),
            (1, 0.0, 1.0, 1.0, 0.01),
            (1, 100.0, 0.0, 1.0, 0.01),
            (1, 100.0, 1.0, -0.1, 0.01),
            (1, 100.0, 1.0, 1.0, 0.0),
            (1, float("nan"), 1.0, 1.0, 0.01),
            (1, 1.0, 1.0, 5.0, 0.01),
        ]
    )
    cases = []
    for direction, reference, atr, offset, point in inputs:
        try:
            expected: float | None = float(
                limit_price_from_atr_offset(
                    direction=direction,
                    reference_price=reference,
                    atr=atr,
                    offset_atr=offset,
                    point_size=point,
                )
            )
            error = False
        except ValueError:
            expected = None
            error = True
        cases.append(
            {
                "direction": direction,
                "reference_price": _json_number(reference),
                "atr": _json_number(atr),
                "offset_atr": _json_number(offset),
                "point_size": _json_number(point),
                "expected": None if expected is None else _json_number(expected),
                "error": error,
            }
        )
    return cases


def _input_resolution_entries() -> dict[str, Any]:
    rng = np.random.default_rng([SEED, 13])
    return {
        "atr": _atr_entries(),
        "reference_quote": _quote_entries(),
        "zones": _zone_entries(rng),
        "age": _age_entries(rng),
        "distance_bounds": _distance_entries(rng),
        "limit_price": _limit_entries(rng),
    }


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
    frame_rows = sorted(
        {case["mask"]["row"] for tape in trade_setup_tapes for case in tape["cases"]} - {None}
    )
    discrete = build_discrete_trading_action_schema(20)
    invalid_for_json = [
        {**case, "action": [_json_number(value) for value in case["action"]]} for case in invalid
    ]
    return {
        "fixture": "qrl-decisioning-schema",
        "version": 1,
        "source": "generated from the Python reference by tests/integration/parity/test_native_decisioning_fixture.py",
        "schemas": _schema_entries(),
        "catalog": _catalog_entries(),
        "observations": _observation_entries(),
        "discrete_tape": [{"index": i, "name": discrete.names[i]} for i in range(discrete.width)],
        "discrete_decode_tape": _discrete_decode_tape(),
        "overlay_tapes": overlay_tapes,
        "entry_idea_frame": _entry_idea_frame_entries(frame_rows),
        "trade_setup_tapes": trade_setup_tapes,
        "strict_trade_setup_tapes": _strict_trade_setup_tape(),
        "invalid_cases": invalid_for_json,
        "overlay_gating_tapes": [
            _gating_tape(flags, index) for index, flags in enumerate(_overlay_flag_sets())
        ],
        "candidate_feature_tape": _candidate_feature_tape(np.random.default_rng([SEED, 5])),
        "checkpoint_identity_cases": _checkpoint_cases(),
        "entry_state": _entry_state_entries(),
        "input_resolution": _input_resolution_entries(),
    }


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
    assert [cid for cid, _ in catalog["candidate_feature_columns"]] == list(range(1, 109))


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


def test_trade_setup_masks_are_read_from_a_real_entry_idea_frame(
    generated_fixture: dict[str, Any],
) -> None:
    """Every feature-row case's eligible set is the positive candidate values of its frame row."""
    rows = {row["row"]: row["values"] for row in generated_fixture["entry_idea_frame"]["rows"]}
    kinds: set[str] = set()
    for tape in generated_fixture["trade_setup_tapes"]:
        for case in tape["cases"]:
            mask = case["mask"]
            kinds.add(mask["kind"])
            if mask["kind"] == "no_feature_row":
                assert mask["eligible_ids"] is None
                continue
            positives = [cid for cid, value in enumerate(rows[mask["row"]], start=1) if value > 0.0]
            assert mask["eligible_ids"] == [NO_TRADE_ID, *positives]
    assert kinds == {
        "no_feature_row",
        "no_trade_only",
        "single_eligible",
        "several_eligible",
        "most_eligible",
    }
    frame = _trade_setup_frame()
    names = generated_fixture["entry_idea_frame"]["candidate_columns"]
    for row_entry in generated_fixture["entry_idea_frame"]["rows"]:
        assert frame.iloc[row_entry["row"]][names].astype(float).tolist() == row_entry["values"]


def test_entry_idea_frame_is_produced_by_the_feature_builder() -> None:
    frame = _trade_setup_frame()
    idea_columns = set(build_entry_idea_features(frame).columns)
    source_columns = [c for c in frame.columns if c not in idea_columns]
    rebuilt = build_entry_idea_features(frame[source_columns])
    for column in rebuilt.columns:
        pd.testing.assert_series_equal(frame[column], rebuilt[column], check_names=False)
    active = 0
    for _, name in _candidate_columns():
        values = frame[name].to_numpy()
        assert set(np.unique(values)) <= {0.0, 1.0}
        active += int(values.any())
    # Most setups fire somewhere on this frame, and at least one never fires, so both the
    # eligible and the inactive branch of the mask are reachable from the real builder output.
    assert active >= 0.8 * (TRADE_SETUP_CATEGORY_COUNT - 1)
    assert active < TRADE_SETUP_CATEGORY_COUNT - 1


def test_entry_state_tapes_exercise_every_transition_and_refusal(
    generated_fixture: dict[str, Any],
) -> None:
    lifecycle = generated_fixture["entry_state"]
    errors = set()
    states = set()
    expired = invalidated = 0
    for tape in lifecycle["tapes"]:
        for step in tape["steps"]:
            errors.add(step["result"]["error"])
            states.add(step["after"]["state"])
            expired += step["after"]["counters"][1] > 0
            invalidated += step["after"]["counters"][2] > 0
    assert states == set(ENTRY_STATES)
    assert errors == {None, "evidence_out_of_order", "invalid_transition"}
    assert expired and invalidated
    assert all(case["refused"] for case in lifecycle["refusals"])


def test_input_resolution_cases_cover_every_branch(generated_fixture: dict[str, Any]) -> None:
    resolution = generated_fixture["input_resolution"]
    atr = resolution["atr"]
    assert {case["expected"] is None for case in atr} == {True, False}
    quotes = resolution["reference_quote"]
    assert any(case["expected"] is None and case["tick_execution_required"] for case in quotes)
    assert any(
        case["tickbook_present"]
        and case["last_quote"] is not None
        and case["expected"] == case["last_quote"]
        for case in quotes
    )
    zones = resolution["zones"]["select"]
    assert any(case["expected"] is not None for case in zones)
    assert any(case["expected"] is None for case in zones)
    limits = resolution["limit_price"]
    assert any(case["error"] for case in limits) and any(not case["error"] for case in limits)
