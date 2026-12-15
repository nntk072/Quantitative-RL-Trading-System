"""Builds the native trading kernel from a live ``TradingEnv`` (NATIVE-ENVIRONMENT Phase H, D-82).

The builder reads the environment's arrays and configuration once. Every setting is mapped to the native spec with
an exact conversion, or the build refuses with a named reason. A configuration the integer kernel cannot represent
exactly raises ``NativeBuildRefused``; nothing is rounded, filled or skipped.

The mapping covers the discrete (decided) action path without strategy, trade-setup or candidate-geometry entries,
which is the path ``native/environment/src/env.rs::resolve_decided`` implements. The stop is the decision bar's
swing (``last_swing_high``/``last_swing_low``) less or plus the buffer, as ``_decode_action`` sets it without
strategy reads. The target and the sizing follow the native risk policy.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import pandas as pd

from simulation.environment import native_facade as facade
from simulation.environment.native_facade import MONEY_UNITS_PER_CENT

NS_PER_MINUTE = 60_000_000_000
EXECUTION_MODE = "bar_reference"
TERMINAL_POLICY = "liquidate"
SWING_HIGH = "last_swing_high"
SWING_LOW = "last_swing_low"
CLOSE_COLUMN = "close"
EMA_COLUMN = "ema_21"
ATR_COLUMNS = ("atr_5", "atr")
BASIS_NAMES = {"ftmo_midnight_balance": "midnight_balance", "session_net_equity": "session_equity"}
ANCHOR_NAMES = {"static": "static", "eod": "end_of_day", "intraday_trailing": "intraday_trailing"}

# Refusal names this builder adds. They extend ``native_facade`` names for configurations the integer kernel cannot
# represent exactly, which the facade would otherwise accept.
CENTS_RESOLUTION = "cents_resolution"
TICK_GRID = "tick_grid"
LOT_RESOLUTION = "lot_resolution"
BAR_SPREAD = "bar_spread"
SWING_TICK_GRID = "swing_tick_grid"
RR_TICK_GRID = "rr_tick_grid"
PER_TRADE_LIMIT_PERCENT_EQUITY = "per_trade_limit_percent_equity"
ACCOUNT_SCHEMA = "account_schema"
PORTED_ACCOUNT_SCHEMA = "account-state-v1"
PORTED_ACCOUNT_SCHEMA_V2 = "account-state-v2"


class NativeBuildRefused(ValueError):
    """A configuration the native kernel does not represent exactly. ``reason`` names the refusal."""

    def __init__(self, reason: str, detail: str) -> None:
        """Names the refusal ``reason`` in the message with its ``detail``.

        Args:
            reason: Short name of the refused feature or condition.
            detail: Explanation of why the configuration cannot be represented exactly.
        """
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def _whole(value: float, label: str, reason: str = LOT_RESOLUTION) -> int:
    """A value as a whole number of native units, or a named refusal.

    Args:
        value: Value to convert.
        label: Name of the quantity in the refusal message.
        reason: Refusal reason name used when the value is not a whole number.

    Returns:
        The value as an int.
    """
    value = float(value)
    rounded = round(value)
    if not math.isfinite(value) or abs(value - rounded) > 1e-9:
        raise NativeBuildRefused(reason, f"{label} {value!r} is not a whole number of native units")
    return int(rounded)


def _cents(value: float, label: str) -> int:
    """A dollar value as whole money units (1/100 cent), or a named refusal.

    The native spec keys keep their historical ``_cents`` suffix; their values are money units.
    shortcut: the suffix is misleading, rename to ``_units`` when the Rust spec parser is next changed.

    Args:
        value: Dollar amount to convert.
        label: Name of the quantity in the refusal message.

    Returns:
        The amount in money units.
    """
    return _whole(float(value) * 100.0 * MONEY_UNITS_PER_CENT, label, CENTS_RESOLUTION)


def _ticks(price: float, tick: float, label: str) -> int:
    """A bar price as whole ticks; an off-grid price is a named refusal, not a bare ``ValueError``.

    Args:
        price: Bar price in price units.
        tick: Tick size in price units.
        label: Name of the bar field, used in the refusal message.

    Returns:
        Price as an integer count of ticks.
    """
    try:
        return facade._to_ticks(price, tick, label)
    except ValueError as exc:
        raise NativeBuildRefused(TICK_GRID, str(exc)) from exc


def _native_module() -> Any:
    """The ``qrl_native`` extension, imported lazily as the other native adapters do.

    Returns:
        The imported ``qrl_native`` module.
    """
    return importlib.import_module("qrl_native")


def _bar_times_ns(env: Any) -> np.ndarray[Any, Any]:
    """Bar open times in nanoseconds since the epoch, from the shared bundle or the bar frame.

    Args:
        env: Live environment whose decision bars are read.

    Returns:
        Bar open times as int64 nanoseconds since the epoch.
    """
    if getattr(env, "_bundle_arrays", None) is not None:
        return np.asarray(env._bundle_arrays["bar_time_ns"], dtype=np.int64)
    index = pd.DatetimeIndex(env.bars.index)
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.to_numpy(dtype="datetime64[ns]").view(np.int64)


def native_bars(env: Any) -> list[dict[str, Any]]:
    """Native bar records of every decision bar. Refuses a bar the tick grid or the spread cannot represent.

    Args:
        env: Live environment whose decision bars are converted.

    Returns:
        One native bar record per decision bar.
    """
    tick = float(env.cost_model.point_size)
    times = _bar_times_ns(env)
    spread = np.asarray(env._spread_arr, dtype=float)
    if np.isnan(spread).any():
        raise NativeBuildRefused(
            BAR_SPREAD, "bars have missing spreads; the kernel needs every spread"
        )
    if len(times) > 1 and not np.all(np.diff(times) > 0):
        raise NativeBuildRefused("bar_times", "bar times must be strictly increasing")
    step_ns = int(env._minutes_per_step) * NS_PER_MINUTE
    records: list[dict[str, Any]] = []
    for index in range(int(env._n_bars)):
        records.append(
            {
                "time_ns": int(times[index]),
                "seq": 0,
                "close_time_ns": int(times[index]) + step_ns,
                "open": _ticks(float(env._open_arr[index]), tick, "open"),
                "high": _ticks(float(env._high_arr[index]), tick, "high"),
                "low": _ticks(float(env._low_arr[index]), tick, "low"),
                "close": _ticks(float(env._close_arr[index]), tick, "close"),
                "spread_ticks": _whole(spread[index] / tick, "spread", BAR_SPREAD),
            }
        )
    return records


def native_features(env: Any) -> list[list[float | None]]:
    """Feature rows with NaN carried as ``None``: the kernel masks a missing value, it does not fill it.

    Args:
        env: Live environment whose feature rows are converted.

    Returns:
        Feature rows as lists of floats, with missing values as None.
    """
    values = np.asarray(env._features_arr, dtype=float)
    return [[None if not math.isfinite(v) else float(v) for v in row] for row in values]


def _check_swing_grid(env: Any) -> None:
    """The decided stop is the swing in whole ticks, so a swing off the tick grid is refused (Python keeps the price).

    Args:
        env: Live environment whose decided swing stops are checked.
    """
    tick = float(env.cost_model.point_size)
    for name in (SWING_HIGH, SWING_LOW):
        values = np.asarray(env._features_arr, dtype=float)[:, _column(env, name)]
        values = values[np.isfinite(values)]
        if bool((np.abs(values / tick - np.round(values / tick)) > 1e-9).any()):
            raise NativeBuildRefused(
                SWING_TICK_GRID, f"the feature {name!r} is off the integer tick grid"
            )


def _column(env: Any, name: str) -> int:
    """The feature column index of ``name``, or a named refusal when the feature set lacks it.

    Args:
        env: Live environment whose feature set is read.
        name: Feature column name.

    Returns:
        Index of the column within the feature set.
    """
    index = env._features_col_to_idx.get(name)
    if index is None:
        raise NativeBuildRefused(
            facade.ENTRY_DECODING, f"feature column {name!r} is not in the feature set"
        )
    return int(index)


def _atr_column(env: Any) -> str:
    """The ATR column the progress rule reads: ``atr_5`` when present, else ``atr`` (as ``_resolve_atr``).

    Args:
        env: Live environment whose feature set is read.

    Returns:
        Name of the ATR column the progress rule reads.
    """
    for name in ATR_COLUMNS:
        if name in env._features_col_to_idx:
            return name
    raise NativeBuildRefused(facade.POSITION_GUARDS, "no ATR column for the progress rule")


def _guardrail_limits(env: Any) -> dict[str, Any]:
    """Guardrail limits in cents and fractions, as the reward and breach checks read them (initial balance basis).

    Args:
        env: Live environment whose guardrail settings are read.

    Returns:
        Guardrail limits in cents and fractions.
    """
    guard = env.guardrails
    initial = float(env.initial_balance)
    return {
        "daily": initial * float(guard.daily_loss_limit_pct),
        "soft_daily": initial * float(guard.soft_daily_loss_limit_pct),
        "max_loss": initial * float(guard.max_loss_limit_initial_pct),
        "soft_max_loss": initial * float(guard.soft_max_loss_limit_initial_pct),
        "trailing_fraction": float(guard.trailing_dd_limit),
        "soft_trailing_fraction": float(guard.soft_trailing_dd_limit),
        "anchor": ANCHOR_NAMES.get(str(guard.max_drawdown_mode)),
    }


def _band_fields(env: Any) -> dict[str, Any]:
    """The reward band fields (USD and fractions) the native band reads; zero soft limits are absent.

    Args:
        env: Live environment whose reward band is read.

    Returns:
        Reward band fields in USD and fractions.
    """
    limits = _guardrail_limits(env)
    fields: dict[str, Any] = {
        "max_loss_usd": limits["max_loss"],
        "trailing_dd_limit": limits["trailing_fraction"],
    }
    if limits["soft_max_loss"] > 0.0:
        fields["soft_max_loss_usd"] = limits["soft_max_loss"]
    if limits["soft_trailing_fraction"] > 0.0:
        fields["soft_trailing_dd"] = limits["soft_trailing_fraction"]
    return fields


def _reward_spec(env: Any) -> dict[str, Any]:
    """The native reward spec of the environment's reward mode (the sweep and strategy shaping are refused).

    Args:
        env: Live environment whose reward mode is read.

    Returns:
        Native reward spec of the reward mode.
    """
    mode = str(env.reward_mode)
    if mode == "survival":
        return {"kind": "survival"}
    fn = env.reward_fn
    # A composite is refused by its type: the sweep flag is not the only way to build one (a strategy reward wraps it too).
    if getattr(env, "use_sweep_reward", False) or type(fn).__name__ == "CompositeReward":
        raise NativeBuildRefused(
            facade.SWEEP_REWARD, "the sweep composite is refused until its strategy term is ported"
        )
    if mode == "equity_delta_r":
        return {"kind": "equity_delta_r", "fixed_risk_usd": float(env.fixed_risk_usd)}
    if mode == "equity_log_growth":
        return {"kind": "equity_log_growth", "scale": float(fn.scale)}
    if mode == "dsr":
        return {"kind": "dsr", "eta": float(fn.eta), **_band_fields(env)}
    if mode == "pnl":
        return {
            "kind": "pnl",
            "soft_loss_frac": 0.01,
            "soft_band_weight": float(fn.soft_band_weight),
            **_band_fields(env),
        }
    if mode == "rr":
        return {"kind": "rr", "soft_loss_frac": 0.01, "soft_band_weight": 0.05, **_band_fields(env)}
    raise NativeBuildRefused(f"reward_{mode}", "the reward mode is not ported")


def _breach_spec(env: Any, limits: dict[str, Any]) -> dict[str, Any]:
    """The breach latch. The floor is initial less the allowance (static) or the ratchet allowance (dynamic).

    Args:
        env: Live environment whose breach settings are read.
        limits: Guardrail limits from the guardrail limit reader.

    Returns:
        Breach latch spec.
    """
    anchor = limits["anchor"]
    if anchor is None:
        raise NativeBuildRefused("max_loss_mode", "unknown max-loss mode")
    initial = float(env.initial_balance)
    spec: dict[str, Any] = {
        "drawdown_anchor": anchor,
        "trailing_dd_fraction": limits["trailing_fraction"],
        # Survival scores a breach as -1 in the kernel (env.rs survival outcome), so its reward object carries no penalty.
        "breach_penalty": -1.0
        if str(env.reward_mode) == "survival"
        else float(env.reward_fn.breach_penalty),
        "episodic": bool(env.episodic),
    }
    if anchor == "static":
        spec["max_loss_floor_cents"] = _cents(initial - limits["max_loss"], "static max-loss floor")
        spec["max_loss_allowance_cents"] = None
    else:
        spec["max_loss_floor_cents"] = None
        spec["max_loss_allowance_cents"] = _cents(limits["max_loss"], "max-loss allowance")
    return spec


def _account_v2_spec(env: Any, limits: dict[str, Any]) -> dict[str, Any] | None:
    """The account-state-v2 limits, or None for account-state-v1.

    The v2 coordinates are ported on the trade-setup path with normalized account state: the trade's target is one
    explicit action, so the native kernel holds one target. Multi-target ladders and a percent-of-equity per-trade limit
    (a dynamic limit) are refused by name.

    Args:
        env: Live environment whose account settings are read.
        limits: Guardrail limits from the guardrail limit reader.

    Returns:
        Account-state-v2 spec, or None for account-state-v1.
    """
    if env.observation_schema.version != PORTED_ACCOUNT_SCHEMA_V2:
        return None
    if not bool(getattr(env, "normalize_account", False)):
        raise NativeBuildRefused(ACCOUNT_SCHEMA, "account-state-v2 requires normalize_account=True")
    if not bool(getattr(env, "trade_setup_actions", False)):
        raise NativeBuildRefused(
            ACCOUNT_SCHEMA,
            "account-state-v2 is ported on the trade-setup path (one explicit target); "
            "multi-target take-profit ladders are not ported",
        )
    guard = env.guardrails
    percent = str(guard.limit_value_mode) == "percent_equity"
    return {
        "age_scale_bars": float(env.observation_age_scale_bars),
        "minutes_per_step": float(env._minutes_per_step),
        "risk_per_trade_usd": 0.0 if percent else float(guard.risk_per_trade_limit),
        "risk_per_trade_pct": float(guard.risk_per_trade_limit_pct) if percent else None,
        "daily_loss_limit_usd": float(limits["daily"]),
        "max_loss_limit_usd": float(limits["max_loss"]),
        "trailing_dd_limit": float(limits["trailing_fraction"]),
    }


def _day_spec(env: Any, limits: dict[str, Any]) -> dict[str, Any] | None:
    """The day accounting: the daily-loss limits and the daily-PnL basis.

    Args:
        env: Live environment whose day accounting is read.
        limits: Guardrail limits from the guardrail limit reader.

    Returns:
        Day accounting spec, or None when the day accounting is not used.
    """
    # The account is created by ``reset`` (after the build), so the basis comes from the policy it is created from:
    # ``AccountState`` uses the policy override, else session equity.
    requested = env.trading_policy.daily_pnl_basis or "session_equity"
    basis = BASIS_NAMES.get(str(requested))
    if basis is None:
        raise NativeBuildRefused("daily_basis", f"daily PnL basis {requested!r} is not ported")
    if str(env.trading_policy.daily_loss_reset_source) != "supplied_session_id_transition":
        raise NativeBuildRefused(
            "daily_basis", "the FTMO midnight daily reset is not ported; the session transition is"
        )
    return {
        "basis": basis,
        "daily_loss_limit_cents": _cents(limits["daily"], "daily loss limit")
        if limits["daily"] > 0.0
        else None,
        "soft_daily_loss_limit_cents": _cents(limits["soft_daily"], "soft daily loss limit")
        if limits["soft_daily"] > 0.0
        else None,
    }


def _risk_policy(env: Any) -> dict[str, Any]:
    """The sizing policy of a decided entry. A percent-of-equity per-trade limit is refused (the kernel holds a fixed one).

    Args:
        env: Live environment whose sizing policy is read.

    Returns:
        Sizing policy spec of decided entries.
    """
    if str(getattr(env, "risk_mode", "fixed")) not in ("fixed", "dollar_band", "dynamic"):
        raise NativeBuildRefused(facade.ENTRY_DECODING, "unknown risk mode")
    if bool(getattr(env, "repeated_payout_policy", False)) and str(env.risk_mode) == "dollar_band":
        raise NativeBuildRefused(
            facade.REPEATED_PAYOUT,
            "the dollar-band risk mode is not ported on the repeated-payout path",
        )
    low, high = (float(value) for value in env.risk_frac_range)
    return {
        "mode": str(env.risk_mode),
        "fixed_risk_usd": float(env.fixed_risk_usd),
        "risk_band_max_usd": float(env.risk_band_max_usd),
        "risk_frac_low": low,
        "risk_frac_high": high,
        "max_loss_per_trade_usd": float(env.max_loss_per_trade_usd),
        "guardrail_per_trade_limit_usd": float(env.guardrails.risk_per_trade_limit),
        # percent_equity: the limit is this fraction of the current equity (Python `risk_per_trade_limit_for`).
        "guardrail_per_trade_fraction": float(env.guardrails.risk_per_trade_limit_pct)
        if str(env.guardrails.limit_value_mode) == "percent_equity"
        else None,
    }


def _start_index(env: Any) -> int:
    """The first decision bar: the first NY-session bar at or after the observation window (Python ``reset``).

    Args:
        env: Live environment whose decision bars are indexed.

    Returns:
        Index of the first decision bar.
    """
    ny = np.asarray(env._ny_indices, dtype=np.int64)
    if ny.size == 0:
        return 0
    position = min(int(np.searchsorted(ny, int(env.obs_window), side="left")), int(ny.size) - 1)
    return int(ny[position])


def _exit_layer(env: Any) -> dict[str, Any]:
    """The exit layer of the position guards, the progress rule, the EMA exit and the swing stop columns.

    Args:
        env: Live environment whose exit settings are read.

    Returns:
        Exit layer spec of the position guards.
    """
    tick = float(env.cost_model.point_size)
    layer: dict[str, Any] = {
        "max_age_hours": float(env._eod_max_age_hours),
        "adverse_cut": {
            "max_loss_usd": float(env._eod_max_loss_usd),
            "respect_planned_risk": bool(env._eod_respect_planned_risk),
            "planned_risk_mult": float(env._eod_planned_risk_mult),
        },
        "breakeven": None,
        "take_profit": None,
        "ema": None,
        "progress": {
            "atr_column": _column(env, _atr_column(env)),
            "progress_atr": float(env._eod_progress_atr),
            "stale_bars": int(env._eod_stale_bars),
        },
        "tick_exits": bool(getattr(env, "tick_execution_required", False)),
        "session_end": bool(env.block_overnight),
        "swing_high_column": _column(env, SWING_HIGH),
        "swing_low_column": _column(env, SWING_LOW),
        "close_column": _column(env, CLOSE_COLUMN),
        # The confirmed-swing trail of a position whose stop mode reached `trailing` (Python `_apply_trailing_stop`).
        "trailing_buffer_points": float(env.sl_buffer_pts),
    }
    if float(env._breakeven_trigger_r) > 0.0:
        layer["breakeven"] = {
            "trigger_r": float(env._breakeven_trigger_r),
            "buffer_ticks": _whole(
                float(env._breakeven_buffer_pts) / tick, "breakeven buffer", LOT_RESOLUTION
            ),
        }
    if bool(env.allow_agent_tp_mode):
        layer["take_profit"] = {"alpha": float(env.tp_breakeven_alpha)}
    if bool(env.allow_ema_exit):
        layer["ema"] = {
            "column": _column(env, EMA_COLUMN),
            "runner_fraction": float(env.ema_runner_fraction),
        }
    return layer


def native_spec(env: Any, feature_width: int) -> dict[str, Any]:
    """The native ``EnvSpec`` dict of a live environment. Every field is exact or the build refuses.

    Args:
        env: Live environment to mirror.
        feature_width: Number of feature columns per bar.

    Returns:
        Native EnvSpec dictionary.
    """
    if bool(getattr(env, "tick_execution_required", False)):
        if bool(getattr(env, "server_side_protective_orders", False)):
            raise NativeBuildRefused(
                facade.TICK_EXECUTION, "server-side protective orders are not ported"
            )
        if getattr(env, "_tickbook", None) is None:
            raise NativeBuildRefused(
                facade.TICK_EXECUTION, "tick-only execution requires a tick book"
            )
    # Strategy and trade-setup entries are ported (native_trade_setup_bridge, attached in build_native_environment).
    if bool(getattr(env, "agent_entry_execution", False)) and not bool(
        getattr(env, "trade_setup_actions", False)
    ):
        raise NativeBuildRefused(
            facade.ENTRY_DECODING, "agent entry execution is ported on the trade-setup schema only"
        )
    entry_schemas = ("continuous_actions",)
    for flag in entry_schemas:
        if bool(getattr(env, flag, False)):
            raise NativeBuildRefused(
                facade.ENTRY_DECODING, f"{flag} entries are not ported; only the discrete path is"
            )
    cost = env.cost_model
    tick = float(cost.point_size)
    contract = float(env.contract_size)
    lot_step = float(env.lot_step)
    limits = _guardrail_limits(env)
    spec: dict[str, Any] = {
        "execution": {
            "mode": EXECUTION_MODE,
            "terminal": TERMINAL_POLICY,
            # One native lot is one lot step: money units per tick of that lot (1/100 cent each).
            "cents_per_tick_per_lot": _whole(
                tick * contract * float(cost.point_value) * lot_step * 100.0 * MONEY_UNITS_PER_CENT,
                "money units per tick per lot",
                CENTS_RESOLUTION,
            ),
            "commission_cents_per_lot": _cents(
                float(cost.commission_per_lot) * lot_step, "commission per lot"
            ),
            "lot_rule": {
                "min_lots": _whole(float(env.min_lot) / lot_step, "minimum lot"),
                "max_lots": _whole(float(env.max_lot) / lot_step, "maximum lot"),
                "step_lots": 1,
            },
            "default_spread_ticks": _whole(float(cost.spread_points) / tick, "default spread"),
            "protective_slippage_ticks": _whole(
                float(cost.slippage_points) / tick, "protective slippage"
            ),
            "market_slippage_ticks": _whole(float(cost.slippage_points) / tick, "market slippage"),
            "liquidity_cap_lots": None,
            "starting_cash_cents": _cents(float(env.initial_balance), "starting cash"),
        },
        "reward": _reward_spec(env),
        "breach": _breach_spec(env, limits),
        "day_accounting": _day_spec(env, limits),
        "repeated_payout": None,
        "obs_window": int(env.obs_window),
        "feature_width": int(feature_width),
        "feature_validity_channels": bool(getattr(env, "feature_validity_channels", False)),
        "tick_size_price": tick,
        # The entry's margin (`broker.required_margin`, price * lots * contract_size * margin_pct) per tick of one native lot
        # step, in money units; an entry from flat whose equity is below it is refused (`insufficient_margin`).
        "margin_cents_per_tick_per_lot": tick
        * lot_step
        * contract
        * float(env.broker.margin_pct)
        * 100.0
        * MONEY_UNITS_PER_CENT,
    }
    account_v2 = _account_v2_spec(env, limits)
    if account_v2 is not None:
        spec["account_v2"] = account_v2
    if bool(getattr(env, "repeated_payout_policy", False)):
        policy = env.trading_policy
        spec["repeated_payout"] = {
            "operating_balance_cents": _cents(float(policy.operating_balance), "operating balance"),
            "profit_target_cents": _cents(float(policy.profit_target_balance), "profit target"),
            "max_agent_risk_frac": float(policy.max_agent_risk_frac),
            "execution_reserve_usd": float(policy.execution_reserve_usd),
        }
    return spec


def build_native_environment(env: Any) -> Any:
    """The native ``TradingEnvironment`` of a live environment, with every per-bar input attached.

    Args:
        env: Live environment to mirror.

    Returns:
        Native TradingEnvironment with every per-bar input attached.

    Raises:
        NativeBuildRefused: The configuration is not represented exactly; the reason names it.
    """
    schema = env.observation_schema
    if int(getattr(env, "fill_latency_bars", 0) or 0) > 0:
        raise NativeBuildRefused(facade.FILL_LATENCY_BARS, "bar fill latency is not ported")
    if schema.version not in (PORTED_ACCOUNT_SCHEMA, PORTED_ACCOUNT_SCHEMA_V2) or bool(
        schema.entry_state_visibility
    ):
        raise NativeBuildRefused(
            ACCOUNT_SCHEMA, f"observation schema {schema.version!r} is not ported"
        )
    features = native_features(env)
    width = int(np.asarray(env._features_arr).shape[1])
    spec = native_spec(env, width)
    session_ids = getattr(env, "_session_ids_arr", None)
    # The daily reset starts at a supplied session transition (Python ``_current_session_id``: zero without a session).
    day_ids = (
        [0] * int(env._n_bars) if session_ids is None else [int(value) for value in session_ids]
    )
    native = _native_module().TradingEnvironment(
        spec,
        native_bars(env),
        features,
        None if session_ids is None else [int(value) for value in session_ids],
        "full",
        day_ids if spec.get("day_accounting") is not None else None,
    )
    native.set_risk_policy(_risk_policy(env))
    native.set_start_index(_start_index(env))
    if bool(getattr(env, "tick_execution_required", False)):
        ts_ns, bid, ask = env._tickbook.arrays()
        tick = float(env.cost_model.point_size)
        off_grid = (
            np.abs(
                np.asarray(bid, dtype=float) / tick - np.round(np.asarray(bid, dtype=float) / tick)
            )
            > 1e-9
        )
        off_grid |= (
            np.abs(
                np.asarray(ask, dtype=float) / tick - np.round(np.asarray(ask, dtype=float) / tick)
            )
            > 1e-9
        )
        if bool(off_grid.any()):
            raise NativeBuildRefused(facade.TICK_EXECUTION, "tick quote off the integer tick grid")
        native.attach_ticks(
            [int(value) for value in np.asarray(ts_ns, dtype=np.int64)],
            [float(value) for value in np.asarray(bid, dtype=float)],
            [float(value) for value in np.asarray(ask, dtype=float)],
        )
        native.set_tick_quote_wait_ns(
            _whole(float(env.max_tick_quote_wait_ms) * 1_000_000.0, "tick quote wait")
        )
        native.set_randomized_latency_ns(
            _whole(float(env.randomized_fill_latency_ms) * 1_000_000.0, "fill latency")
        )
    # The exit layer validates tick exits against the attached tick series, so it follows the ticks.
    native.set_exit_layer(_exit_layer(env))
    native.set_peak_dd(
        float(env.peak_trailing_dd_limit), float(env._peak_eod_trailing_dd_limit_usd)
    )
    native.attach_ny_indices([int(value) for value in env._ny_indices])
    native.attach_news_mask(facade.news_mask_from_env(env))
    if bool(getattr(env, "strategy_actions", False)) or bool(
        getattr(env, "trade_setup_actions", False)
    ):
        from simulation.environment.native_trade_setup_bridge import attach_trade_setup

        attach_trade_setup(native, env)
    return native


class NativeEpisode:
    """Runs the native kernel for a live environment's discrete (decided) action path (D-82).

    ``reset`` and ``step`` return the Gymnasium shapes of ``TradingEnv``: a dict of ``seq``, ``seq_mask`` and
    ``account`` arrays, and the reward, termination, truncation and an info dict. The Python trade log and the
    Python reporting are not maintained on this path; the kernel's ledger is the record.
    """

    def __init__(self, env: Any) -> None:
        """Builds the native kernel for ``env`` and starts at its first decision bar.

        Args:
            env: Live environment whose configuration and bars the kernel mirrors.
        """
        self.env = env
        self.native = build_native_environment(env)
        self._start = _start_index(env)
        self._index = self._start
        tick = float(env.cost_model.point_size)
        self._stop_ticks = _whole(float(env.swing_buffer_pts) / tick, "swing buffer")
        _check_swing_grid(env)
        low, high = (float(value) for value in env.risk_frac_range)
        rr_low, rr_high = (float(value) for value in env.rr_ratio_range)
        # The target is the reward-to-risk multiple of a whole-tick distance: only whole multiples land on the tick grid.
        if any(
            abs(value - round(value)) > 1e-9
            for value in (rr_low, (rr_low + rr_high) / 2.0, rr_high)
        ):
            raise NativeBuildRefused(
                RR_TICK_GRID, "the reward-to-risk levels are not whole multiples of the tick"
            )
        self._sizing = (low, high, rr_low, rr_high)
        width = int(np.asarray(env._features_arr).shape[1])
        self._width = 2 * width if bool(getattr(env, "feature_validity_channels", False)) else width
        obs_arr = getattr(env, "_obs_features_arr", None)
        self._project_obs_seq = obs_arr is not None and list(
            getattr(env, "_obs_columns", [])
        ) != list(getattr(env, "_features_cols", []))

    def _arrays(self, observation: Any) -> dict[str, np.ndarray[Any, Any]]:
        """The native observation as the Python environment's observation arrays.

        Args:
            observation: Observation mapping returned by the native kernel.

        Returns:
            Observation arrays keyed as in the Python environment.
        """
        obs_window = int(self.env.obs_window)
        if not self._project_obs_seq:
            return {
                "seq": np.asarray(observation["seq"], dtype=np.float32).reshape(
                    obs_window, self._width
                ),
                "seq_mask": np.asarray(observation["seq_mask"], dtype=np.float32),
                "account": np.asarray(observation["account"], dtype=np.float32),
            }
        from decisioning.observations import pad_observation_window
        from simulation.environment.observations.schema import (
            _prepare_rolling_window_with_cache,
            prepare_observation_feature_channels,
        )

        env = self.env
        prev_idx = getattr(env, "step_idx", None)
        env.step_idx = self._index
        try:
            start_idx = int(env._session_seq_start())
            if (
                bool(getattr(env, "mtf", False)) or bool(getattr(env, "trade_setup_actions", False))
            ) and env._m1_idx.size:
                seq, _ = _prepare_rolling_window_with_cache(
                    env._obs_features_arr,
                    start_idx,
                    self._index,
                    obs_window,
                    columns=env._m1_idx,
                    include_validity=bool(env.feature_validity_channels),
                    cache_key="m1",
                    cache=env._m1_prepared_observation_cache,
                )
            elif bool(getattr(env, "mtf", False)) or bool(
                getattr(env, "trade_setup_actions", False)
            ):
                seq = env._obs_features_arr[start_idx : self._index]
                seq = np.zeros((seq.shape[0], 1), dtype=np.float32)
                seq.fill(np.nan)
                seq = prepare_observation_feature_channels(
                    seq, include_validity=bool(env.feature_validity_channels)
                )
            elif not getattr(env, "_obs_columns", []):
                seq = env._obs_features_arr[start_idx : self._index]
                seq = np.full_like(seq, np.nan, dtype=np.float32)
                seq = prepare_observation_feature_channels(
                    seq, include_validity=bool(env.feature_validity_channels)
                )
            else:
                seq, _ = _prepare_rolling_window_with_cache(
                    env._obs_features_arr,
                    start_idx,
                    self._index,
                    obs_window,
                    columns=None,
                    include_validity=bool(env.feature_validity_channels),
                    cache_key="m1",
                    cache=env._m1_prepared_observation_cache,
                )
            seq, seq_mask = pad_observation_window(seq, obs_window)
        finally:
            if prev_idx is not None:
                env.step_idx = prev_idx
        return {
            "seq": seq,
            "seq_mask": seq_mask,
            "account": np.asarray(observation["account"], dtype=np.float32),
        }

    def _observation(self, observation: Any) -> dict[str, np.ndarray[Any, Any]]:
        """The kernel observation plus the Python-side observation blocks of the environment at the current index.

        The trade-setup eligibility mask and the candidate-geometry block are read from the environment at the decision
        index, as the Python observation builders do (they take the step index explicitly).

        Args:
            observation: Observation mapping returned by the native kernel.

        Returns:
            Observation arrays, including the trade-setup and candidate blocks.
        """
        arrays = self._arrays(observation)
        env = self.env
        has_open_position = len(arrays["account"]) > 1 and abs(float(arrays["account"][1])) > 0.0
        if bool(getattr(env, "trade_setup_actions", False)):
            mask_key = getattr(env, "_trade_setup_mask_key", "trade_setup_mask")
            mask: np.ndarray[Any, Any]
            if has_open_position:
                mask = np.zeros(len(env._trade_setup_mask_for_step(self._index)), dtype=np.float32)
                mask[0] = 1.0
            else:
                mask = np.asarray(env._trade_setup_mask_for_step(self._index), dtype=np.float32)
            arrays[mask_key] = mask
        if bool(getattr(env, "candidate_geometry_actions", False)):
            from simulation.environment.candidate_geometry_observation import (
                build_candidate_geometry_observation,
            )

            prev_pos = getattr(env, "position", None)
            prev_idx = getattr(env, "step_idx", None)
            if has_open_position:
                env.step_idx = self._index
                env.position = object()
            try:
                for key, value in build_candidate_geometry_observation(
                    env, step_idx=self._index
                ).items():
                    arrays[key] = np.asarray(value)
            finally:
                if has_open_position:
                    env.position = prev_pos
                    if prev_idx is not None:
                        env.step_idx = prev_idx
        return arrays

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray[Any, Any]]:
        """Resets the kernel to its first decision bar and returns its observation arrays.

        Args:
            seed: Seed passed to the kernel reset.

        Returns:
            Observation arrays at the first decision bar.
        """
        self._index = self._start
        return self._observation(self.native.reset(0 if seed is None else int(seed)))

    def decided_action(self, action: Any) -> dict[str, Any]:
        """The native ``decided`` action of a Discrete(20) index; the stop is the swing plus the buffer.

        Args:
            action: Discrete action index of the decided action space.

        Returns:
            Native decided action dictionary.
        """
        low, high, rr_low, rr_high = self._sizing
        return {
            "kind": "decided",
            "index": int(np.asarray(action).item()),
            "stop_buffer_ticks": self._stop_ticks,
            "risk_frac_low": low,
            "risk_frac_high": high,
            "rr_low": rr_low,
            "rr_high": rr_high,
            "sl_mode": None,
            "tp_mode": None,
            "ema_exit": False,
        }

    def native_action(self, action: Any) -> dict[str, Any]:
        """The native action of one agent action on the current decision bar.

        Trade-setup entries hand the clipped raw vector to the kernel, which decodes and places it. Strategy entries
        use the production decoder for the direction, the stop anchor, the target fraction, the exit mode and the risk
        fraction; the stop and target modes the decoder can select beyond the kernel's are refused by name.

        Args:
            action: Agent action for the current decision bar.

        Returns:
            Native action dictionary.
        """
        env = self.env
        if bool(getattr(env, "trade_setup_actions", False)):
            raw = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
            return {"kind": "trade_setup", "raw": [float(value) for value in raw]}
        if bool(getattr(env, "strategy_actions", False)):
            row = np.asarray(env._features_arr)[self._index]
            direction, risk_frac, rr_ratio, tp_mode = env._decode_strategy_action(action, row)
            if bool(getattr(env, "allow_multi_tp", False)) or tp_mode != "rr":
                raise NativeBuildRefused(
                    facade.ENTRY_DECODING, "multi-target and non-rr target modes are not ported"
                )
            if str(getattr(env, "_selected_sl_mode", "fixed")) != "fixed":
                raise NativeBuildRefused(
                    facade.ENTRY_DECODING, "breakeven and trailing stop modes are not ported"
                )
            if int(direction) == 0:
                return self.decided_action(np.asarray(0))
            return {
                "kind": "strategy",
                "direction": int(direction),
                "sl_fraction": float(env._selected_sl_anchor),
                "tp_fraction": float(rr_ratio),
                "ema_exit": str(env._selected_exit_mode) == "ema_21",
                "risk_frac": float(risk_frac),
            }
        return self.decided_action(action)

    def step(
        self, action: Any
    ) -> tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, Any]]:
        """Applies one agent action and returns the Gymnasium tuple.

        Args:
            action: Agent action applied to the current bar.

        Returns:
            Gymnasium tuple of observation arrays, reward, terminated, truncated and info.
        """
        transition = self.native.step(self.native_action(action))
        self._index = int(transition["decision_index"])
        info = {
            "equity_cents": int(transition["equity_cents"]) / MONEY_UNITS_PER_CENT,
            "payout_cents": int(transition["payout_cents"]) / MONEY_UNITS_PER_CENT,
            "breach": transition["breach"],
            "decision_index": int(transition["decision_index"]),
            "reward_parts": dict(transition["reward_parts"]),
        }
        return (
            self._observation(transition["observation"]),
            float(transition["reward"]),
            bool(transition["terminated"]),
            bool(transition["truncated"]),
            info,
        )


class MultiSymbolNativeEpisode:
    """One native episode per symbol, joined by a manager (NATIVE-ENVIRONMENT Phase M, D-83).

    Each symbol keeps its own kernel, ledger and breach latch; the manager only routes actions and collects the
    results, so a two-symbol run equals two single-symbol runs. The symbols are processed in the order given.
    """

    def __init__(self, episodes: dict[str, NativeEpisode]) -> None:
        """Joins one native episode per symbol under a single reset and step.

        Args:
            episodes: Mapping of symbol to its native episode.
        """
        if not episodes:
            raise ValueError("a multi-symbol episode needs at least one symbol")
        self.episodes = dict(episodes)

    def reset(self, seed: int | None = None) -> dict[str, dict[str, np.ndarray[Any, Any]]]:
        """Resets every symbol's kernel; the seed is shared, as each kernel's own reset uses it.

        Args:
            seed: Seed shared by every symbol's kernel.

        Returns:
            Observation arrays keyed by symbol.
        """
        return {symbol: episode.reset(seed) for symbol, episode in self.episodes.items()}

    def step(
        self, actions: dict[str, Any]
    ) -> dict[str, tuple[dict[str, np.ndarray[Any, Any]], float, bool, bool, dict[str, Any]]]:
        """Applies one action per symbol. A missing symbol is an error, never a silent hold.

        Args:
            actions: Mapping of symbol to its agent action; it must cover every symbol.

        Returns:
            Mapping of symbol to its Gymnasium tuple.
        """
        if set(actions) != set(self.episodes):
            raise ValueError(f"actions must cover exactly the symbols {sorted(self.episodes)}")
        return {symbol: self.episodes[symbol].step(actions[symbol]) for symbol in self.episodes}


__all__ = [
    "MultiSymbolNativeEpisode",
    "NativeEpisode",
    "CENTS_RESOLUTION",
    "LOT_RESOLUTION",
    "NativeBuildRefused",
    "PER_TRADE_LIMIT_PERCENT_EQUITY",
    "build_native_environment",
    "native_bars",
    "native_features",
    "native_spec",
]
