"""Native-environment facade (NATIVE-ENVIRONMENT, plan section 15): conversion and named refusals.

Conversion (T1): ``bars_to_native`` and ``features_to_native`` turn a price-based bar frame and a feature frame
into the native kernel's form, and refuse anything they cannot represent exactly: prices off the tick grid,
missing spreads, non-increasing times, a feature width mismatch and non-finite features. Nothing is rounded.

Refusals: ``TradingEnv(native_environment=True)`` is the opt-in path to the native kernel. The native kernel
supports the reward classes ported so far (DSR, log growth, equity delta R, PnL), the breach latch and day
accounting. Anything else the environment does is not ported yet, and the facade refuses it by name rather
than running a different environment. The default (``native_environment=False``) is unchanged.

The same names classify the 44 selectable variants in ``planning/native_modernization/facade_classification.json``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# Money units per cent: the native ledger counts 1/100 cent (native/domain/src/units.rs MONEY_UNITS_PER_CENT).
MONEY_UNITS_PER_CENT = 100

BAR_COLUMNS = ("time_ns", "close_time_ns", "open", "high", "low", "close", "spread_ticks")
_GRID_TOLERANCE = 1e-6


def _to_ticks(price: float, tick_size_price: float, label: str) -> int:
    """A price as an integer count of ticks; refuses a price that is not on the tick grid.

    Args:
        price: Price to convert.
        tick_size_price: Tick size in price units.
        label: Name of the quantity in the refusal message.

    Returns:
        Price as an integer count of ticks.
    """
    ticks = float(price) / tick_size_price
    nearest = round(ticks)
    if not math.isfinite(ticks) or abs(ticks - nearest) > _GRID_TOLERANCE:
        raise ValueError(f"{label} {price!r} is not on the tick grid of {tick_size_price!r}")
    return int(nearest)


def _column_to_ticks(values: NDArray[np.float64], tick_size_price: float, label: str) -> list[int]:
    """Convert a float price column to integer ticks, failing on the first off-grid value.

    Args:
        values: One-dimensional float64 price array.
        tick_size_price: Tick size in price units.
        label: Name of the quantity in the refusal message.

    Returns:
        Integer tick counts, one per element in ``values``.
    """
    ticks = values / tick_size_price
    nearest = np.rint(ticks)
    valid = np.isfinite(ticks) & (np.abs(ticks - nearest) <= _GRID_TOLERANCE)
    if not bool(valid.all()):
        bad_idx = int(np.flatnonzero(~valid)[0])
        bad_price = float(values[bad_idx])
        raise ValueError(f"{label} {bad_price!r} is not on the tick grid of {tick_size_price!r}")
    return cast(list[int], nearest.astype(np.int64).tolist())


def bars_to_native(bars: pd.DataFrame, tick_size_price: float) -> list[dict[str, Any]]:
    """Native bar records from a bar frame. Refuses anything the native kernel cannot represent exactly.

    Args:
        bars: Bar frame with one row per bar.
        tick_size_price: Tick size in price units.

    Returns:
        Native bar records, one per row.
    """
    if not math.isfinite(tick_size_price) or tick_size_price <= 0.0:
        raise ValueError("tick_size_price must be finite and positive")
    missing = [name for name in BAR_COLUMNS if name not in bars.columns]
    if missing:
        raise ValueError(f"bars are missing columns {missing}")
    if bars["spread_ticks"].isna().any():
        raise ValueError("bars have missing spread_ticks; the native kernel needs every spread")
    times = bars["time_ns"].to_numpy()
    if len(times) > 1 and not np.all(np.diff(times) > 0):
        raise ValueError("bar times must be strictly increasing")
    opens = _column_to_ticks(bars["open"].to_numpy(dtype=np.float64), tick_size_price, "open")
    highs = _column_to_ticks(bars["high"].to_numpy(dtype=np.float64), tick_size_price, "high")
    lows = _column_to_ticks(bars["low"].to_numpy(dtype=np.float64), tick_size_price, "low")
    closes = _column_to_ticks(bars["close"].to_numpy(dtype=np.float64), tick_size_price, "close")
    times_list = times.astype(np.int64).tolist()
    close_times_list = cast(list[int], bars["close_time_ns"].to_numpy(dtype=np.int64).tolist())
    spreads_list = cast(list[int], bars["spread_ticks"].to_numpy(dtype=np.int64).tolist())
    return [
        {
            "time_ns": time_ns,
            "close_time_ns": close_time_ns,
            "open": open_tick,
            "high": high_tick,
            "low": low_tick,
            "close": close_tick,
            "spread_ticks": spread_ticks,
        }
        for time_ns, close_time_ns, open_tick, high_tick, low_tick, close_tick, spread_ticks in zip(
            times_list,
            close_times_list,
            opens,
            highs,
            lows,
            closes,
            spreads_list,
            strict=True,
        )
    ]


def features_to_native(features: pd.DataFrame, width: int) -> list[list[float]]:
    """Native feature rows. Refuses a width mismatch and any non-finite value.

    Args:
        features: Feature matrix with one row per bar.
        width: Expected number of feature columns.

    Returns:
        Native feature rows.
    """
    if features.shape[1] != width:
        raise ValueError(f"features have {features.shape[1]} columns, expected {width}")
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("features contain non-finite values")
    return cast(list[list[float]], values.tolist())


# Refusal names. Each names one feature the native kernel does not implement.
TICK_EXECUTION = "tick_execution"
FILL_LATENCY_BARS = "fill_latency_bars"
STOP_MODE_STATE_MACHINE = "stop_mode_state_machine"
TAKE_PROFIT_MODE = "take_profit_mode"
POSITION_GUARDS = "position_guards"
OVERNIGHT_REPLAY = "overnight_replay"
EMA_EXIT = "ema_exit"
ENTRY_DECODING = "entry_decoding"
ACCOUNT_SCHEMA = "account_schema"
# The observation schema the kernel builds (the builder refuses any other, and any entry-state visibility).
PORTED_OBSERVATION_SCHEMA = "account-state-v1"
# account-state-v2 is ported with normalized account state on the trade-setup path; the builder refuses other configs.
PORTED_OBSERVATION_SCHEMA_V2 = "account-state-v2"
PEAK_TRAILING_DRAWDOWN = "peak_trailing_drawdown"
SWEEP_REWARD = "sweep_reward"
SURVIVAL_REWARD = "survival_reward"
RMULTIPLE_REWARD = "rmultiple_reward"
NON_EPISODIC_SCOPE = "non_episodic_scope"
REPEATED_PAYOUT = "repeated_payout"
TRADE_PATTERN_FILTER = "trade_pattern_filter"
MAX_ROOM_RISK_FRAC = "max_room_risk_frac"

# The default configuration of the environment and of the production config.
_SUPPORTED_REWARDS_NATIVE = (
    "dsr",
    "pnl",
    "equity_log_growth",
    "equity_log_growth_drawdown",
    "equity_delta_r",
)


def refusals(env: Any) -> list[str]:
    """Named features of a live ``TradingEnv`` that the native kernel does not implement.

    Args:
        env: Live environment to check.

    Returns:
        Names of the unsupported features, in a stable order.
    """
    names: list[str] = []
    # Tick execution is ported (zero-latency and randomized latency, D-89..D-102). Server-side protective orders are not.
    if bool(getattr(env, "tick_execution_required", False)) and bool(
        getattr(env, "server_side_protective_orders", False)
    ):
        names.append(TICK_EXECUTION)
    # Bar fill latency (whole M1 bars after the next-bar fill) is not ported: the arrival quote would re-place the target
    # and stop (production `_try_enter_position` at the fill quote), which the kernel places at the decision quote.
    if int(getattr(env, "fill_latency_bars", 0) or 0) > 0:
        names.append(FILL_LATENCY_BARS)
    # The strategy, trade-setup and candidate-geometry entries are ported; the continuous entries and agent entries without
    # the trade-setup schema are not (the builder refuses them with the same name). The position guards (D-72..D-73), the
    # overnight modes (D-54, D-73), the news mask (D-56), the EMA exit (D-70), the peak drawdown (D-74), the survival,
    # R-multiple and non-episodic scopes (D-75..D-78) and repeated payout (D-79) are ported as well.
    if bool(getattr(env, "continuous_actions", False)) or (
        bool(getattr(env, "agent_entry_execution", False))
        and not bool(getattr(env, "trade_setup_actions", False))
    ):
        names.append(ENTRY_DECODING)
    # The repeated-payout budget is ported for the fixed and dynamic modes; the dollar band is not (the builder refuses it).
    if (
        bool(getattr(env, "repeated_payout_policy", False))
        and str(getattr(env, "risk_mode", "")) == "dollar_band"
    ):
        names.append(REPEATED_PAYOUT)
    # The kernel supports first-bar and random-session starts (via set_start_index); unknown modes are refused.
    reset_start_mode = str(getattr(env, "reset_start_mode", "first_bar"))
    if reset_start_mode not in ("first_bar", "random_session"):
        names.append(f"reset_start_mode_{reset_start_mode}")
    reward_mode = str(getattr(env, "reward_mode", "dsr"))
    if reward_mode not in _SUPPORTED_REWARDS_NATIVE + ("survival", "rr"):
        names.append(f"reward_{reward_mode}")
    elif reward_mode == "equity_log_growth":
        fn = getattr(env, "reward_fn", None)
        if fn is not None and any(
            float(getattr(fn, attr, 0.0) or 0.0) != 0.0
            for attr in (
                "daily_room_weight",
                "max_loss_room_weight",
                "entry_friction_weight",
                "realized_r_weight",
            )
        ):
            names.append("reward_equity_log_growth_shaping")
    return names


def refuse_unsupported(env: Any) -> None:
    """Raise ``NotImplementedError`` naming every feature of ``env`` the native kernel does not implement.

    Args:
        env: Live environment to check.
    """
    named = refusals(env)
    if named:
        raise NotImplementedError(
            "native_environment=True refuses this configuration (not yet implemented in the native kernel): "
            + ", ".join(named)
        )


def variant_refusals(
    overrides: Mapping[str, str],
    *,
    observation_schema_version: str,
    entry_state_observation: bool,
) -> list[str]:
    """Named features a selectable variant needs, from its design overrides and the production defaults.

    The overrides add the features the native kernel does not implement. The ported features (tick execution, position
    guards, overnight modes, EMA exit, peak drawdown, survival, R-multiple, non-episodic scope, repeated payout) are not
    named; server-side protective orders are. The observation schema and the entry-state visibility are
    the effective values of the variant (the production default is not in the overrides), as the builder reads them.

    Args:
        overrides: Design overrides of the variant.
        observation_schema_version: Observation schema version the variant selects.
        entry_state_observation: Whether the entry-state observation is enabled.

    Returns:
        Names of the features the variant needs that the kernel does not implement.
    """
    named: list[str] = []

    def value(key: str, default: str = "") -> str:
        """The override ``key`` in lower case, or ``default``.

        Args:
            key: Override name.
            default: Value returned when the override is absent.

        Returns:
            The lower-case override value, or the default.
        """
        return str(overrides.get(key, default)).lower()

    if value("env.server_side_protective_orders", "false") == "true":
        named.append(TICK_EXECUTION)

    if value("env.continuous_actions", "false") == "true" or (
        value("env.agent_entry_execution", "false") == "true"
        and value("env.trade_setup_actions", "false") != "true"
    ):
        named.append(ENTRY_DECODING)
    ported_schemas = (PORTED_OBSERVATION_SCHEMA, PORTED_OBSERVATION_SCHEMA_V2)
    if observation_schema_version not in ported_schemas:
        named.append(ACCOUNT_SCHEMA)
    reward_mode = str(overrides.get("env.reward_mode", "dsr"))
    if reward_mode not in _SUPPORTED_REWARDS_NATIVE + ("survival", "rr"):
        named.append(f"reward_{reward_mode}")
    return named


def news_mask_from_env(env: Any) -> list[bool]:
    """Per-bar entry block mask of a Python environment, for the native kernel.

    Combines the news/spike guard (``_news_spike_blocked``) with warmup entry
    blocking (``index < entry_not_before_index``) so the native gate refuses
    exactly the entries the Python environment refuses.

    Args:
        env: Live environment whose news guard and warmup cutoff are read.

    Returns:
        One flag per bar; true blocks an entry at that bar.
    """
    count = int(env._n_bars)
    not_before = max(0, int(getattr(env, "entry_not_before_index", 0) or 0))
    return [index < not_before or bool(env._news_spike_blocked(index)) for index in range(count)]
