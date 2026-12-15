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
from typing import Any

import numpy as np
import pandas as pd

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
    records: list[dict[str, Any]] = []
    for row in bars.to_dict("records"):
        records.append(
            {
                "time_ns": int(row["time_ns"]),
                "close_time_ns": int(row["close_time_ns"]),
                "open": _to_ticks(float(row["open"]), tick_size_price, "open"),
                "high": _to_ticks(float(row["high"]), tick_size_price, "high"),
                "low": _to_ticks(float(row["low"]), tick_size_price, "low"),
                "close": _to_ticks(float(row["close"]), tick_size_price, "close"),
                "spread_ticks": int(row["spread_ticks"]),
            }
        )
    return records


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
    return [[float(v) for v in row] for row in values]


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
_SUPPORTED_REWARDS_NATIVE = ("dsr", "pnl", "equity_log_growth", "equity_delta_r")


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
    if bool(getattr(env, "use_sweep_reward", False)):
        names.append(SWEEP_REWARD)
    # The repeated-payout budget is ported for the fixed and dynamic modes; the dollar band is not (the builder refuses it).
    if (
        bool(getattr(env, "repeated_payout_policy", False))
        and str(getattr(env, "risk_mode", "")) == "dollar_band"
    ):
        names.append(REPEATED_PAYOUT)
    # The kernel always starts at the first bar; a random-session reset is not ported.
    reset_start_mode = str(getattr(env, "reset_start_mode", "first_bar"))
    if reset_start_mode != "first_bar":
        names.append(f"reset_start_mode_{reset_start_mode}")
    if bool(getattr(env, "trade_pattern_filter", False)):
        names.append(TRADE_PATTERN_FILTER)
    guardrails = getattr(env, "guardrails", None)
    if float(getattr(guardrails, "max_room_risk_frac", 0.0) or 0.0) > 0.0:
        names.append(MAX_ROOM_RISK_FRAC)
    reward_mode = str(getattr(env, "reward_mode", "dsr"))
    if reward_mode not in _SUPPORTED_REWARDS_NATIVE + ("survival", "rr"):
        names.append(f"reward_{reward_mode}")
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
    if observation_schema_version not in ported_schemas or entry_state_observation:
        named.append(ACCOUNT_SCHEMA)
    if value("env.use_sweep_reward", "false") == "true":
        named.append(SWEEP_REWARD)
    reward_mode = str(overrides.get("env.reward_mode", "dsr"))
    if reward_mode not in _SUPPORTED_REWARDS_NATIVE + ("survival", "rr"):
        named.append(f"reward_{reward_mode}")
    return named


def news_mask_from_env(env: Any) -> list[bool]:
    """Per-bar news and spike guard mask of a Python environment, for the native kernel.

    Each flag is the reference query ``_news_spike_blocked`` at that bar, so the native gate refuses exactly the
    entries the Python environment refuses. Without a news guard every flag is false.

    Args:
        env: Live environment whose news guard is read.

    Returns:
        One flag per bar; true blocks an entry at that bar.
    """
    count = int(env._n_bars)
    return [bool(env._news_spike_blocked(index)) for index in range(count)]
