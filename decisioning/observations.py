"""Versioned account-state observation contracts.

Observation meaning is part of a policy's input schema. In particular, equal
vector widths do not establish that two checkpoints use the same coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from decisioning.observation_state import ENTRY_STATES, entry_state_one_hot


def pad_observation_window(
    seq: np.ndarray[Any, Any],
    window: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Left-pad a sequence window and mark which rows contain real events.

    Only the last ``window`` rows are kept, so the output never contains
    rows later than the newest input row. Padding rows are zero.

    Args:
        seq: Event rows in time order, shape ``(n,)`` or ``(n, width)``.
        window: Output length; must be a positive integer.

    Returns:
        ``(values, mask)``: ``values`` has shape ``(window, width)`` (width 1
        for 1-D input) in float32, left-padded with zeros; ``mask`` has shape
        ``(window,)`` with 1.0 for real rows and 0.0 for padding.

    Raises:
        ValueError: If ``window`` is not a positive integer or ``seq`` is not
            1-D or 2-D.
    """
    values = np.asarray(seq, dtype=np.float32)
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool) or window <= 0:
        raise ValueError("observation window must be a positive integer")
    if values.ndim == 1:
        width = 1
        values = values.reshape(-1, 1)
    elif values.ndim == 2:
        width = int(values.shape[1])
    else:
        raise ValueError(f"observation sequence must be 1D or 2D, got {values.ndim}D")
    n_real = int(values.shape[0])
    if n_real >= window:
        return values[-window:], np.ones(window, dtype=np.float32)
    mask = np.zeros(window, dtype=np.float32)
    if n_real == 0:
        return np.zeros((window, width), dtype=np.float32), mask
    padded = np.zeros((window, width), dtype=np.float32)
    padded[window - n_real :] = values
    mask[window - n_real :] = 1.0
    return padded, mask


def normalized_account_vector(
    *,
    equity: float,
    initial_balance: float,
    pos_dir: float,
    open_pnl: float,
    dist_to_sl: float,
    trailing_dd: float,
    close: float,
    entry_state: str | None = None,
) -> np.ndarray[Any, Any]:
    """Build the legacy normalized account input coordinates.

    All inputs are the account and market values at the decision bar. A
    non-positive ``initial_balance``, ``equity`` or ``close`` zeroes the
    coordinate that divides by it.

    Args:
        equity: Current account equity in account currency.
        initial_balance: Starting balance in account currency.
        pos_dir: Position direction: 1 long, -1 short, 0 flat.
        open_pnl: Unrealised P&L in account currency.
        dist_to_sl: Entry-to-stop distance in price units.
        trailing_dd: Trailing drawdown fraction, passed through.
        close: Current close price.
        entry_state: Optional entry lifecycle state appended as a one-hot tail.

    Returns:
        Float32 vector ``[log(equity / initial), pos_dir, open_pnl / initial,
        open_pnl / equity * 100, dist_to_sl / close, trailing_dd]`` with the
        entry-state one-hot appended when given.

    Raises:
        ValueError: If an input is non-finite, ``equity`` is not positive
            while ``initial_balance`` is, ``entry_state`` is unknown, or an
            output coordinate is non-finite.
    """
    scalar_inputs = {
        "equity": equity,
        "initial_balance": initial_balance,
        "pos_dir": pos_dir,
        "open_pnl": open_pnl,
        "dist_to_sl": dist_to_sl,
        "trailing_dd": trailing_dd,
        "close": close,
    }
    for name, value in scalar_inputs.items():
        if not np.isfinite(float(value)):
            raise ValueError(f"account-state-v1 input {name} must be finite")
    if initial_balance > 0.0 and equity <= 0.0:
        raise ValueError(
            "account-state-v1 equity must be positive when initial_balance is positive"
        )

    norm_equity = float(np.log(equity / initial_balance)) if initial_balance > 0 else 0.0
    norm_pnl = open_pnl / initial_balance if initial_balance > 0 else 0.0
    unrealised_r = (open_pnl / equity * 100.0) if equity > 0 else 0.0
    norm_dist = dist_to_sl / close if close > 0 else 0.0
    values = [norm_equity, pos_dir, norm_pnl, unrealised_r, norm_dist, float(trailing_dd)]
    if entry_state is not None:
        values.extend(entry_state_one_hot(entry_state))
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("account-state-v1 output coordinates must be finite")
    return result


OBSERVATION_SCHEMA_V1 = "account-state-v1"
OBSERVATION_SCHEMA_V2 = "account-state-v2"
OBSERVATION_SCHEMA_REPEATED_PAYOUT = "account-state-repeated-payout"
_LEGACY_REPEATED_PAYOUT_SCHEMA_ID = "account-state-v3-repeated-payout"

V1_COORDINATES = (
    "log_equity_over_initial",
    "position_direction",
    "open_pnl_over_initial",
    "unrealized_r_legacy",
    "initial_stop_width_over_price",
    "trailing_drawdown_pct",
)

V2_COORDINATES = (
    "log_equity_over_initial",
    "position_direction",
    "open_pnl_over_initial",
    "unrealized_r",
    "trailing_drawdown_over_limit",
    "daily_loss_over_limit",
    "remaining_daily_loss_budget_over_limit",
    "loss_from_initial_over_limit",
    "remaining_max_loss_budget_over_limit",
    "planned_risk_over_limit",
    "initial_stop_distance_over_price",
    "active_sl_headroom_over_initial_risk",
    "remaining_size_fraction",
    "position_age_over_scale",
    "tp1_hit",
    "tp2_hit",
    "tp3_hit",
    "distance_to_tp1_over_initial_risk",
    "distance_to_tp2_over_initial_risk",
    "distance_to_tp3_over_initial_risk",
    "sl_mode_fixed",
    "sl_mode_breakeven",
    "sl_mode_trailing",
    "tp_mode_fixed",
    "tp_mode_breakeven",
    "tp_mode_trailing",
    "exit_mode_structural",
    "exit_mode_ema",
)


@dataclass(frozen=True)
class ObservationSchema:
    """Explicit coordinate names and version for the account branch.

    Attributes:
        version: Observation schema version.
        coordinates: Coordinate names in vector order.
        entry_state_visibility: Whether the entry-state one-hot tail is included.
    """

    version: str
    coordinates: tuple[str, ...]
    entry_state_visibility: bool = False

    @property
    def width(self) -> int:
        """Return the total number of flattened observation coordinates.

        Returns:
            ``len(coordinates)``.
        """
        return len(self.coordinates)

    def to_dict(self) -> dict[str, Any]:
        """Return the ordered observation contract as JSON-compatible data.

        Returns:
            Mapping with the version, width, ordered coordinate names, and
            ``entry_state_visibility``.
        """
        return {
            "version": self.version,
            "observation_width": self.width,
            "observation_coordinates": list(self.coordinates),
            "entry_state_visibility": self.entry_state_visibility,
        }


def build_observation_schema(
    version: str = OBSERVATION_SCHEMA_V1,
    *,
    entry_state_visibility: bool = False,
    entry_budget_visibility: bool = False,
) -> ObservationSchema:
    """Return a named schema; never infer semantics from a vector width.

    Args:
        version: ``account-state-v1``, ``account-state-v2``, or the
            repeated-payout identifier (which shares the v2 coordinates).
        entry_state_visibility: Whether to append the four entry-state one-hot coordinates.
        entry_budget_visibility: Whether to add session entries left and cooldown left.

    Returns:
        Schema whose coordinates are the version's base coordinates, then the
        optional budget coordinates, then the optional entry-state tail.

    Raises:
        ValueError: If ``version`` is unknown.
    """
    coordinates: tuple[str, ...]
    if version == OBSERVATION_SCHEMA_V1:
        coordinates = V1_COORDINATES
    elif version in (OBSERVATION_SCHEMA_V2, OBSERVATION_SCHEMA_REPEATED_PAYOUT):
        coordinates = V2_COORDINATES
    else:
        raise ValueError(f"unknown observation schema version: {version!r}")
    # Entry state stays last: the step-end code rewrites it as the vector tail.
    if entry_budget_visibility:
        coordinates = (*coordinates, "entry_trades_left_fraction", "entry_cooldown_left_fraction")
    if entry_state_visibility:
        coordinates = (*coordinates, *(f"entry_state_{name.lower()}" for name in ENTRY_STATES))
    return ObservationSchema(version, coordinates, entry_state_visibility)


def _canonicalize_saved_observation_schema_id(schema_id: str) -> str:
    """Map the historical checkpoint identifier to its current domain name.

    This mapping is limited to persisted metadata. New configs and runtime
    schemas must use the current identifier directly.

    Args:
        schema_id: Identifier read from persisted observation metadata.

    Returns:
        Current observation schema identifier.
    """
    if schema_id == _LEGACY_REPEATED_PAYOUT_SCHEMA_ID:
        return OBSERVATION_SCHEMA_REPEATED_PAYOUT
    return schema_id


def requires_normalized_account_observation(version: str) -> bool:
    """Whether an account observation schema requires normalized account values.

    Args:
        version: Observation schema version to inspect.

    Returns:
        Whether the schema requires normalized account values.
    """
    return version in (OBSERVATION_SCHEMA_V2, OBSERVATION_SCHEMA_REPEATED_PAYOUT)


def validate_observation_schema(
    actual: dict[str, Any] | None,
    expected: ObservationSchema,
    *,
    allow_legacy_v1: bool = False,
) -> None:
    """Validate saved observation semantics before checkpoint evaluation/resume.

    Args:
        actual: Saved schema metadata (version, width, coordinates,
            entry-state visibility), or ``None`` when the checkpoint has none.
        expected: Schema requested for the current environment.
        allow_legacy_v1: Whether a checkpoint without metadata is accepted
            when the expected version is ``account-state-v1``.

    Raises:
        ValueError: If metadata is missing (and not allowed) or the saved
            schema differs from ``expected``. The legacy repeated-payout
            identifier is canonicalized before comparing.
    """
    if actual is None:
        if expected.version == OBSERVATION_SCHEMA_V1 and allow_legacy_v1:
            return
        raise ValueError(
            "checkpoint has no observation schema metadata; explicit schema metadata is "
            f"required for {expected.version}"
        )
    saved = {
        "version": _canonicalize_saved_observation_schema_id(str(actual.get("version"))),
        "observation_width": actual.get("observation_width"),
        "observation_coordinates": actual.get("observation_coordinates"),
        "entry_state_visibility": actual.get("entry_state_visibility"),
    }
    if saved != expected.to_dict():
        raise ValueError(
            "checkpoint observation schema differs from requested environment schema: "
            f"saved={saved!r}, requested={expected.to_dict()!r}"
        )


def _ratio(numerator: float, denominator: float) -> float:
    """Divide, returning 0.0 when the denominator is not positive.

    Args:
        numerator: Dividend.
        denominator: Divisor; zero or negative gives 0.0.

    Returns:
        ``numerator / denominator`` or 0.0.
    """
    return float(numerator / denominator) if denominator > 0.0 else 0.0


def account_state_v2(
    *,
    equity: float,
    initial_balance: float,
    position_direction: float,
    open_pnl: float,
    planned_risk_usd: float = 0.0,
    trailing_drawdown_pct: float = 0.0,
    trailing_drawdown_limit: float = 0.0,
    daily_loss: float = 0.0,
    daily_loss_limit: float = 0.0,
    loss_from_initial: float = 0.0,
    max_loss_limit: float = 0.0,
    risk_per_trade_limit: float = 0.0,
    current_price: float = 0.0,
    entry_price: float = 0.0,
    initial_sl_price: float | None = None,
    active_sl_price: float | None = None,
    remaining_size: float = 0.0,
    initial_size: float = 0.0,
    position_age_bars: float = 0.0,
    position_age_scale_bars: float = 60.0,
    tp_hit_mask: int = 0,
    tp_prices: tuple[float | None, float | None, float | None] = (None, None, None),
    sl_mode: str = "fixed",
    tp_mode: str = "fixed",
    exit_mode: str = "structural",
    entry_state: str | None = None,
) -> np.ndarray[Any, Any]:
    """Build normalized v2 state without changing account or risk semantics.

    The caller supplies the policy-canonical ``daily_loss`` value. The current
    account policy uses session-equity loss, including open PnL; the
    repeated-payout schema retains this coordinate layout while identifying its
    account-policy semantics explicitly.
    ``active_sl_headroom_over_initial_risk`` is positive when the current price
    is on the safe side of the active stop.

    Position-dependent coordinates are zero while flat. Each ratio is 0.0
    when its denominator is not positive. All inputs describe the account and
    position at the decision bar.

    Args:
        equity: Current account equity in account currency.
        initial_balance: Starting balance in account currency.
        position_direction: Position side: -1, 0, or 1.
        open_pnl: Unrealised P&L in account currency.
        planned_risk_usd: Dollar risk planned at the structural stop.
        trailing_drawdown_pct: Current trailing drawdown fraction.
        trailing_drawdown_limit: Trailing drawdown limit in the same units.
        daily_loss: Policy-canonical daily loss in account currency.
        daily_loss_limit: Daily loss limit in account currency.
        loss_from_initial: Current loss from the initial balance.
        max_loss_limit: Maximum-loss limit in account currency.
        risk_per_trade_limit: Per-trade risk limit in account currency.
        current_price: Current price, also the denominator of the stop-width ratio.
        entry_price: Position entry price.
        initial_sl_price: Stop price at entry, or ``None``; defines initial risk.
        active_sl_price: Current stop price, or ``None``.
        remaining_size: Open size in lots.
        initial_size: Size at entry in lots.
        position_age_bars: Bars since entry; non-negative.
        position_age_scale_bars: Positive scale that normalizes the age.
        tp_hit_mask: Integer bitmask of hit targets (bits 0 to 2).
        tp_prices: Three target prices, ``None`` for an inactive slot.
        sl_mode: ``fixed``, ``breakeven`` or ``trailing``.
        tp_mode: ``fixed``, ``breakeven`` or ``trailing``.
        exit_mode: ``structural`` or ``ema_21``.
        entry_state: Optional entry lifecycle state appended as a one-hot tail.

    Returns:
        Float32 vector in ``V2_COORDINATES`` order, with the entry-state
        one-hot appended when given.

    Raises:
        ValueError: If a numeric input is non-finite, ``tp_prices`` does not
            have three entries, ``position_direction`` is not -1, 0 or 1, the
            age scale is not positive, the age or a size is negative,
            ``tp_hit_mask`` is not an integer within three bits, a mode is
            unsupported, or the result is non-finite.
    """
    if not math.isfinite(float(equity)):
        raise ValueError("account-state-v2 input equity must be finite")
    if not math.isfinite(float(initial_balance)):
        raise ValueError("account-state-v2 input initial_balance must be finite")
    if not math.isfinite(float(position_direction)):
        raise ValueError("account-state-v2 input position_direction must be finite")
    if not math.isfinite(float(open_pnl)):
        raise ValueError("account-state-v2 input open_pnl must be finite")
    if not math.isfinite(float(planned_risk_usd)):
        raise ValueError("account-state-v2 input planned_risk_usd must be finite")
    if not math.isfinite(float(trailing_drawdown_pct)):
        raise ValueError("account-state-v2 input trailing_drawdown_pct must be finite")
    if not math.isfinite(float(trailing_drawdown_limit)):
        raise ValueError("account-state-v2 input trailing_drawdown_limit must be finite")
    if not math.isfinite(float(daily_loss)):
        raise ValueError("account-state-v2 input daily_loss must be finite")
    if not math.isfinite(float(daily_loss_limit)):
        raise ValueError("account-state-v2 input daily_loss_limit must be finite")
    if not math.isfinite(float(loss_from_initial)):
        raise ValueError("account-state-v2 input loss_from_initial must be finite")
    if not math.isfinite(float(max_loss_limit)):
        raise ValueError("account-state-v2 input max_loss_limit must be finite")
    if not math.isfinite(float(risk_per_trade_limit)):
        raise ValueError("account-state-v2 input risk_per_trade_limit must be finite")
    if not math.isfinite(float(current_price)):
        raise ValueError("account-state-v2 input current_price must be finite")
    if not math.isfinite(float(entry_price)):
        raise ValueError("account-state-v2 input entry_price must be finite")
    if not math.isfinite(float(remaining_size)):
        raise ValueError("account-state-v2 input remaining_size must be finite")
    if not math.isfinite(float(initial_size)):
        raise ValueError("account-state-v2 input initial_size must be finite")
    if not math.isfinite(float(position_age_bars)):
        raise ValueError("account-state-v2 input position_age_bars must be finite")
    if not math.isfinite(float(position_age_scale_bars)):
        raise ValueError("account-state-v2 input position_age_scale_bars must be finite")
    if initial_sl_price is not None and not math.isfinite(float(initial_sl_price)):
        raise ValueError("account-state-v2 input initial_sl_price must be finite")
    if active_sl_price is not None and not math.isfinite(float(active_sl_price)):
        raise ValueError("account-state-v2 input active_sl_price must be finite")
    if len(tp_prices) != 3:
        raise ValueError("account-state-v2 requires exactly three take-profit prices")
    tp0, tp1, tp2 = tp_prices
    if (
        (tp0 is not None and not math.isfinite(float(tp0)))
        or (tp1 is not None and not math.isfinite(float(tp1)))
        or (tp2 is not None and not math.isfinite(float(tp2)))
    ):
        raise ValueError("account-state-v2 input tp_prices must be finite when provided")
    if float(position_direction) not in (-1.0, 0.0, 1.0):
        raise ValueError("account-state-v2 position_direction must be -1, 0, or 1")
    if float(position_age_scale_bars) <= 0.0:
        raise ValueError("account-state-v2 position_age_scale_bars must be positive")
    if float(position_age_bars) < 0.0:
        raise ValueError("account-state-v2 position_age_bars must be non-negative")
    if float(remaining_size) < 0.0 or float(initial_size) < 0.0:
        raise ValueError("account-state-v2 position sizes must be non-negative")
    if not isinstance(tp_hit_mask, (int, np.integer)) or isinstance(tp_hit_mask, bool):
        raise ValueError("account-state-v2 tp_hit_mask must be an integer bitmask")
    if tp_hit_mask < 0 or tp_hit_mask > 0b111:
        raise ValueError("account-state-v2 tp_hit_mask must contain only three target bits")
    if sl_mode not in {"fixed", "breakeven", "trailing"}:
        raise ValueError(f"unsupported account-state-v2 sl_mode: {sl_mode!r}")
    if tp_mode not in {"fixed", "breakeven", "trailing"}:
        raise ValueError(f"unsupported account-state-v2 tp_mode: {tp_mode!r}")
    if exit_mode not in {"structural", "ema_21"}:
        raise ValueError(f"unsupported account-state-v2 exit_mode: {exit_mode!r}")

    has_position = float(position_direction) != 0.0
    initial_risk = (
        abs(float(entry_price) - float(initial_sl_price))
        if has_position and initial_sl_price is not None
        else 0.0
    )
    stop_width = (
        abs(float(entry_price) - float(initial_sl_price))
        if has_position and initial_sl_price is not None
        else 0.0
    )
    active_headroom = (
        float(position_direction) * (float(current_price) - float(active_sl_price))
        if has_position and active_sl_price is not None
        else 0.0
    )
    target_distances = [
        float(position_direction) * (float(target) - float(current_price))
        if has_position and target is not None
        else 0.0
        for target in tp_prices
    ]
    daily_ratio = _ratio(float(daily_loss), float(daily_loss_limit))
    max_loss_ratio = _ratio(float(loss_from_initial), float(max_loss_limit))
    sl_modes = (
        tuple(float(sl_mode == mode) for mode in ("fixed", "breakeven", "trailing"))
        if has_position
        else (0.0, 0.0, 0.0)
    )
    tp_modes = (
        tuple(float(tp_mode == mode) for mode in ("fixed", "breakeven", "trailing"))
        if has_position
        else (0.0, 0.0, 0.0)
    )
    exit_modes = (
        (float(exit_mode == "structural"), float(exit_mode == "ema_21"))
        if has_position
        else (0.0, 0.0)
    )
    values = [
        float(np.log(equity / initial_balance)) if initial_balance > 0.0 and equity > 0.0 else 0.0,
        float(position_direction),
        _ratio(float(open_pnl), float(initial_balance)),
        _ratio(float(open_pnl), float(planned_risk_usd)) if has_position else 0.0,
        _ratio(float(trailing_drawdown_pct), float(trailing_drawdown_limit)),
        daily_ratio,
        1.0 - daily_ratio if daily_loss_limit > 0.0 else 0.0,
        max_loss_ratio,
        1.0 - max_loss_ratio if max_loss_limit > 0.0 else 0.0,
        _ratio(float(planned_risk_usd), float(risk_per_trade_limit)) if has_position else 0.0,
        _ratio(stop_width, float(current_price)),
        _ratio(active_headroom, initial_risk),
        _ratio(float(remaining_size), float(initial_size)) if has_position else 0.0,
        _ratio(float(position_age_bars), float(position_age_scale_bars)) if has_position else 0.0,
        *(
            float(bool(int(tp_hit_mask) & (1 << index))) if has_position else 0.0
            for index in range(3)
        ),
        *(_ratio(distance, initial_risk) for distance in target_distances),
        *sl_modes,
        *tp_modes,
        *exit_modes,
    ]
    if entry_state is not None:
        values.extend(entry_state_one_hot(entry_state))
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("account-state-v2 produced a non-finite observation")
    return result
