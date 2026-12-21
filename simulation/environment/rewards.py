"""Differential Sharpe Ratio (DSR) and PnL rewards.

Reference: Moody & Saffell (2001) "Learning to trade via direct reinforcement".
Reward = dS_t / dF_t · ΔF_t  (first-order approximation)

We also add:
- Soft penalty for FTMO daily-loss proximity
- Soft penalty for year max-loss proximity (loss_from_initial)
- Cost term (already captured in PnL but can be explicit)
- Hard breach → terminal negative reward
"""

from __future__ import annotations

import numpy as np

REWARD_PART_KEYS: tuple[str, ...] = (
    "pnl",
    "dsr",
    "soft_daily",
    "soft_year",
    "soft_trailing",
    "strategy",
    "breach",
    "sweep",
    "peak_dd",
    "peak_eod_dd",
    "daily_room",
    "max_loss_room",
    "entry_friction",
    "realized_r",
    "equity_growth",
    "survival",
)


def empty_reward_parts() -> dict[str, float]:
    """Zero split of one step reward. The keys sum to the returned reward.

    Returns:
        Every reward component key mapped to ``0.0``.
    """
    return {key: 0.0 for key in REWARD_PART_KEYS}


class SurvivalReward:
    """Reward complete breach-free paths and make a hard breach infeasible.

    Intermediate transitions carry no portfolio objective. The environment
    supplies the path outcome at its terminal boundary: a hard breach is -1,
    a complete breach-free split is +1, and all other transitions are 0.
    """

    def __init__(self) -> None:
        """Initialize empty per-component reward attribution."""
        self.last_parts: dict[str, float] = empty_reward_parts()

    def reset(self) -> None:
        """Clear the component breakdown for the next episode."""
        self.last_parts = empty_reward_parts()

    def __call__(self, *, breached: bool, completed_data_split: bool) -> float:
        """Score one path transition using account outcome, never profit.

        Args:
            breached: Whether the account breached a hard risk limit.
            completed_data_split: Whether the path completed the full data split.

        Returns:
            Survival reward: negative on breach, positive on full completion, otherwise zero.
        """
        reward = -1.0 if breached else 1.0 if completed_data_split else 0.0
        self.last_parts = fit_reward_parts({"survival": reward}, reward, reward)
        return reward


def fit_reward_parts(parts: dict[str, float], raw: float, clipped: float) -> dict[str, float]:
    """Scale a split so it sums to the clipped reward the agent receives.

    Args:
        parts: Reward components by name.
        raw: Sum of the components before clipping.
        clipped: Reward after clipping.

    Returns:
        The components on the full key set, multiplied by clipped / raw when clipping changed the reward.
    """
    out = empty_reward_parts()
    out.update({key: float(value) for key, value in parts.items()})
    if raw != 0.0 and clipped != raw:
        scale = clipped / raw
        out = {key: float(value) * scale for key, value in out.items()}
    return out


def _soft_band_penalty(
    value: float,
    soft: float | None,
    hard: float,
    *,
    weight: float = 0.5,
) -> float:
    """Return a linear penalty that rises from 0 at the soft limit to weight at the hard limit.

    Args:
        value: Current measured value.
        soft: Start of the ramp; the penalty is zero when unset or not positive.
        hard: End of the ramp.
        weight: Penalty at or above the hard limit.

    Returns:
        Penalty in [0, weight]; zero at or below the soft limit.
    """
    soft_v = float(soft) if soft is not None and soft > 0.0 else 0.0
    if soft_v <= 0.0 or hard <= soft_v or value <= soft_v:
        return 0.0
    excess = (value - soft_v) / (hard - soft_v + 1e-9)
    return weight * float(np.clip(excess, 0.0, 1.0))


def _fresh_band_state() -> dict[str, bool]:
    """Return the per-episode record of which soft bands are currently entered.

    Returns:
        Dict with soft_daily, soft_year and soft_trailing all False.
    """
    return {"soft_daily": False, "soft_year": False, "soft_trailing": False}


def _charge_band_once(
    state: dict[str, bool],
    key: str,
    value: float,
    soft: float | None,
    hard: float,
    *,
    weight: float = 0.5,
) -> float:
    """Penalise the bar that enters a soft band. Later bars inside it pay nothing.

    Args:
        state: Band-entered flags, updated in place.
        key: Band name in state.
        value: Current measured value.
        soft: Start of the ramp.
        hard: End of the ramp.
        weight: Penalty at or above the hard limit.

    Returns:
        Negative penalty on the entering bar; zero otherwise.
    """
    penalty = _soft_band_penalty(value, soft, hard, weight=weight)
    inside = penalty > 0.0
    entered = inside and not state[key]
    state[key] = inside
    return -penalty if entered else 0.0


class DSRReward:
    """Online differential Sharpe reward with FTMO soft penalties."""

    def __init__(self, eta: float = 0.01, *, breach_penalty: float = -1.0) -> None:
        """Initialize the differential-Sharpe reward.

        Args:
            eta: Adaptation rate of the running return moments.
            breach_penalty: Reward returned on a hard breach.
        """
        self.eta = eta
        self.breach_penalty = float(breach_penalty)
        self._A: float = 0.0
        self._B: float = 0.0
        self._band_inside = _fresh_band_state()
        self.last_parts: dict[str, float] = empty_reward_parts()

    def reset(self) -> None:
        """Clear the DSR moving moments and once-per-band penalty state."""
        self._A = 0.0
        self._B = 0.0
        self._band_inside = _fresh_band_state()

    def __call__(
        self,
        step_pnl: float,
        *,
        daily_loss: float = 0.0,
        daily_loss_limit: float = 5_000.0,
        soft_daily_loss_limit: float | None = 5_000.0,
        loss_from_initial: float = 0.0,
        soft_max_loss_limit: float | None = 10_000.0,
        max_loss_limit: float = 10_000.0,
        trailing_dd: float = 0.0,
        soft_trailing_dd_limit: float | None = 0.0,
        trailing_dd_limit: float = 0.0,
        initial_balance: float = 100_000.0,
        breach: bool = False,
        realized_close_pnl: float | None = None,  # noqa: ARG002
        realized_r: float | None = None,  # noqa: ARG002
        equity: float | None = None,  # noqa: ARG002
    ) -> float:
        """Compute the differential Sharpe reward for one step plus soft-band penalties.

        The step return is step_pnl / initial_balance. Running first and second moments are
        updated with eta and the DSR is zero while the variance estimate is at or below 1e-10.
        Each soft band is charged once, on the bar that enters it. The sum is clipped to
        [-10, 10]; a breach returns breach_penalty unclipped.

        Args:
            step_pnl: Equity change of this step in account currency.
            daily_loss: Current daily loss in account currency.
            daily_loss_limit: Hard daily-loss limit.
            soft_daily_loss_limit: Start of the soft daily-loss ramp; falls back to a default when unset or not positive.
            loss_from_initial: Loss from the initial balance in account currency.
            soft_max_loss_limit: Start of the total-loss ramp.
            max_loss_limit: Hard total-loss limit.
            trailing_dd: Current trailing drawdown in account currency.
            soft_trailing_dd_limit: Start of the trailing-drawdown ramp.
            trailing_dd_limit: Hard trailing-drawdown limit.
            initial_balance: Initial balance used for normalization.
            breach: Whether a hard breach occurred; returns the breach penalty.
            realized_close_pnl: Optional realized PnL metadata; not used by this reward.
            realized_r: Optional realized R-multiple metadata; not used by this reward.
            equity: Optional equity metadata; not used by this reward.

        Returns:
            The clipped reward.
        """
        if breach:
            penalty = self.breach_penalty
            self.last_parts = fit_reward_parts({"breach": penalty}, penalty, penalty)
            return penalty

        r = step_pnl / initial_balance

        A_prev = self._A
        B_prev = self._B
        self._A = A_prev + self.eta * (r - A_prev)
        self._B = B_prev + self.eta * (r**2 - B_prev)

        denom = self._B - self._A**2
        if denom <= 1e-10:
            dsr = 0.0
        else:
            dsr = (self._B * (r - A_prev) - 0.5 * self._A * (r**2 - B_prev)) / (denom**1.5)

        soft = (
            float(soft_daily_loss_limit)
            if soft_daily_loss_limit is not None and soft_daily_loss_limit > 0.0
            else 0.8 * daily_loss_limit
        )
        soft_daily = _charge_band_once(
            self._band_inside, "soft_daily", daily_loss, soft, daily_loss_limit
        )
        soft_year = _charge_band_once(
            self._band_inside, "soft_year", loss_from_initial, soft_max_loss_limit, max_loss_limit
        )
        soft_trailing = _charge_band_once(
            self._band_inside,
            "soft_trailing",
            trailing_dd,
            soft_trailing_dd_limit,
            trailing_dd_limit,
        )
        raw = dsr + soft_daily + soft_year + soft_trailing
        clipped = float(np.clip(raw, -10.0, 10.0))
        self.last_parts = fit_reward_parts(
            {
                "dsr": dsr,
                "soft_daily": soft_daily,
                "soft_year": soft_year,
                "soft_trailing": soft_trailing,
            },
            raw,
            clipped,
        )
        return clipped


class PnLReward:
    """Realized-PnL reward with soft daily-loss penalty from 1% of equity.

    Used when ``env.reward_mode`` is ``pnl``. The baseline reward mode uses
    :class:`DSRReward` unless configuration selects another reward.
    """

    def __init__(
        self,
        *,
        soft_loss_frac: float = 0.01,
        dsr_weight: float = 0.0,
        breach_penalty: float = -1.0,
        soft_band_weight: float = 0.05,
    ) -> None:
        """Initialize the realized-PnL reward.

        Args:
            soft_loss_frac: Fraction of equity used as the daily soft-band start when none is set.
            dsr_weight: Weight of an auxiliary DSR component; zero disables it.
            breach_penalty: Reward returned on a hard breach.
            soft_band_weight: Penalty weight of each soft band.
        """
        self.soft_loss_frac = soft_loss_frac
        self.dsr_weight = float(dsr_weight)
        self.breach_penalty = float(breach_penalty)
        self.soft_band_weight = float(soft_band_weight)
        self._dsr = DSRReward(breach_penalty=self.breach_penalty) if self.dsr_weight > 0 else None
        self._band_inside = _fresh_band_state()
        self.last_parts: dict[str, float] = empty_reward_parts()

    def reset(self) -> None:
        """Clear penalty-band state and reset the optional DSR component."""
        self._band_inside = _fresh_band_state()
        if self._dsr is not None:
            self._dsr.reset()

    def __call__(
        self,
        step_pnl: float,
        *,
        daily_loss: float = 0.0,
        daily_loss_limit: float = 5_000.0,
        soft_daily_loss_limit: float | None = 5_000.0,
        loss_from_initial: float = 0.0,
        soft_max_loss_limit: float | None = 10_000.0,
        max_loss_limit: float = 10_000.0,
        trailing_dd: float = 0.0,
        soft_trailing_dd_limit: float | None = 0.0,
        trailing_dd_limit: float = 0.0,
        initial_balance: float = 100_000.0,
        breach: bool = False,
        realized_close_pnl: float | None = None,
        realized_r: float | None = None,
        equity: float | None = None,
    ) -> float:
        """Compute the realized-PnL reward for one step.

        Only a bar that closes a trade carries PnL (as a fraction of the initial balance), plus
        once-per-entry soft-band penalties and an optional weighted DSR component. The sum is
        clipped to [-10, 10]; a breach returns breach_penalty unclipped.

        Args:
            step_pnl: Equity change of this step in account currency.
            daily_loss: Current daily loss in account currency.
            daily_loss_limit: Hard daily-loss limit.
            soft_daily_loss_limit: Start of the soft daily-loss ramp; falls back to a default when unset or not positive.
            loss_from_initial: Loss from the initial balance in account currency.
            soft_max_loss_limit: Start of the total-loss ramp.
            max_loss_limit: Hard total-loss limit.
            trailing_dd: Current trailing drawdown in account currency.
            soft_trailing_dd_limit: Start of the trailing-drawdown ramp.
            trailing_dd_limit: Hard trailing-drawdown limit.
            initial_balance: Initial balance used for normalization.
            breach: Whether a hard breach occurred; returns the breach penalty.
            realized_close_pnl: Realized PnL of a trade closed on this bar, if any.
            realized_r: Realized R-multiple of a trade closed on this bar, if any.
            equity: Current account equity in account currency.

        Returns:
            The clipped reward.
        """
        if breach:
            penalty = self.breach_penalty
            self.last_parts = fit_reward_parts({"breach": penalty}, penalty, penalty)
            return penalty

        parts = empty_reward_parts()
        if realized_close_pnl is not None:
            parts["pnl"] = float(realized_close_pnl) / initial_balance

        eq = float(equity) if equity is not None else initial_balance
        soft_start = (
            float(soft_daily_loss_limit)
            if soft_daily_loss_limit is not None and soft_daily_loss_limit > 0.0
            else self.soft_loss_frac * max(eq, 1.0)
        )
        parts["soft_daily"] = _charge_band_once(
            self._band_inside,
            "soft_daily",
            daily_loss,
            soft_start,
            daily_loss_limit,
            weight=self.soft_band_weight,
        )
        parts["soft_year"] = _charge_band_once(
            self._band_inside,
            "soft_year",
            loss_from_initial,
            soft_max_loss_limit,
            max_loss_limit,
            weight=self.soft_band_weight,
        )
        parts["soft_trailing"] = _charge_band_once(
            self._band_inside,
            "soft_trailing",
            trailing_dd,
            soft_trailing_dd_limit,
            trailing_dd_limit,
            weight=self.soft_band_weight,
        )

        if self._dsr is not None:
            self._dsr(
                step_pnl,
                daily_loss=daily_loss,
                daily_loss_limit=daily_loss_limit,
                soft_daily_loss_limit=soft_daily_loss_limit,
                loss_from_initial=loss_from_initial,
                soft_max_loss_limit=soft_max_loss_limit,
                max_loss_limit=max_loss_limit,
                trailing_dd=trailing_dd,
                soft_trailing_dd_limit=soft_trailing_dd_limit,
                trailing_dd_limit=trailing_dd_limit,
                initial_balance=initial_balance,
                breach=False,
            )
            for key, value in self._dsr.last_parts.items():
                parts[key] = parts.get(key, 0.0) + self.dsr_weight * float(value)

        raw = float(sum(parts.values()))
        clipped = float(np.clip(raw, -10.0, 10.0))
        self.last_parts = fit_reward_parts(parts, raw, clipped)
        return clipped


class RMultipleReward:
    """Reward on realized R-multiples: maximise cumulative R, not Sharpe.

    ``reward_mode: rr``. Each closed trade contributes its realized R, so the
    agent is scored on the sum of R rather than on a risk-adjusted return or a
    dollar P&L that is silently tied to position size.

    This only means anything when sizing is fixed. Under fractional compounding
    the same edge produces different dollar P&L as equity drifts, and the reward
    would partly reward position size rather than decisions. With
    ``env.fixed_risk_usd`` set, 1R is a known dollar amount, so cumulative R is
    a clean, comparable objective.

    A losing trade costs -1R by construction, so the agent is pushed toward a
    positive hit rate rather than toward large positions.
    """

    def __init__(self, *, breach_penalty: float = -1.0, soft_band_weight: float = 0.05) -> None:
        """Initialize the realized R-multiple reward.

        Args:
            breach_penalty: Reward returned on a hard breach.
            soft_band_weight: Penalty weight of each soft band.
        """
        self.breach_penalty = float(breach_penalty)
        self.soft_band_weight = float(soft_band_weight)
        self._band_inside = _fresh_band_state()
        self.cumulative_r = 0.0
        self.last_parts: dict[str, float] = empty_reward_parts()

    def reset(self) -> None:
        """Clear penalty-band state and the accumulated realized R multiple."""
        self._band_inside = _fresh_band_state()
        self.cumulative_r = 0.0

    def __call__(
        self,
        step_pnl: float,
        *,
        daily_loss: float = 0.0,
        daily_loss_limit: float = 5_000.0,
        soft_daily_loss_limit: float | None = 5_000.0,
        loss_from_initial: float = 0.0,
        soft_max_loss_limit: float | None = 10_000.0,
        max_loss_limit: float = 10_000.0,
        trailing_dd: float = 0.0,
        soft_trailing_dd_limit: float | None = 0.0,
        trailing_dd_limit: float = 0.0,
        initial_balance: float = 100_000.0,
        breach: bool = False,
        realized_close_pnl: float | None = None,
        realized_r: float | None = None,
        equity: float | None = None,
    ) -> float:
        """Compute the realized R-multiple reward for one step.

        Only the bar that closes a trade carries its realized R; holding bars score 0, so the agent
        is never paid for sitting still. Once-per-entry soft-band penalties are added and the sum is
        clipped to [-10, 10]; a breach returns breach_penalty unclipped.

        Args:
            step_pnl: Equity change of this step in account currency.
            daily_loss: Current daily loss in account currency.
            daily_loss_limit: Hard daily-loss limit.
            soft_daily_loss_limit: Start of the soft daily-loss ramp; falls back to a default when unset or not positive.
            loss_from_initial: Loss from the initial balance in account currency.
            soft_max_loss_limit: Start of the total-loss ramp.
            max_loss_limit: Hard total-loss limit.
            trailing_dd: Current trailing drawdown in account currency.
            soft_trailing_dd_limit: Start of the trailing-drawdown ramp.
            trailing_dd_limit: Hard trailing-drawdown limit.
            initial_balance: Initial balance used for normalization.
            breach: Whether a hard breach occurred; returns the breach penalty.
            realized_close_pnl: Realized PnL of a trade closed on this bar, if any.
            realized_r: Realized R-multiple of a trade closed on this bar, if any.
            equity: Current account equity in account currency.

        Returns:
            The clipped reward.
        """
        if breach:
            penalty = self.breach_penalty
            self.last_parts = fit_reward_parts({"breach": penalty}, penalty, penalty)
            return penalty

        parts = empty_reward_parts()
        # Only the close bar carries the trade's realized R; holding bars score 0,
        # so the agent is never paid for sitting still.
        if realized_r is not None and np.isfinite(realized_r):
            parts["pnl"] = float(realized_r)
            self.cumulative_r += float(realized_r)

        eq = float(equity) if equity is not None else initial_balance
        soft_start = (
            float(soft_daily_loss_limit)
            if soft_daily_loss_limit is not None and soft_daily_loss_limit > 0.0
            else 0.01 * max(eq, 1.0)
        )
        parts["soft_daily"] = _charge_band_once(
            self._band_inside,
            "soft_daily",
            daily_loss,
            soft_start,
            daily_loss_limit,
            weight=self.soft_band_weight,
        )
        parts["soft_year"] = _charge_band_once(
            self._band_inside,
            "soft_year",
            loss_from_initial,
            soft_max_loss_limit,
            max_loss_limit,
            weight=self.soft_band_weight,
        )
        parts["soft_trailing"] = _charge_band_once(
            self._band_inside,
            "soft_trailing",
            trailing_dd,
            soft_trailing_dd_limit,
            trailing_dd_limit,
            weight=self.soft_band_weight,
        )

        raw = float(sum(parts.values()))
        clipped = float(np.clip(raw, -10.0, 10.0))
        self.last_parts = fit_reward_parts(parts, raw, clipped)
        return clipped


class EquityDeltaReward:
    """Dense incremental R reward using mark-to-market equity changes."""

    def __init__(self, fixed_risk_usd: float, *, breach_penalty: float = -10.0) -> None:
        """Initialize the fixed-risk equity-change reward.

        Args:
            fixed_risk_usd: Dollar amount that defines 1R; must be finite and positive.
            breach_penalty: Reward returned on a hard breach.

        Raises:
            ValueError: If fixed_risk_usd is not finite and positive.
        """
        if not np.isfinite(fixed_risk_usd) or fixed_risk_usd <= 0.0:
            raise ValueError("equity_delta_r requires fixed_risk_usd > 0")
        self.fixed_risk_usd = float(fixed_risk_usd)
        self.breach_penalty = float(breach_penalty)
        self.last_parts: dict[str, float] = empty_reward_parts()

    def reset(self) -> None:
        """Clear the component breakdown for the next episode."""
        self.last_parts = empty_reward_parts()

    def __call__(self, step_pnl: float, *, breach: bool = False, **_: object) -> float:
        """Return the step equity change in units of the fixed risk.

        Args:
            step_pnl: Equity change of this step in account currency.
            breach: Whether a hard breach occurred; returns the breach penalty.
            **_: Unused shared-interface fields.

        Returns:
            step_pnl / fixed_risk_usd, or the breach penalty.

        Raises:
            ValueError: If the scaled change is not finite.
        """
        if breach:
            reward = self.breach_penalty
            self.last_parts = fit_reward_parts({"breach": reward}, reward, reward)
            return reward
        raw = float(step_pnl) / self.fixed_risk_usd
        if not np.isfinite(raw):
            raise ValueError("equity_delta_r received a non-finite equity change")
        reward = raw
        self.last_parts = fit_reward_parts({"pnl": raw}, raw, reward)
        return reward


class EquityLogGrowthReward:
    """Scaled log change in after-cost account equity for one transition.

    The transition endpoints are supplied by the environment's equity ledger,
    so realized and unrealized PnL use the same valuation as the account and
    already include modeled execution costs. No cost is subtracted again here.
    """

    def __init__(self, scale: float = 100.0, *, breach_penalty: float = -10.0) -> None:
        """Initialize the log equity growth reward.

        Args:
            scale: Positive multiplier applied to log growth.
            breach_penalty: Negative reward assigned when equity is not positive.

        Raises:
            ValueError: If scale is not finite and positive, or breach_penalty is not finite and negative.
        """
        if isinstance(scale, bool) or not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("equity_log_growth scale must be finite and positive")
        if not np.isfinite(breach_penalty) or breach_penalty >= 0.0:
            raise ValueError("equity_log_growth breach_penalty must be finite and negative")
        self.scale = float(scale)
        self.breach_penalty = float(breach_penalty)
        self.last_parts: dict[str, float] = empty_reward_parts()

    def reset(self) -> None:
        """Clear the component breakdown for the next episode."""
        self.last_parts = empty_reward_parts()

    def __call__(
        self,
        step_pnl: float,  # noqa: ARG002
        *,
        previous_equity: float | None = None,
        equity: float | None = None,
        **_: object,
    ) -> float:
        """Return scaled log equity growth for one transition.

        Args:
            step_pnl: Unused; the reward is computed from the equity endpoints.
            previous_equity: Equity before the transition.
            equity: Equity after the transition.
            **_: Unused shared-interface fields.

        Returns:
            scale * (log(equity) - log(previous_equity)), or the breach penalty when equity is not positive.

        Raises:
            ValueError: If an endpoint is missing or not finite, previous_equity is not positive, or the reward is not finite.
        """
        if previous_equity is None or equity is None:
            raise ValueError("equity_log_growth requires previous_equity and equity")
        before = float(previous_equity)
        after = float(equity)
        if not np.isfinite(before) or not np.isfinite(after):
            raise ValueError("equity_log_growth requires finite equity endpoints")
        if before <= 0.0:
            raise ValueError("equity_log_growth requires positive previous_equity")
        if after <= 0.0:
            self.last_parts = fit_reward_parts(
                {"breach": self.breach_penalty}, self.breach_penalty, self.breach_penalty
            )
            return self.breach_penalty

        reward = self.scale * float(np.log(after) - np.log(before))
        if not np.isfinite(reward):
            raise ValueError("equity_log_growth produced a non-finite reward")
        self.last_parts = fit_reward_parts({"equity_growth": reward}, reward, reward)
        return reward


def _room_use_fraction(used: float, limit: float) -> float:
    """Return the fraction of a loss limit that is used, clipped to ``[0, 1]``.

    Args:
        used: Loss in account currency; gains count as zero use.
        limit: Positive loss limit in account currency.

    Returns:
        ``max(0, used) / limit`` clipped to ``[0, 1]``.
    """
    return min(1.0, max(0.0, used) / limit)


def _room_potential(use_fraction: float, start: float, end: float) -> float:
    """Return the convex room-consumption potential for a use fraction.

    The potential is not clipped at ``end``: reaching the limit is itself a
    hard breach and gaps can overshoot, so it keeps rising up to the limit.

    Args:
        use_fraction: Fraction of a loss limit that is used, in ``[0, 1]``.
        start: Fraction of the limit that may be used before the potential rises.
        end: Fraction of the limit at which the potential equals one.

    Returns:
        ``(max(0, use_fraction - start) / (end - start)) ** 2``: zero up to ``start``, one at ``end``, and ``((1 - start) / (end - start)) ** 2`` at the limit.
    """
    return (max(0.0, use_fraction - start) / (end - start)) ** 2


class EquityLogGrowthDrawdownReward:
    """Log equity growth with incremental drawdown and loss-room penalties.

    The optional room penalties give the agent a learned incentive to stop
    trading before the daily-loss or static maximum-loss limit is used up. Each
    penalizes only increases of a convex potential of the fraction of the limit
    that is already used, so the pressure grows as the remaining room shrinks.
    Each limit has its own start and end fractions because the reachable range
    of daily and maximum loss differs. The potential reaches one at the end
    fraction and keeps growing to the limit, because reaching the limit is
    itself a hard breach.

    The optional entry friction prices additional entries within a session: the
    ``k``-th entry opened in a session pays
    ``entry_friction_weight * max(0, k - entry_friction_free)``. It replaces a
    hard entry cap with a rising price, so the agent trades more only when its
    expected edge exceeds the price of one more entry.

    The optional realized-R term adds ``realized_r_weight * realized_r`` on the
    step where a trade closes, where ``realized_r`` is the net R multiple
    realized by the closes of that step. Steps without a close add nothing.
    """

    def __init__(
        self,
        scale: float = 100.0,
        *,
        peak_drawdown_weight: float = 0.5,
        daily_drawdown_weight: float = 1.0,
        breach_penalty: float = -10.0,
        daily_room_weight: float = 0.0,
        max_loss_room_weight: float = 0.0,
        daily_room_start: float = 0.5,
        daily_room_end: float = 0.8,
        max_loss_room_start: float = 0.5,
        max_loss_room_end: float = 0.8,
        entry_friction_weight: float = 0.0,
        entry_friction_free: int = 2,
        realized_r_weight: float = 0.0,
    ) -> None:
        """Initialize the log-growth reward with drawdown, room, entry-friction and realized-R terms.

        Args:
            scale: Positive multiplier applied to log equity growth.
            peak_drawdown_weight: Nonnegative penalty weight for peak drawdown increases.
            daily_drawdown_weight: Nonnegative penalty weight for daily drawdown increases.
            breach_penalty: Negative reward assigned to a hard risk breach.
            daily_room_weight: Nonnegative penalty weight for increases of the daily-loss room potential; zero disables it.
            max_loss_room_weight: Nonnegative penalty weight for increases of the maximum-loss room potential; zero disables it.
            daily_room_start: Fraction of the daily-loss limit that may be used before the daily room penalty starts.
            daily_room_end: Fraction of the daily-loss limit at which the daily room potential reaches one; it keeps growing quadratically up to the limit.
            max_loss_room_start: Fraction of the maximum-loss limit that may be used before the max-loss room penalty starts.
            max_loss_room_end: Fraction of the maximum-loss limit at which the max-loss room potential reaches one; it keeps growing quadratically up to the limit.
            entry_friction_weight: Nonnegative reward penalty per entry ordinal above ``entry_friction_free`` in one session; zero disables it.
            entry_friction_free: Number of entries per session that carry no friction.
            realized_r_weight: Nonnegative weight on the net R multiple realized by the trades closed on a step; zero disables it.

        Raises:
            ValueError: If any parameter is boolean or not finite, scale is not positive, a weight is negative, breach_penalty is not negative, a room start/end pair does not satisfy ``0 <= start < end <= 1``, or ``entry_friction_free`` is not a nonnegative integer.
        """
        values = (
            scale,
            peak_drawdown_weight,
            daily_drawdown_weight,
            breach_penalty,
            daily_room_weight,
            max_loss_room_weight,
            daily_room_start,
            daily_room_end,
            max_loss_room_start,
            max_loss_room_end,
            entry_friction_weight,
            realized_r_weight,
        )
        if any(isinstance(value, bool) for value in values) or not all(
            np.isfinite(value) for value in values
        ):
            raise ValueError("equity_log_growth_drawdown parameters must be finite")
        if (
            scale <= 0.0
            or peak_drawdown_weight < 0.0
            or daily_drawdown_weight < 0.0
            or daily_room_weight < 0.0
            or max_loss_room_weight < 0.0
            or entry_friction_weight < 0.0
            or realized_r_weight < 0.0
        ):
            raise ValueError(
                "equity_log_growth_drawdown scale must be positive and weights nonnegative"
            )
        if breach_penalty >= 0.0:
            raise ValueError("equity_log_growth_drawdown breach_penalty must be negative")
        for name, start, end in (
            ("daily_room", daily_room_start, daily_room_end),
            ("max_loss_room", max_loss_room_start, max_loss_room_end),
        ):
            if not 0.0 <= start < end <= 1.0:
                raise ValueError(
                    f"equity_log_growth_drawdown {name} start/end must satisfy 0 <= start < end <= 1"
                )
        if (
            isinstance(entry_friction_free, bool)
            or not isinstance(entry_friction_free, (int, np.integer))
            or entry_friction_free < 0
        ):
            raise ValueError(
                "equity_log_growth_drawdown entry_friction_free must be a nonnegative integer"
            )
        self.scale = float(scale)
        self.peak_drawdown_weight = float(peak_drawdown_weight)
        self.daily_drawdown_weight = float(daily_drawdown_weight)
        self.breach_penalty = float(breach_penalty)
        self.daily_room_weight = float(daily_room_weight)
        self.max_loss_room_weight = float(max_loss_room_weight)
        self.daily_room_start = float(daily_room_start)
        self.daily_room_end = float(daily_room_end)
        self.max_loss_room_start = float(max_loss_room_start)
        self.max_loss_room_end = float(max_loss_room_end)
        self.entry_friction_weight = float(entry_friction_weight)
        self.entry_friction_free = int(entry_friction_free)
        self.realized_r_weight = float(realized_r_weight)
        self.last_parts: dict[str, float] = empty_reward_parts()
        self.reset()

    def reset(self) -> None:
        """Reset the episode-local drawdown and room reference values and diagnostics."""
        self._peak_drawdown_pct = 0.0
        self._daily_drawdown_pct = 0.0
        self._daily_room_use = 0.0
        self._max_loss_room_use = 0.0
        self._daily_room_session: int | None = None
        self._entry_session: int | None = None
        self._entry_count_seen = 0
        self.last_parts = empty_reward_parts()

    def _entry_friction_penalty(
        self, session_id: int | None, session_entry_count: int | None
    ) -> float:
        """Return the friction charged for entries opened since the previous call.

        The ordinal restarts at one whenever the session id changes. Entries already
        counted in a new session before its first reward call are charged on that call.

        Args:
            session_id: Current session id; without it the count spans the episode.
            session_entry_count: Entries opened so far in the current session, after any open of this step.

        Returns:
            The nonpositive penalty; zero when disabled or when no count is supplied.

        Raises:
            ValueError: If the count is supplied, friction is enabled, and the count is boolean or negative.
        """
        if self.entry_friction_weight <= 0.0 or session_entry_count is None:
            return 0.0
        if isinstance(session_entry_count, bool) or session_entry_count < 0:
            raise ValueError(
                "equity_log_growth_drawdown session_entry_count must be a nonnegative integer"
            )
        if session_id != self._entry_session:
            self._entry_session = session_id
            self._entry_count_seen = 0
        count = int(session_entry_count)
        penalty = 0.0
        for ordinal in range(self._entry_count_seen + 1, count + 1):
            penalty -= self.entry_friction_weight * max(0, ordinal - self.entry_friction_free)
        self._entry_count_seen = max(self._entry_count_seen, count)
        return penalty

    def _room_penalty(
        self,
        weight: float,
        used: float | None,
        limit: float | None,
        previous_use: float,
        start: float,
        end: float,
        name: str,
    ) -> tuple[float, float]:
        """Return the high-water-mark room penalty and the updated high-water use fraction.

        The penalty is charged only when the use fraction sets a new high-water mark, so
        mark-to-market wiggles below the worst level already reached cost nothing and the
        total charged over a window is bounded by the potential at its worst level.

        Args:
            weight: Penalty weight; zero disables the penalty and leaves the reference at zero.
            used: Current loss in account currency.
            limit: Loss limit in account currency.
            previous_use: Highest use fraction reached so far in the current window.
            start: Use fraction below which the potential is zero.
            end: Use fraction at which the potential equals one.
            name: Quantity name for error messages.

        Returns:
            The nonpositive penalty and the high-water use fraction to store as the next reference.

        Raises:
            ValueError: If the weight is positive and the loss or limit is missing, not finite, or the limit is not positive.
        """
        if weight <= 0.0:
            return 0.0, 0.0
        if used is None or limit is None:
            raise ValueError(f"equity_log_growth_drawdown {name} room requires loss and limit")
        used_value, limit_value = float(used), float(limit)
        if not np.isfinite(used_value) or not np.isfinite(limit_value) or limit_value <= 0.0:
            raise ValueError(
                f"equity_log_growth_drawdown {name} room requires a finite loss and a positive finite limit"
            )
        use = _room_use_fraction(used_value, limit_value)
        increase = _room_potential(use, start, end) - _room_potential(previous_use, start, end)
        return -weight * max(0.0, increase), max(previous_use, use)

    def __call__(
        self,
        step_pnl: float,  # noqa: ARG002
        *,
        previous_equity: float | None = None,
        equity: float | None = None,
        peak_drawdown_pct: float | None = None,
        daily_drawdown_pct: float | None = None,
        hard_breach: bool = False,
        daily_loss: float | None = None,
        daily_loss_limit: float | None = None,
        loss_from_initial: float | None = None,
        max_loss_limit: float | None = None,
        session_id: int | None = None,
        session_entry_count: int | None = None,
        realized_r: float | None = None,
        **_: object,
    ) -> float:
        """Compute scaled log growth minus penalties for drawdown increases and new loss-room high-water marks.

        Args:
            step_pnl: Unused; the reward is computed from the equity endpoints.
            previous_equity: Account equity before the current transition.
            equity: Account equity after the current transition.
            peak_drawdown_pct: Current peak drawdown percentage.
            daily_drawdown_pct: Current daily drawdown percentage.
            hard_breach: Whether the transition breached a hard account constraint.
            daily_loss: Current session loss in account currency; read only when ``daily_room_weight`` is positive.
            daily_loss_limit: Hard daily-loss limit in account currency; required positive when ``daily_room_weight`` is positive.
            loss_from_initial: Current loss from initial equity in account currency; read only when ``max_loss_room_weight`` is positive.
            max_loss_limit: Static maximum-loss limit in account currency; required positive when ``max_loss_room_weight`` is positive.
            session_id: Current session id; the daily room high-water mark restarts when it changes, and without it the mark spans the episode.
            session_entry_count: Entries opened so far in the current session, including any opened this step; read only when ``entry_friction_weight`` is positive.
            realized_r: Net R multiple realized by the trades closed on this step, or ``None`` when no trade closed; read only when ``realized_r_weight`` is positive, and a non-finite value adds nothing.
            **_: Additional shared-interface fields not used by this reward.

        Returns:
            Scaled log equity growth less incremental drawdown penalties and loss-room high-water penalties, plus the weighted realized R on a close step.

        Raises:
            ValueError: If an input is missing, not finite or negative, previous_equity is not positive, equity is not positive without a hard breach, a room weight is positive without a finite positive limit, or the reward is not finite.
        """
        if previous_equity is None or equity is None:
            raise ValueError("equity_log_growth_drawdown requires both equity endpoints")
        if peak_drawdown_pct is None or daily_drawdown_pct is None:
            raise ValueError("equity_log_growth_drawdown requires both drawdown values")
        before, after = float(previous_equity), float(equity)
        peak_dd, daily_dd = float(peak_drawdown_pct), float(daily_drawdown_pct)
        if not all(np.isfinite(value) for value in (before, after, peak_dd, daily_dd)):
            raise ValueError("equity_log_growth_drawdown inputs must be finite")
        if before <= 0.0:
            raise ValueError("equity_log_growth_drawdown requires positive previous_equity")
        if peak_dd < 0.0 or daily_dd < 0.0:
            raise ValueError("equity_log_growth_drawdown values must be nonnegative")
        if after <= 0.0 and not hard_breach:
            raise ValueError("nonpositive equity requires a hard breach")

        growth = self.scale * float(np.log(after) - np.log(before)) if after > 0.0 else 0.0
        peak_penalty = -self.peak_drawdown_weight * max(0.0, peak_dd - self._peak_drawdown_pct)
        daily_penalty = -self.daily_drawdown_weight * max(0.0, daily_dd - self._daily_drawdown_pct)
        if session_id is not None and session_id != self._daily_room_session:
            self._daily_room_session = session_id
            self._daily_room_use = 0.0
        daily_room, daily_use = self._room_penalty(
            self.daily_room_weight,
            daily_loss,
            daily_loss_limit,
            self._daily_room_use,
            self.daily_room_start,
            self.daily_room_end,
            "daily",
        )
        max_loss_room, max_loss_use = self._room_penalty(
            self.max_loss_room_weight,
            loss_from_initial,
            max_loss_limit,
            self._max_loss_room_use,
            self.max_loss_room_start,
            self.max_loss_room_end,
            "max_loss",
        )
        entry_friction = self._entry_friction_penalty(session_id, session_entry_count)
        realized_r_term = 0.0
        if self.realized_r_weight > 0.0 and realized_r is not None and np.isfinite(realized_r):
            realized_r_term = self.realized_r_weight * float(realized_r)
        breach = self.breach_penalty if hard_breach else 0.0
        self._peak_drawdown_pct = peak_dd
        self._daily_drawdown_pct = daily_dd
        self._daily_room_use = daily_use
        self._max_loss_room_use = max_loss_use
        raw = (
            growth
            + peak_penalty
            + daily_penalty
            + daily_room
            + max_loss_room
            + entry_friction
            + realized_r_term
            + breach
        )
        if not np.isfinite(raw):
            raise ValueError("equity_log_growth_drawdown produced a non-finite reward")
        self.last_parts = fit_reward_parts(
            {
                "equity_growth": growth,
                "peak_dd": peak_penalty,
                "soft_daily": daily_penalty,
                "daily_room": daily_room,
                "max_loss_room": max_loss_room,
                "entry_friction": entry_friction,
                "realized_r": realized_r_term,
                "breach": breach,
            },
            raw,
            raw,
        )
        return raw
