"""RL training stop criteria derived from completed environment episodes."""

from __future__ import annotations

from typing import Any


def decide_early_abort(
    episodes: list[dict[str, Any]],
    *,
    num_timesteps: int,
    min_timesteps: int,
    window: int,
    nonfinite: bool,
    stop_on_nonfinite: bool = True,
    stop_on_no_trades: bool = False,
    stop_on_equity_gate: bool = True,
) -> str | None:
    """Return the reason training should stop early, or ``None`` to keep training.

    A non-finite metric stops immediately when ``stop_on_nonfinite`` is set. The no-trade and
    hard-breach stops wait until ``num_timesteps`` reaches ``min_timesteps``, and each needs every
    episode in the last ``window`` to meet its condition. A peak-drawdown miss never stops training.

    Args:
        episodes: Completed episode records, oldest first. Each may carry ``n_trades``,
            ``breach_reason``, and ``breached`` keys.
        num_timesteps: Environment steps completed so far.
        min_timesteps: Steps required before the windowed stops can fire.
        window: Number of most recent episodes that must all meet a windowed condition. Values
            below 1 disable the windowed stops.
        nonfinite: Whether a non-finite metric was observed.
        stop_on_nonfinite: Whether a non-finite metric stops training.
        stop_on_no_trades: Whether an all-no-trade window stops training.
        stop_on_equity_gate: Whether an all-hard-breach window stops training.

    Returns:
        ``"nonfinite"``, ``"no_trades"``, or ``"equity_gate:max_loss_stopped_trading"``, or
        ``None`` when no stop condition holds.
    """
    if stop_on_nonfinite and nonfinite:
        return "nonfinite"
    if int(num_timesteps) < int(min_timesteps) or int(window) < 1:
        return None
    if len(episodes) < int(window):
        return None
    recent = episodes[-int(window) :]
    if stop_on_no_trades and all(int(ep.get("n_trades", 0)) == 0 for ep in recent):
        return "no_trades"
    if stop_on_equity_gate and all(_episode_has_hard_breach(ep) for ep in recent):
        return "equity_gate:max_loss_stopped_trading"
    return None


def _episode_has_hard_breach(ep: dict[str, Any]) -> bool:
    """Return whether an episode recorded a hard account breach.

    Args:
        ep: Episode record. A truthy ``breach_reason`` or ``breached`` value counts as a breach.

    Returns:
        ``True`` when ``breach_reason`` or ``breached`` is truthy.
    """
    return bool(ep.get("breach_reason") or ep.get("breached"))


__all__ = ["decide_early_abort"]
