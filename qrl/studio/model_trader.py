"""Model-on-chart signal and fail-closed paper auto-trade runner for QRL Studio."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from artifacts.invariants import InvariantViolationError, require
from live.control_plane.api import ControlPlaneController

from .replay import StudioPaperSession

RunnerMode = Literal["signal_only", "paper_auto", "live_shadow_locked"]
RunnerSource = Literal["auto_strategy", "custom_strategy", "rl_checkpoint"]
_VALID_MODES = frozenset({"signal_only", "paper_auto", "live_shadow_locked"})
_VALID_SOURCES = frozenset({"auto_strategy", "custom_strategy", "rl_checkpoint"})


def _compute_causal_bar_signal(
    candles: Sequence[Mapping[str, Any]],
    bar_idx: int,
    strategy: str,
) -> tuple[Literal["long", "short", "hold"], float, str]:
    """Compute a strictly causal trading signal using only bars ``<= bar_idx``.

    Args:
        candles: Chronologically ordered OHLCV candle mappings.
        bar_idx: Current bar index to evaluate.
        strategy: Strategy identifier (``ema_fvg``, ``breakout``, or ``mean_reversion``).

    Returns:
        Tuple of ``(action, confidence, reason)``.
    """
    if bar_idx < 5 or bar_idx >= len(candles):
        return "hold", 0.0, "warmup"
    strat = strategy.strip().lower()
    bar = candles[bar_idx]
    close = float(bar["close"])
    high = float(bar["high"])
    low = float(bar["low"])

    if strat == "mean_reversion":
        win = [float(b["close"]) for b in candles[max(0, bar_idx - 19) : bar_idx + 1]]
        mean = sum(win) / len(win)
        var = sum((x - mean) ** 2 for x in win) / len(win)
        std = math.sqrt(var)
        if std > 1e-12:
            z = (close - mean) / std
            if z < -1.6:
                return "long", min(0.95, round(abs(z) / 3.0, 3)), f"zscore={z:.2f} < -1.6"
            if z > 1.6:
                return "short", min(0.95, round(abs(z) / 3.0, 3)), f"zscore={z:.2f} > 1.6"
        return "hold", 0.1, "neutral_zscore"

    if strat == "breakout":
        recent = candles[max(0, bar_idx - 5) : bar_idx]
        hi_prev = max(float(b["high"]) for b in recent)
        lo_prev = min(float(b["low"]) for b in recent)
        if close > hi_prev:
            return "long", 0.72, f"close>{hi_prev:.2f}"
        if close < lo_prev:
            return "short", 0.72, f"close<{lo_prev:.2f}"
        return "hold", 0.1, "inside_range"

    # Default: ema_fvg
    ema_fast = float(candles[0]["close"])
    ema_slow = float(candles[0]["close"])
    a_fast = 2.0 / 10.0
    a_slow = 2.0 / 22.0
    for idx in range(bar_idx + 1):
        c = float(candles[idx]["close"])
        ema_fast = a_fast * c + (1.0 - a_fast) * ema_fast
        ema_slow = a_slow * c + (1.0 - a_slow) * ema_slow
    prev2 = candles[bar_idx - 2]
    if ema_fast > ema_slow and low > float(prev2["high"]):
        return "long", 0.78, "ema_bull_fvg"
    if ema_fast < ema_slow and high < float(prev2["low"]):
        return "short", 0.78, "ema_bear_fvg"
    return "hold", 0.15, "no_fvg_setup"


class ModelChartRunner:
    """Attach a strategy or RL checkpoint metadata to the chart for safe signal/paper trading."""

    def __init__(self) -> None:
        """Initialize a detached runner."""
        self.attached: bool = False
        self.mode: RunnerMode = "signal_only"
        self.source: RunnerSource = "auto_strategy"
        self.strategy_name: str = "ema_fvg"
        self.checkpoint_path: str | None = None
        self.symbol: str = "US100.cash"
        self.risk_per_trade_pct: float = 0.01
        self.rr_ratio: float = 2.0
        self.decisions: list[dict[str, Any]] = []

    def attach(
        self,
        *,
        repo_root: Path,
        mode: str = "signal_only",
        source: str = "auto_strategy",
        strategy_name: str = "ema_fvg",
        checkpoint_path: str | None = None,
        symbol: str = "US100.cash",
        risk_per_trade_pct: float = 0.01,
        rr_ratio: float = 2.0,
    ) -> dict[str, Any]:
        """Attach a model/strategy configuration to the chart runner.

        Args:
            repo_root: Resolved repository root directory for checkpoint confinement.
            mode: ``signal_only``, ``paper_auto``, or ``live_shadow_locked``.
            source: ``auto_strategy``, ``custom_strategy``, or ``rl_checkpoint``.
            strategy_name: Strategy identifier when using strategy sources.
            checkpoint_path: Optional repository-relative ``.zip`` checkpoint path.
            symbol: Active chart symbol.
            risk_per_trade_pct: Equity fraction risked per auto-trade in ``(0, 0.1]``.
            rr_ratio: Reward-to-risk target multiplier.

        Returns:
            Updated runner status dictionary.
        """
        clean_mode = mode.strip().lower()
        clean_source = source.strip().lower()
        require(clean_mode in _VALID_MODES, "unsupported model runner mode")
        require(clean_source in _VALID_SOURCES, "unsupported model runner source")
        require(0.0 < float(risk_per_trade_pct) <= 0.1, "risk_per_trade_pct must be in (0, 0.1]")
        require(float(rr_ratio) > 0.0, "rr_ratio must be positive")

        resolved_ckpt: str | None = None
        if clean_source == "rl_checkpoint":
            require(bool(checkpoint_path and checkpoint_path.strip()), "checkpoint_path required")
            root = repo_root.resolve()
            candidate = (root / str(checkpoint_path).strip()).resolve()
            require(
                candidate.is_relative_to(root) and candidate.is_file(),
                "checkpoint_path must be an existing file inside repo_root",
            )
            resolved_ckpt = candidate.relative_to(root).as_posix()

        self.attached = True
        self.mode = (
            "paper_auto"
            if clean_mode == "paper_auto"
            else "live_shadow_locked"
            if clean_mode == "live_shadow_locked"
            else "signal_only"
        )
        self.source = (
            "custom_strategy"
            if clean_source == "custom_strategy"
            else "rl_checkpoint"
            if clean_source == "rl_checkpoint"
            else "auto_strategy"
        )
        self.strategy_name = strategy_name.strip() or "ema_fvg"
        self.checkpoint_path = resolved_ckpt
        self.symbol = symbol.strip() or "US100.cash"
        self.risk_per_trade_pct = float(risk_per_trade_pct)
        self.rr_ratio = float(rr_ratio)
        self.decisions = []
        return self.status()

    def detach(self) -> dict[str, Any]:
        """Detach the active model/strategy from the chart runner.

        Returns:
            Updated runner status dictionary.
        """
        self.attached = False
        return self.status()

    def step_bar(
        self,
        *,
        candles: Sequence[Mapping[str, Any]],
        bar_idx: int,
        paper_session: StudioPaperSession,
        control_plane: ControlPlaneController,
        paper_executor: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate one causal bar step and optionally place a paper trade.

        Live broker dispatch is permanently locked in ``live_shadow_locked`` mode.

        Args:
            candles: Chronologically ordered OHLCV bar dicts.
            bar_idx: Bar index to evaluate.
            paper_session: Active studio paper-trading session.
            control_plane: Live control plane enforcing ``paused`` / ``flattened`` gates.
            paper_executor: Scoped ticket executor for authorized paper entries.

        Returns:
            Decision record dictionary including execution outcome.
        """
        require(self.attached, "attach a model or strategy before stepping")
        require(bool(candles), "candles must be non-empty")
        idx = max(0, min(int(bar_idx), len(candles) - 1))
        bar = candles[idx]
        close = float(bar["close"])
        high = float(bar["high"])
        low = float(bar["low"])
        stamp = int(bar["time"])

        if self.source == "rl_checkpoint":
            action: Literal["long", "short", "hold"] = "hold"
            confidence = 0.0
            reason = "rl_checkpoint_shadow_no_obs_adapter"
        else:
            action, confidence, reason = _compute_causal_bar_signal(
                candles, idx, self.strategy_name
            )

        cp = control_plane.status_snapshot()
        executed = False
        exec_note = "signal_only"
        stop_price: float | None = None
        target_price: float | None = None

        if action in ("long", "short"):
            bar_range = max(high - low, close * 0.001)
            stop_dist = max(bar_range * 1.2, close * 0.001)
            stop_price = round(close - stop_dist if action == "long" else close + stop_dist, 4)
            target_price = round(
                close + stop_dist * self.rr_ratio
                if action == "long"
                else close - stop_dist * self.rr_ratio,
                4,
            )

        if self.mode == "live_shadow_locked":
            exec_note = "live_dispatch_locked_fail_closed"
        elif self.mode == "paper_auto" and action in ("long", "short"):
            if cp.get("paused") or cp.get("flattened"):
                exec_note = "blocked_by_control_plane"
            elif paper_session.open_position is not None:
                exec_note = "position_already_open"
            elif paper_executor is None:
                exec_note = "scoped_paper_executor_required"
            elif stop_price is not None and target_price is not None:
                stop_dist = abs(close - stop_price)
                qty = max(
                    0.01, round((paper_session.balance * self.risk_per_trade_pct) / stop_dist, 4)
                )
                try:
                    paper_executor(
                        {
                            "side": action,
                            "bar_idx": idx,
                            "entry_price": close,
                            "stop_price": stop_price,
                            "target_price": target_price,
                            "qty": qty,
                        }
                    )
                    executed = True
                    exec_note = "paper_order_opened"
                except InvariantViolationError as exc:
                    exec_note = f"rejected:{exc}"
        elif self.mode == "paper_auto":
            exec_note = "hold"

        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "bar_idx": idx,
            "bar_time": stamp,
            "symbol": self.symbol,
            "action": action,
            "confidence": confidence,
            "price": round(close, 4),
            "stop_price": stop_price,
            "target_price": target_price,
            "reason": reason,
            "mode": self.mode,
            "executed": executed,
            "execution_note": exec_note,
        }
        self.decisions.append(record)
        if len(self.decisions) > 200:
            del self.decisions[:-200]
        return {"decision": record, "paper": paper_session.snapshot(), "runner": self.status()}

    def status(self) -> dict[str, Any]:
        """Return JSON-serializable runner state and recent decisions.

        Returns:
            Dictionary describing runner attachment, safety mode, and decision log.
        """
        return {
            "attached": self.attached,
            "mode": self.mode,
            "source": self.source,
            "strategy_name": self.strategy_name,
            "checkpoint_path": self.checkpoint_path,
            "symbol": self.symbol,
            "risk_per_trade_pct": self.risk_per_trade_pct,
            "rr_ratio": self.rr_ratio,
            "live_broker_locked": True,
            "decision_count": len(self.decisions),
            "recent_decisions": list(self.decisions[-30:]),
        }
