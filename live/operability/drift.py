"""Online distribution-drift, slippage-regime, and alpha-decay monitoring."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def population_stability_index(
    expected: Sequence[float],
    actual: Sequence[float],
    *,
    bins: int = 10,
) -> float:
    """Compute the Population Stability Index (PSI) between reference and live samples.

    Args:
        expected: Baseline (in-sample) feature or return observations.
        actual: Recent live or out-of-sample observations.
        bins: Number of quantile bins derived from ``expected``.

    Returns:
        Non-negative PSI score (0.0 means identical empirical distributions).

    Raises:
        ValueError: If inputs are empty or ``bins`` is less than 2.
    """
    if bins < 2:
        raise ValueError("bins must be at least 2")
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    if exp_arr.size == 0 or act_arr.size == 0:
        raise ValueError("expected and actual must be non-empty")

    edges = np.unique(np.quantile(exp_arr, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        return 0.0
    # Expand outer edges so extreme live observations stay inside the first/last bin.
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)
    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_arr.size, 1), eps, None)
    act_pct = np.clip(act_counts / max(act_arr.size, 1), eps, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


@dataclass(frozen=True, slots=True)
class DriftAssessment:
    """Outcome of one live drift and adaptive kill-switch evaluation."""

    psi: float
    slippage_zscore: float
    rolling_sharpe: float
    size_multiplier: float
    kill_switch_triggered: bool
    reasons: tuple[str, ...]


class DriftMonitor:
    """Track rolling feature drift, slippage spikes, and Sharpe decay for live risk scaling."""

    def __init__(
        self,
        *,
        baseline_returns: Sequence[float],
        baseline_slippage_mean: float = 0.0,
        baseline_slippage_std: float = 1.0,
        window: int = 50,
        psi_warn: float = 0.15,
        psi_halt: float = 0.30,
        slippage_z_warn: float = 2.0,
        slippage_z_halt: float = 4.0,
        sharpe_halt: float = -1.5,
    ) -> None:
        """Initialize the monitor with baseline distribution parameters.

        Args:
            baseline_returns: In-sample return stream used as the PSI reference.
            baseline_slippage_mean: Expected fill slippage in ticks or bps.
            baseline_slippage_std: Positive standard deviation of baseline slippage.
            window: Rolling sample size for live return and slippage windows.
            psi_warn: PSI level that halves position sizing.
            psi_halt: PSI level that triggers the adaptive kill switch.
            slippage_z_warn: Slippage z-score that halves position sizing.
            slippage_z_halt: Slippage z-score that triggers the kill switch.
            sharpe_halt: Minimum rolling Sharpe before triggering the kill switch.

        Raises:
            ValueError: If parameters are non-positive or baseline returns are empty.
        """
        if not baseline_returns:
            raise ValueError("baseline_returns must be non-empty")
        if window < 5:
            raise ValueError("window must be at least 5")
        if not math.isfinite(baseline_slippage_std) or baseline_slippage_std <= 0.0:
            raise ValueError("baseline_slippage_std must be finite and positive")

        self._baseline_returns = tuple(float(x) for x in baseline_returns)
        self._slip_mean = float(baseline_slippage_mean)
        self._slip_std = float(baseline_slippage_std)
        self._psi_warn = float(psi_warn)
        self._psi_halt = float(psi_halt)
        self._slip_warn = float(slippage_z_warn)
        self._slip_halt = float(slippage_z_halt)
        self._sharpe_halt = float(sharpe_halt)
        self._returns: deque[float] = deque(maxlen=window)
        self._slippage: deque[float] = deque(maxlen=window)

    def record(self, *, return_value: float, slippage_value: float | None = None) -> None:
        """Record one newly realized live return and optional execution slippage.

        Args:
            return_value: Realized step or trade return.
            slippage_value: Optional observed fill slippage against expected price.
        """
        self._returns.append(float(return_value))
        if slippage_value is not None:
            self._slippage.append(float(slippage_value))

    def assess(self) -> DriftAssessment:
        """Evaluate current drift, slippage anomaly, and alpha decay.

        Returns:
            Immutable :class:`DriftAssessment` with recommended size multiplier
            and kill-switch state.
        """
        if len(self._returns) < 5:
            return DriftAssessment(
                psi=0.0,
                slippage_zscore=0.0,
                rolling_sharpe=0.0,
                size_multiplier=1.0,
                kill_switch_triggered=False,
                reasons=(),
            )

        ret_arr = np.asarray(self._returns, dtype=np.float64)
        psi = population_stability_index(self._baseline_returns, ret_arr.tolist())
        std = float(np.std(ret_arr, ddof=1))
        mean = float(np.mean(ret_arr))
        rolling_sharpe = (mean / std) * math.sqrt(252.0) if std > 1e-12 else 0.0

        slip_z = 0.0
        if self._slippage:
            slip_mean_live = float(np.mean(np.asarray(self._slippage, dtype=np.float64)))
            slip_z = (slip_mean_live - self._slip_mean) / self._slip_std

        reasons: list[str] = []
        size_multiplier = 1.0
        halt = False

        if psi >= self._psi_halt:
            halt = True
            reasons.append(f"psi_halt:{psi:.3f}")
        elif psi >= self._psi_warn:
            size_multiplier = min(size_multiplier, 0.5)
            reasons.append(f"psi_warn:{psi:.3f}")

        if slip_z >= self._slip_halt:
            halt = True
            reasons.append(f"slippage_halt:{slip_z:.2f}")
        elif slip_z >= self._slip_warn:
            size_multiplier = min(size_multiplier, 0.5)
            reasons.append(f"slippage_warn:{slip_z:.2f}")

        if rolling_sharpe <= self._sharpe_halt:
            halt = True
            reasons.append(f"sharpe_halt:{rolling_sharpe:.2f}")

        if halt:
            size_multiplier = 0.0

        return DriftAssessment(
            psi=psi,
            slippage_zscore=slip_z,
            rolling_sharpe=rolling_sharpe,
            size_multiplier=size_multiplier,
            kill_switch_triggered=halt,
            reasons=tuple(reasons),
        )
