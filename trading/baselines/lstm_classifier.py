"""LSTM sweep-direction classifier (supervised baseline).

Predicts the direction of the next liquidity sweep from a window of
market features: class 1 = upward sweep of a high level within the
horizon, class -1 = downward sweep of a low level, class 0 = no sweep.
A fixed-position-size wrapper converts predictions into continuous
actions compatible with ``TradingEnv``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn

from features.technical.structure import detect_session_levels

from .step_indexed_strategy import BaseStrategy


def build_sweep_dataset(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    window: int = 60,
    horizon: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build labelled (features-window, direction) pairs for training.

    Samples use the session levels known at the final observed row
    ``i - 1`` and inspect closes from row ``i`` onward. The label is +1 (-1)
    when the first future close crossing is above a high (below a low); no
    crossing, or no available level, is labelled 0. Including neutral rows is
    required for the declared three-class head to learn abstention.

    Args:
        bars: OHLCV DataFrame with DatetimeIndex.
        features: Feature matrix aligned row-for-row with ``bars``.
        window: Number of past feature rows per sample.
        horizon: Look-ahead bars for labelling.

    Returns:
        Tuple ``(X, y)`` where ``X`` is ``(n_samples, window, n_features)``
        float32 and ``y`` is ``(n_samples,)`` int64 with values in {-1, 0, 1}.

    Raises:
        ValueError: If no asian/london high or low is finite anywhere, or no
            sample can be formed from ``bars``.
    """
    levels = detect_session_levels(bars)
    close = bars["close"].astype(float).to_numpy()

    asian_high = levels.get("asian_high", pd.Series(np.nan, index=bars.index)).to_numpy(dtype=float)
    london_high = levels.get("london_high", pd.Series(np.nan, index=bars.index)).to_numpy(
        dtype=float
    )
    asian_low = levels.get("asian_low", pd.Series(np.nan, index=bars.index)).to_numpy(dtype=float)
    london_low = levels.get("london_low", pd.Series(np.nan, index=bars.index)).to_numpy(dtype=float)

    has_any_high = np.isfinite(asian_high).any() or np.isfinite(london_high).any()
    has_any_low = np.isfinite(asian_low).any() or np.isfinite(london_low).any()
    if not (has_any_high or has_any_low):
        raise ValueError(
            "No valid session levels (asian/london high/low) found. "
            "Check that data covers Asian (01:05-09:00) and London (09:00-16:30) sessions "
            "with sufficient bars (min_bars_per_session=50 default)."
        )

    # Early bars precede the first completed session, so nanmax/nanmin warn on
    # all-NaN rows; the labelling loop below handles those rows as invalid.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        highs = np.nanmax(np.column_stack([asian_high, london_high]), axis=1)
        lows = np.nanmin(np.column_stack([asian_low, london_low]), axis=1)

    feat_values = features.to_numpy(dtype=np.float32)
    n = len(close)
    samples: list[NDArray[np.float32]] = []
    labels: list[int] = []

    for i in range(window, n - horizon + 1):
        future = close[i : i + horizon]
        decision_index = i - 1
        valid_high = np.isfinite(highs[decision_index])
        valid_low = np.isfinite(lows[decision_index])
        label = 0
        high_crossings: list[int] = (
            np.flatnonzero(future > highs[decision_index]).tolist() if valid_high else []
        )
        low_crossings: list[int] = (
            np.flatnonzero(future < lows[decision_index]).tolist() if valid_low else []
        )
        first_high = high_crossings[0] if high_crossings else None
        first_low = low_crossings[0] if low_crossings else None
        if first_high is not None and (first_low is None or first_high < first_low):
            label = 1
        elif first_low is not None and (first_high is None or first_low < first_high):
            label = -1

        seq = feat_values[i - window : i]
        seq = np.nan_to_num(seq, nan=0.0)
        samples.append(seq)
        labels.append(label)

    if not samples:
        raise ValueError("no labelled sweep samples found; check data/levels")

    x = torch.from_numpy(np.stack(samples))
    y = torch.tensor(labels, dtype=torch.int64)
    return x, y


class LSTMSweepClassifier(nn.Module):
    """Small LSTM over feature windows producing a 3-class direction logit."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        """Build the LSTM and a linear three-class head.

        Args:
            n_features: Number of input features per timestep.
            hidden_size: LSTM hidden dimension.
            num_layers: Stacked LSTM layers.
            dropout: Dropout between LSTM layers (ignored when 1 layer).
        """
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(batch, 3)`` for classes {-1, 0, 1}.

        Args:
            x: Feature windows of shape ``(batch, time, n_features)``.

        Returns:
            Logits of shape ``(batch, 3)`` from the last LSTM step, columns
            ordered as classes -1, 0, +1.
        """
        output, _ = self.lstm(x)
        logits: torch.Tensor = self.head(output[:, -1, :])
        return logits


class LSTMStrategy(BaseStrategy):
    """Fixed-position-size strategy driven by a trained classifier.

    Pre-computes predictions over the full feature matrix at construction;
    ``act()`` then just replays them bar by bar.
    """

    def __init__(
        self,
        model: LSTMSweepClassifier,
        features: pd.DataFrame,
        window: int = 60,
        long_size: float = 1.0,
        short_size: float = -1.0,
        threshold: float = 0.5,
    ) -> None:
        """Run inference once and store per-bar actions.

        Args:
            model: Trained classifier (switched to eval mode internally).
            features: Feature matrix covering the evaluation bars.
            window: Feature window used at prediction time. Class index 2 is
                label +1 (long) and index 0 is label -1 (short).
            long_size: Positive action magnitude for upward sweeps.
            short_size: Negative action magnitude for downward sweeps.
            threshold: Minimum softmax probability to act (inclusive, ``>=``).
                The long class is tested before the short class.
        """
        model.eval()
        values = np.nan_to_num(features.to_numpy(dtype=np.float32), nan=0.0)
        n = len(values)
        actions = np.zeros(n, dtype=float)
        device = next(model.parameters()).device
        with torch.no_grad():
            for i in range(window, n):
                seq = torch.from_numpy(values[i - window : i]).unsqueeze(0).to(device)
                probs = torch.softmax(model(seq), dim=-1)[0]
                if probs[2] >= threshold:
                    actions[i] = long_size
                elif probs[0] >= threshold:
                    actions[i] = short_size
        self._signals = actions
        super().__init__(len(actions))

    def _signal(self, idx: int) -> float:
        """Return the precomputed classifier action for bar ``idx``.

        Args:
            idx: Absolute bar index; bars before ``window`` are flat.

        Returns:
            ``long_size``, ``short_size``, or ``0.0``.
        """
        return float(self._signals[idx])
