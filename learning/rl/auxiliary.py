"""Optional auxiliary return-prediction head for reinforcement learning.

The auxiliary head and the policy encoder are co-trained by a separate optimizer inside an SB3
callback at rollout boundaries, rather than by subclassing PPO/SAC's ``train()``. The encoder
receives the auxiliary gradient through the shared latent, while SB3's own update handles the
RL loss.

Supervised windows are built directly from the env's feature matrix and closes, not from the
rollout buffer, so window-to-target alignment stays exact across env resets. The observation
window ending at bar ``t`` (``features[t-T:t]``, matching ``TradingEnv._get_obs``) is paired with
the closes at bars ``t..t+N-1``. Those target bars start at the window's end, so they are the
future values the window is trained to predict. ``aux_weight`` scales the auxiliary MSE gradient,
and the default of 0.0 keeps the feature opt-in.

Keep the auxiliary loss only if held-out performance improves against an ``aux_weight=0`` control
at the same seed count. A falling auxiliary loss alone is not sufficient evidence.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from numpy.typing import NDArray
from stable_baselines3.common.callbacks import BaseCallback

from models.auxiliary.heads import AuxiliaryLoss, ReturnPredictionHead

logger = logging.getLogger(__name__)


def build_supervised_windows(
    features: NDArray[np.float64],
    closes: NDArray[np.float64],
    obs_window: int,
    horizon: int,
    max_windows: int = 256,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build aligned (window, future-target) pairs from the feature matrix and closes.

    Pair ``i`` is ``(features[i-obs_window:i], log(closes)[i:i+horizon])``. The window layout
    matches what ``TradingEnv`` produces at bar ``i``, and the targets start at bar ``i``, after
    the window ends. The targets are log closes, not per-bar log returns. Candidate positions are
    every ``i`` in ``[obs_window, n - horizon)``. If there are more than ``max_windows``, a random
    subset without replacement is kept, sorted by position. Pairs with any non-finite value are
    dropped, which removes indicator warmup and any window reaching past the sample end.

    Args:
        features: Feature matrix with shape ``[n, F]``, one row per bar.
        closes: Close prices with shape ``[n]``, aligned with ``features``.
        obs_window: Bars in each window (``T``).
        horizon: Bars in each target (``N``).
        max_windows: Upper bound on the number of pairs returned before the finite-value filter.
        rng: Generator used to subsample candidates. A new unseeded generator is used when None.

    Returns:
        ``(seq, y)``. ``seq`` has shape ``(B, obs_window, F)`` and ``y`` has shape ``(B, horizon)``.
        Both are float32. ``B`` is zero when the input is too short or ``features`` and ``closes``
        disagree in length.
    """
    if rng is None:
        rng = np.random.default_rng()
    features = np.asarray(features, dtype=np.float64)
    closes = np.asarray(closes, dtype=np.float64)
    n = len(closes)
    if n <= obs_window + horizon or features.shape[0] != n:
        empty_seq = np.zeros((0, obs_window, features.shape[1]), np.float32)
        return empty_seq, np.zeros((0, horizon), np.float32)

    log_ret = np.log(closes)
    candidates: NDArray[np.int64] = np.arange(obs_window, n - horizon)
    if len(candidates) > max_windows:
        candidates = rng.choice(candidates, size=max_windows, replace=False).astype(np.int64)
    candidates = np.sort(candidates)

    seq = np.stack([features[i - obs_window : i] for i in candidates])
    y = np.stack([log_ret[i : i + horizon] for i in candidates])

    valid = np.isfinite(seq).all(axis=(1, 2)) & np.isfinite(y).all(axis=1)
    return seq[valid].astype(np.float32), y[valid].astype(np.float32)


class AuxiliaryTrainerCallback(BaseCallback):
    """Co-train ``ReturnPredictionHead`` and the policy encoder at each rollout end.

    The head and the encoder share one Adam optimizer, which is separate from SB3's policy
    optimizer. Each rollout end runs ``grad_steps`` steps on windows drawn from the first training
    environment. Account input is zeros, because account state depends on the path and cannot be
    rebuilt offline.

    Args:
        prediction_horizon: Bars in each target. Passed to the head as ``prediction_horizon``.
        aux_weight: Weight on the auxiliary MSE term. 0.0 skips training entirely.
        lr: Learning rate of the auxiliary Adam optimizer, which covers the head and the encoder.
        grad_steps: Gradient steps taken per rollout.
        batch_windows: Maximum number of windows sampled per rollout.
        verbose: SB3 verbosity level.
    """

    def __init__(
        self,
        prediction_horizon: int = 5,
        aux_weight: float = 0.1,
        lr: float = 1e-4,
        grad_steps: int = 4,
        batch_windows: int = 256,
        verbose: int = 0,
    ) -> None:
        """Store the training settings. The head and optimizer are built later, in ``_init_callback``.

        Args:
            prediction_horizon: Bars in each target. Passed to the head as ``prediction_horizon``.
            aux_weight: Weight on the auxiliary MSE term. 0.0 skips training entirely.
            lr: Learning rate of the auxiliary Adam optimizer.
            grad_steps: Gradient steps taken per rollout.
            batch_windows: Maximum number of windows sampled per rollout.
            verbose: SB3 verbosity level.
        """
        super().__init__(verbose)
        self.prediction_horizon = prediction_horizon
        self.aux_weight = aux_weight
        self.lr = lr
        self.grad_steps = grad_steps
        self.batch_windows = batch_windows
        self.aux_loss_fn: AuxiliaryLoss | None = None
        self.last_aux_loss: float | None = None
        self.rng = np.random.default_rng()

    def _on_step(self) -> bool:
        """Do nothing per step. Auxiliary training runs at rollout end.

        Returns:
            Always True, so training continues.
        """
        return True

    def _init_callback(self) -> None:
        """Build the auxiliary head, its loss, and its optimizer from the policy's feature extractor.

        The head reads the full extractor output (``features_dim``), not only the latent. The
        optimizer covers the head and the extractor's parameters.
        """
        encoder = self.model.policy.features_extractor
        out_dim = int(encoder.features_dim)
        head = ReturnPredictionHead(latent_dim=out_dim, prediction_horizon=self.prediction_horizon)
        head.to(self.model.device)
        self.head = head
        self.aux_loss_fn = AuxiliaryLoss(head, aux_weight=self.aux_weight)
        params = list(head.parameters()) + list(encoder.parameters())
        self.optimizer = torch.optim.Adam(params, lr=self.lr)
        logger.info(
            "Auxiliary trainer attached: horizon=%d aux_weight=%.3f features_dim=%d",
            self.prediction_horizon,
            self.aux_weight,
            out_dim,
        )

    def _env_data(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Read the observation feature matrix and closes from the first underlying ``TradingEnv``.

        Unwraps the first environment through its ``env`` wrappers and ``unwrapped``. When the
        environment is multi-timeframe and defines ``_m1_idx``, only those feature columns are
        kept.

        Returns:
            ``(features, closes)``, or None when there is no environment, the environment has no
            ``_obs_features_arr`` or ``bars``, or their lengths differ.
        """
        env = self.model.get_env()
        if env is None:
            return None
        inner = getattr(env, "envs", [None])[0]
        while inner is not None and hasattr(inner, "env"):
            inner = inner.env
        inner = getattr(inner, "unwrapped", inner)
        obs = getattr(inner, "_obs_features_arr", None)
        bars = getattr(inner, "bars", None)
        if obs is None or bars is None or len(bars) != len(obs):
            return None
        if getattr(inner, "mtf", False):
            m1_idx = getattr(inner, "_m1_idx", None)
            if m1_idx is not None and len(m1_idx):
                obs = obs[:, m1_idx]
        return np.asarray(obs, dtype=np.float64), bars["close"].to_numpy(dtype=np.float64)

    def _on_rollout_end(self) -> None:
        """Run ``grad_steps`` auxiliary updates on windows sampled from the environment.

        Does nothing when ``aux_weight`` is not positive, the head is not built, there is no
        environment data, or fewer than two windows remain. Otherwise the last step's loss is
        stored in ``last_aux_loss`` and logged as ``aux/mse_loss``.
        """
        if self.aux_weight <= 0.0 or self.aux_loss_fn is None:
            return
        data = self._env_data()
        if data is None:
            return
        feats, closes = data

        obs_space = self.model.observation_space
        seq_shape = obs_space["seq"].shape  # type: ignore[index]
        acc_shape = obs_space["account"].shape  # type: ignore[index]
        seq, y = build_supervised_windows(
            feats,
            closes,
            obs_window=int(seq_shape[0]),
            horizon=self.prediction_horizon,
            max_windows=self.batch_windows,
            rng=self.rng,
        )
        if len(seq) < 2:
            return

        seq_t = torch.as_tensor(seq, device=self.model.device)
        # Zeros are the neutral account input. Real account state depends on the path, so it cannot
        # be rebuilt offline.
        acc_t = torch.zeros(
            (len(seq), int(acc_shape[0])),
            device=self.model.device,
        )

        policy = self.model.policy
        loss = None
        for _ in range(self.grad_steps):
            self.optimizer.zero_grad()
            obs_dict: dict[str, NDArray[np.float32]] = {
                "seq": seq_t.cpu().numpy(),
                "account": acc_t.cpu().numpy(),
            }
            obs_tensor, _ = policy.obs_to_tensor(obs_dict)
            latent = policy.extract_features(obs_tensor, policy.features_extractor)
            zero_rl = torch.zeros((), device=self.model.device)
            loss = self.aux_loss_fn(zero_rl, latent, torch.as_tensor(y, device=self.model.device))
            loss.backward()  # type: ignore[no-untyped-call]
            self.optimizer.step()

        if loss is not None:
            self.last_aux_loss = float(loss.item())
        if self.model.logger is not None and self.last_aux_loss is not None:
            self.model.logger.record("aux/mse_loss", self.last_aux_loss)
