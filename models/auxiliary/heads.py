"""Auxiliary return-prediction loss and entropy regularization for RL agents.

This module provides:

1. A return-prediction head and a loss combiner for joint training with the RL loss.
2. Entropy bonus and joint-loss helpers that reward a more spread-out action distribution.

The auxiliary task regresses the cumulative return over the next ``prediction_horizon``
bars. It gives the encoder a training signal when the RL reward is sparse.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ReturnPredictionHead(nn.Module):
    """Auxiliary head for predicting future returns.

    This head takes the encoder's latent representation and predicts
    the cumulative return over the next N bars.

    Args:
        latent_dim (int): Dimension of the latent representation from the encoder.
        hidden_dim (int): Dimension of the hidden layer in the prediction head.
        prediction_horizon (int): Number of bars ahead to predict (default: 5).
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 128,
        prediction_horizon: int = 5,
    ) -> None:
        """Build a two-layer MLP: Linear to ``hidden_dim``, ReLU, then Linear to ``prediction_horizon``.

        Args:
            latent_dim: Width of the encoder latent that the head reads.
            hidden_dim: Width of the single hidden layer.
            prediction_horizon: Number of future bars, and so output columns, to predict.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.prediction_horizon = prediction_horizon

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, prediction_horizon),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """Predict future returns from the latent representation.

        Args:
            latent (torch.Tensor): Latent representation of shape (batch_size, latent_dim).

        Returns:
            torch.Tensor: Predicted returns of shape (batch_size, prediction_horizon).
        """
        pred: torch.Tensor = self.net(latent)
        return pred


class AuxiliaryLoss:
    """Auxiliary loss combiner for joint training.

    Combines the RL loss with the auxiliary prediction loss.

    Args:
        prediction_head (ReturnPredictionHead): The auxiliary prediction head.
        aux_weight (float): Weight for the auxiliary loss (default: 0.1).
        loss_fn (nn.Module): Loss function for the auxiliary task (default: MSE).
    """

    def __init__(
        self,
        prediction_head: ReturnPredictionHead,
        aux_weight: float = 0.1,
        loss_fn: nn.Module | None = None,
    ) -> None:
        """Store the prediction head, the auxiliary weight, and the auxiliary loss.

        Args:
            prediction_head: Head that maps the latent to predicted returns.
            aux_weight: Multiplier applied to the auxiliary loss before it is added to the RL loss.
            loss_fn: Loss between predicted and target returns. Defaults to ``nn.MSELoss``.
        """
        super().__init__()
        self.prediction_head = prediction_head
        self.aux_weight = aux_weight
        self.loss_fn = loss_fn if loss_fn is not None else nn.MSELoss()

    def __call__(
        self,
        rl_loss: torch.Tensor,
        latent: torch.Tensor,
        target_returns: torch.Tensor,
    ) -> torch.Tensor:
        """Add the weighted auxiliary return-prediction loss to the RL loss.

        Args:
            rl_loss (torch.Tensor): The primary RL loss.
            latent (torch.Tensor): Latent representation of shape (batch_size, latent_dim).
            target_returns (torch.Tensor): Target returns of shape (batch_size, prediction_horizon).

        Returns:
            torch.Tensor: Combined loss = RL loss + aux_weight * auxiliary loss.
        """
        pred_returns: torch.Tensor = self.prediction_head(latent)
        aux_loss: torch.Tensor = self.loss_fn(pred_returns, target_returns)
        total_loss: torch.Tensor = rl_loss + self.aux_weight * aux_loss

        return total_loss


class CumulativeReturnPredictor:
    """Helper class to compute cumulative returns for auxiliary training.

    This class computes the cumulative return over the next N bars
    from the current state, which can be used as the target for
    the auxiliary prediction head. The targets look forward in time, so they
    are labels only and must never be fed back as model inputs.

    Args:
        horizon (int): Number of bars ahead to compute cumulative return for.
    """

    def __init__(self, horizon: int = 5) -> None:
        """Store the target horizon.

        Args:
            horizon: Largest number of future bars included in the targets.
        """
        self.horizon = horizon

    def compute_targets(self, returns: torch.Tensor) -> torch.Tensor:
        """Compute forward cumulative-return targets for every horizon up to ``horizon``.

        The target at position ``t`` and horizon ``h`` is the sum of returns over bars
        ``t+1`` through ``t+h``, inclusive. Horizons longer than the sequence are skipped, and
        positions without a full future window are dropped, so the output has shape
        ``(batch, max(seq_len - horizon, 0), min(horizon, seq_len))``.

        Args:
            returns (torch.Tensor): Per-bar returns of shape (batch_size, seq_len).

        Returns:
            torch.Tensor: Cumulative-return targets of shape
                (batch_size, max(seq_len - horizon, 0), min(horizon, seq_len)). The last axis indexes the horizon.

        Raises:
            ValueError: If no horizon can be computed, because ``horizon`` is below 1 or the
                sequence is empty.
        """
        batch_size, seq_len = returns.shape

        cum_returns = torch.cumsum(returns, dim=1)

        targets = []
        for h in range(1, self.horizon + 1):
            if seq_len >= h:
                target_h = cum_returns[:, h:] - cum_returns[:, :-h]
                targets.append(target_h)

        min_len = min(t.shape[1] for t in targets)
        padded_targets = [t[:, :min_len] for t in targets]
        result = torch.stack(padded_targets, dim=-1)

        return result


class EntropyBonus:
    """Entropy-based exploration bonus for RL policies.

    Adds an entropy bonus to the reward to encourage the policy to
    maintain diversity in its action distribution. This is particularly
    useful for continuous action spaces where the policy might converge
    to a deterministic solution.

    The bonus is the entropy of the action distribution, multiplied by ``entropy_coef``
    and divided by ``temperature``. It is not negated here. ``JointEntropyLoss`` subtracts it
    from the loss.

    Args:
        action_dim (int): Dimension of the action space.
        entropy_coef (float): Weight for the entropy bonus (default: 0.01).
        temperature (float): Temperature parameter for the softmax (default: 1.0).
    """

    def __init__(
        self,
        action_dim: int = 1,
        entropy_coef: float = 0.01,
        temperature: float = 1.0,
    ) -> None:
        """Store the action dimension, the entropy coefficient, and the temperature.

        Args:
            action_dim: Action-vector width. Stored only; the computations sum over the last
                dimension of their inputs.
            entropy_coef: Multiplier applied to the entropy.
            temperature: Divisor applied to the scaled entropy.
        """
        self.action_dim = action_dim
        self.entropy_coef = entropy_coef
        self.temperature = temperature

    def __call__(self, log_probs: torch.Tensor) -> torch.Tensor:
        """Compute the entropy bonus of a discrete distribution from its log probabilities.

        The entropy is ``-sum(p * log p)`` over the last dimension, with ``p = exp(log_probs)``.

        Args:
            log_probs (torch.Tensor): Log probabilities of actions of shape (batch_size, action_dim).

        Returns:
            torch.Tensor: Entropy bonus of shape (batch_size,).
        """
        probs = torch.exp(log_probs)
        entropy = -torch.sum(probs * log_probs, dim=-1)

        bonus = self.entropy_coef * entropy / self.temperature

        return bonus

    def from_action_distribution(self, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        """Compute the entropy bonus of a diagonal Gaussian from its log standard deviation.

        For a Gaussian distribution, the entropy is:
        H = 0.5 * log(2 * pi * e * sigma^2) = 0.5 * (1 + log(2 * pi) + 2 * log(sigma)).
        The entropy does not depend on the mean, so ``mean`` is not used.

        Args:
            mean (torch.Tensor): Mean of the Gaussian distribution of shape (batch_size, action_dim).
                Not read.
            log_std (torch.Tensor): Log of the standard deviation, not the standard deviation itself,
                of shape (batch_size, action_dim). It enters the formula as ``2 * log_std``.

        Returns:
            torch.Tensor: Entropy bonus of shape (batch_size,), summed over action dimensions.
        """
        log_2pi = torch.log(torch.tensor(2.0 * math.pi, device=log_std.device, dtype=log_std.dtype))
        entropy = 0.5 * (1 + log_2pi + 2 * log_std)

        entropy = torch.sum(entropy, dim=-1)
        bonus = self.entropy_coef * entropy / self.temperature

        return bonus


class JointEntropyLoss:
    """Combined RL loss with entropy regularization.

    Subtracts an entropy bonus from the RL loss, so a more spread-out action distribution
    lowers the total loss.

    Args:
        entropy_bonus (EntropyBonus): The entropy bonus calculator.
    """

    def __init__(self, entropy_bonus: EntropyBonus) -> None:
        """Store the entropy bonus calculator.

        Args:
            entropy_bonus: Calculator that maps distribution inputs to a per-sample bonus.
        """
        self.entropy_bonus = entropy_bonus

    def __call__(
        self,
        rl_loss: torch.Tensor,
        log_probs: torch.Tensor | None = None,
        mean: torch.Tensor | None = None,
        log_std: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Subtract the entropy bonus from the RL loss.

        The bonus is chosen in this order. Log-probabilities take precedence when given. A Gaussian
        bonus is used when both ``mean`` and ``log_std`` are given, and ``mean`` is only a presence
        check. Otherwise the bonus is zero.

        Args:
            rl_loss (torch.Tensor): The primary RL loss.
            log_probs (torch.Tensor | None): Log probabilities ``(batch_size, action_dim)`` for discrete actions.
            mean (torch.Tensor | None): Gaussian mean. Used only to select the Gaussian branch.
            log_std (torch.Tensor | None): Log standard deviation ``(batch_size, action_dim)`` for Gaussian actions.

        Returns:
            torch.Tensor: Combined loss = RL loss - entropy bonus. With no distribution inputs the bonus
                is zeros of shape ``(rl_loss.shape[0],)``, so ``rl_loss`` needs a leading dimension.
        """
        if log_probs is not None:
            entropy_bonus = self.entropy_bonus(log_probs)
        elif mean is not None and log_std is not None:
            entropy_bonus = self.entropy_bonus.from_action_distribution(mean, log_std)
        else:
            entropy_bonus = torch.zeros(rl_loss.shape[0], device=rl_loss.device)

        # Subtract: entropy is a reward to maximize, so higher entropy lowers the loss.
        total_loss = rl_loss - entropy_bonus

        return total_loss
