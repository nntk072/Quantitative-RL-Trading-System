"""Shared mechanics for reusable sequence encoders.

Provides the causal ``Chomp1d`` trim, the account-vector embedding with its width check,
and the valid-suffix helpers that keep left padding out of every encoder.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
import torch.nn as nn

from decisioning.observation_state import BASE_ACCOUNT_DIM

ACCOUNT_DIM = BASE_ACCOUNT_DIM


ACCOUNT_EMB_DIM = 32


class Chomp1d(nn.Module):
    """Trim right-side convolution padding to preserve causal output length."""

    def __init__(self, chomp_size: int) -> None:
        """Store the number of rightmost time positions that ``forward`` removes.

        Args:
            chomp_size: Count of trailing time steps to drop. ``0`` makes ``forward`` an identity.
        """
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Remove right padding while preserving the causal convolution length.

        Args:
            x: Channel-first convolution output ``[batch, channels, time]`` with padded time dimension.

        Returns:
            Contiguous output with ``chomp_size`` rightmost positions removed.
        """
        return x if self.chomp_size == 0 else x[:, :, : -self.chomp_size].contiguous()


class BaseFeaturesExtractor(nn.Module):
    """Framework-neutral input/output contract for reusable encoders."""

    def __init__(self, observation_space: Any, features_dim: int) -> None:
        """Store the observation space and the feature width reported to the policy.

        Args:
            observation_space: Dict observation space the encoder is built for.
            features_dim: Width of the feature vector the extractor returns.
        """
        super().__init__()
        self.observation_space = observation_space
        self.features_dim = features_dim


def _resolve_account_dim(observation_space: Any, account_dim: int | None) -> int:
    """Return the account vector width declared by a Dict observation space.

    Args:
        observation_space: Observation space whose ``spaces["account"]`` entry is a 1-D Box.
        account_dim: Expected account width, or ``None`` to accept the observed width.

    Returns:
        Width of the ``account`` Box as an ``int``.

    Raises:
        TypeError: If the observation space is not a Dict, or ``account`` is missing or not a 1-D Box.
        ValueError: If ``account_dim`` is given and differs from the observed width.
    """
    observation_spaces = getattr(observation_space, "spaces", None)
    if not isinstance(observation_spaces, Mapping):
        raise TypeError("sequence encoders require a Dict observation space")
    account_space = observation_spaces.get("account")
    shape = getattr(account_space, "shape", None)
    if shape is None or len(shape) != 1:
        raise TypeError("observation space must contain a Box account vector")
    observed_dim = int(shape[0])
    if account_dim is not None and int(account_dim) != observed_dim:
        raise ValueError(
            f"account_dim {account_dim} does not match observation space width {observed_dim}"
        )
    return observed_dim


class AccountMLP(nn.Module):
    """Map normalized account values to a fixed embedding."""

    def __init__(self, account_dim: int = BASE_ACCOUNT_DIM) -> None:
        """Build the account embedding: Linear, LayerNorm, SiLU, Linear, all at ``ACCOUNT_EMB_DIM``.

        Args:
            account_dim: Width of the normalized account vector fed to the first Linear layer.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(account_dim, ACCOUNT_EMB_DIM),
            nn.LayerNorm(ACCOUNT_EMB_DIM),
            nn.SiLU(),
            nn.Linear(ACCOUNT_EMB_DIM, ACCOUNT_EMB_DIM),
        )

    def forward(self, account: torch.Tensor) -> torch.Tensor:
        """Map normalized account-state vectors to the fixed-width embedding.

        Args:
            account: Batched account observations with shape ``[batch, account_dim]``.

        Returns:
            Account embedding with shape ``[batch, ACCOUNT_EMB_DIM]``.
        """
        return cast(torch.Tensor, self.net(account))


def _valid_lengths(seq: torch.Tensor, observations: dict[str, torch.Tensor]) -> torch.Tensor:
    """Count real timesteps per row; a missing ``seq_mask`` means every row is full.

    A 1-D mask or a single-row mask is broadcast across the batch. Counts are clamped to
    ``[1, time]``, so an all-zero mask still yields one timestep.

    Args:
        seq: Sequence tensor ``[batch, time, features]``; only its shape is read.
        observations: Observation dict whose optional ``seq_mask`` entry marks real timesteps.

    Returns:
        ``long`` tensor ``[batch]`` of valid-step counts on the device of ``seq``.
    """
    batch, timesteps, _ = seq.shape
    mask = observations.get("seq_mask")
    if mask is None:
        return torch.full((batch,), timesteps, device=seq.device, dtype=torch.long)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if mask.shape[0] == 1 and batch > 1:
        mask = mask.expand(batch, -1)
    lengths = mask.to(device=seq.device, dtype=torch.float32).sum(dim=-1).to(dtype=torch.long)
    return lengths.clamp(min=1, max=timesteps)


def _normalized_valid_mask(
    seq: torch.Tensor, observations: dict[str, torch.Tensor]
) -> torch.Tensor | None:
    """Return a boolean ``[batch, time]`` mask with the last step valid, or ``None`` if unmasked.

    Args:
        seq: Sequence tensor ``[batch, time, features]``.
        observations: Observation mapping whose optional ``seq_mask`` marks valid timesteps.

    Returns:
        Boolean mask ``[batch, time]`` on ``seq.device`` with the final step forced ``True``
        (matching ``_valid_lengths(...).clamp(min=1)``), or ``None`` when ``seq_mask`` is absent.
    """
    mask = observations.get("seq_mask")
    if mask is None:
        return None
    batch, timesteps, _ = seq.shape
    valid = mask.to(device=seq.device) > 0.5
    if valid.ndim == 1:
        valid = valid.unsqueeze(0)
    if valid.shape[0] == 1 and batch > 1:
        valid = valid.expand(batch, -1)
    last_true = torch.ones((batch, 1), device=seq.device, dtype=torch.bool)
    if timesteps <= 1:
        return last_true
    return torch.cat((valid[:, :-1], last_true), dim=-1)


def _encode_valid_suffix(
    seq: torch.Tensor,
    lengths: torch.Tensor,
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Encode each row's valid suffix, grouping rows by length so padding is never encoded.

    Valid timesteps are the trailing ``length`` positions of each row, so left padding is
    excluded. ``encode_fn`` runs once per distinct length, and the outputs are restored to
    the original row order.

    Args:
        seq: Sequence tensor ``[batch, time, features]`` with left padding.
        lengths: Valid-step count per row, shape ``[batch]``.
        encode_fn: Encoder applied to a ``[rows, length, features]`` suffix. It must return a
            tensor whose first dimension is ``rows``.

    Returns:
        Encoder outputs for all rows, in the original batch order.
    """
    unique = torch.unique(lengths)
    if int(unique.numel()) == 1:
        length = int(unique[0].item())
        return encode_fn(seq[:, -length:, :])
    parts: list[torch.Tensor] = []
    rows: list[torch.Tensor] = []
    for length in unique.tolist():
        idx = torch.nonzero(lengths == int(length), as_tuple=False).flatten()
        parts.append(encode_fn(seq.index_select(0, idx)[:, -int(length) :, :]))
        rows.append(idx)
    stacked = torch.cat(parts, dim=0)
    row_index = torch.cat(rows, dim=0)
    order = torch.empty(row_index.shape[0], dtype=torch.long, device=row_index.device)
    order[row_index] = torch.arange(row_index.shape[0], device=row_index.device)
    return stacked.index_select(0, order)
