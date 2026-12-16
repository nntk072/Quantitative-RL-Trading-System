"""Shared helpers for the efficient M1+HTF reasoning encoders."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch
from torch import nn

from models.encoders.mtf import _MTF_STREAMS
from models.encoders.sequence_encoder_components import (
    ACCOUNT_EMB_DIM,
    AccountMLP,
    BaseFeaturesExtractor,
    _resolve_account_dim,
)

_TIMEFRAME_IDS = {
    "seq": 0,
    "seq_m3": 1,
    "seq_m5": 2,
    "seq_m10": 3,
    "seq_m15": 4,
    "seq_m30": 5,
    "seq_h1": 6,
    "seq_h4": 7,
    "seq_d1": 8,
}


def observation_streams(observation_space: Any) -> tuple[tuple[str, str, int, int], ...]:
    """Return the ordered M1+HTF stream contract declared by a Dict observation space.

    Args:
        observation_space: Dict observation space that must hold every ``seq``/``seq_mask``
            pair in ``_MTF_STREAMS`` and an ``account`` key.

    Returns:
        Tuple of ``(seq_key, mask_key, window, features)`` entries in ``_MTF_STREAMS`` order.

    Raises:
        TypeError: If the space is not a Dict, or a ``seq`` entry is not a 2-D ``(window, features)`` Box.
        ValueError: If a stream or its mask is missing, a mask shape differs from ``(window,)``,
            or ``account`` is missing.
    """
    spaces_map = getattr(observation_space, "spaces", None)
    if not isinstance(spaces_map, Mapping):
        raise TypeError("efficient MTF encoders require a Dict observation space")
    streams: list[tuple[str, str, int, int]] = []
    for seq_key, mask_key in _MTF_STREAMS:
        if seq_key not in spaces_map or mask_key not in spaces_map:
            raise ValueError(f"efficient MTF encoders require {seq_key} and {mask_key}")
        shape = getattr(spaces_map[seq_key], "shape", None)
        mask_shape = getattr(spaces_map[mask_key], "shape", None)
        if shape is None or len(shape) != 2:
            raise TypeError(f"{seq_key} must have a (window, features) shape")
        if mask_shape != (int(shape[0]),):
            raise ValueError(f"{mask_key} must match the {seq_key} window")
        streams.append((seq_key, mask_key, int(shape[0]), int(shape[1])))
    if "account" not in spaces_map:
        raise ValueError("efficient MTF encoders require an account observation")
    return tuple(streams)


def batch_mask(mask: torch.Tensor, batch_size: int, timesteps: int) -> torch.Tensor:
    """Normalize a validity mask to a boolean ``[batch_size, timesteps]`` tensor.

    A 1-D mask is treated as one row, and a single-row mask is broadcast to ``batch_size``.

    Args:
        mask: Validity mask whose last dimension is the window length.
        batch_size: Expected batch size.
        timesteps: Expected window length.

    Returns:
        Boolean tensor of shape ``[batch_size, timesteps]``.

    Raises:
        ValueError: If the mask length differs from ``timesteps``, or its row count is neither
            ``batch_size`` nor a single broadcastable row.
    """
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if mask.shape[-1] != timesteps:
        raise ValueError(f"mask length {mask.shape[-1]} does not match window {timesteps}")
    if mask.shape[0] == 1 and batch_size > 1:
        mask = mask.expand(batch_size, -1)
    if mask.shape[0] != batch_size:
        raise ValueError("mask batch size does not match sequence batch size")
    return mask.to(dtype=torch.bool)


def latest_two_valid(
    values: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the latest and previous valid timesteps per row without a host sync.

    Rows with no valid timestep, or no earlier valid timestep, get zeros in the corresponding
    output. The row-wise indices are computed on the device, so no ``.item()`` call is made.

    Args:
        values: Sequence tensor ``[batch, time, features]``.
        mask: Boolean validity mask ``[batch, time]``. A 1-D mask is treated as one row.

    Returns:
        Tuple ``(last, previous, has_last)``: the features at the latest valid step
        ``[batch, features]``, the features at the step before it ``[batch, features]``,
        and a boolean ``[batch]`` tensor that is true where any step is valid.
    """
    batch, timesteps, _ = values.shape
    valid = batch_mask(mask, batch, timesteps).to(device=values.device)
    positions = torch.arange(timesteps, device=values.device).expand(batch, -1)
    last_positions = torch.where(valid, positions, -1)
    last_index = last_positions.max(dim=1).values
    has_last = last_index >= 0
    previous_positions = torch.where(valid & (positions < last_index[:, None]), positions, -1)
    previous_index = previous_positions.max(dim=1).values
    has_previous = previous_index >= 0
    last = values.gather(1, last_index.clamp_min(0)[:, None, None].expand(-1, 1, values.shape[-1]))
    previous = values.gather(
        1, previous_index.clamp_min(0)[:, None, None].expand(-1, 1, values.shape[-1])
    )
    last = last.squeeze(1) * has_last[:, None].to(values.dtype)
    previous = previous.squeeze(1) * has_previous[:, None].to(values.dtype)
    return last, previous, has_last


class MTFReasoningOutput(BaseFeaturesExtractor):
    """Common attention and account head for a fixed nine-stream MTF encoder."""

    def __init__(
        self,
        observation_space: Any,
        *,
        latent_dim: int,
        account_dim: int | None,
        attention_heads: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        """Build the timeframe embedding, one cross-timeframe attention layer, and the account embedding.

        Args:
            observation_space: Dict observation space with the nine M1+HTF streams and ``account``.
            latent_dim: Width of each timeframe token and of the pooled market vector.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
            attention_heads: Number of heads in the cross-timeframe attention.
            feedforward_dim: Feed-forward width of the attention layer.
            dropout: Dropout probability inside the attention layer.

        Raises:
            ValueError: If ``latent_dim`` is not divisible by ``attention_heads``.
        """
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        super().__init__(observation_space, features_dim=latent_dim + ACCOUNT_EMB_DIM)
        resolved_account_dim = _resolve_account_dim(observation_space, account_dim)
        self.latent_dim = latent_dim
        self.attention_heads = attention_heads
        self.feedforward_dim = feedforward_dim
        self.account_mlp = AccountMLP(resolved_account_dim)
        self.timeframe_embedding = nn.Embedding(len(_TIMEFRAME_IDS), latent_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=attention_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.cross_timeframe = nn.TransformerEncoder(
            layer, num_layers=1, enable_nested_tensor=False
        )
        self.market_norm = nn.LayerNorm(latent_dim)
        self.register_buffer(
            "timeframe_ids",
            torch.tensor(tuple(_TIMEFRAME_IDS.values()), dtype=torch.long),
            persistent=True,
        )

    def finish(
        self, tokens: torch.Tensor, valid: torch.Tensor, account: torch.Tensor
    ) -> torch.Tensor:
        """Attend across the nine timeframe tokens, pool over the valid ones, and add the account embedding.

        Args:
            tokens: Timeframe token embeddings ``[batch, 9, latent_dim]``, ordered as ``_TIMEFRAME_IDS``.
            valid: Boolean validity per token ``[batch, 9]``.
            account: Account vector ``[batch, account_dim]``.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the normalized pooled market vector
            followed by the account embedding.

        Raises:
            ValueError: If ``tokens`` is not ``[batch, 9, latent_dim]``, or ``valid`` is not ``[batch, 9]``.
        """
        if tokens.ndim != 3 or tokens.shape[1:] != (len(_TIMEFRAME_IDS), self.latent_dim):
            raise ValueError("MTF tokens must have shape (batch, 9, latent_dim)")
        if valid.shape != tokens.shape[:2]:
            raise ValueError("MTF validity mask must have shape (batch, 9)")
        # Attention cannot take a row with every token masked, so such rows attend to a zeroed M1 token.
        empty = ~valid.any(dim=1)
        tokens = torch.where(empty[:, None, None], torch.zeros_like(tokens), tokens)
        valid = valid.clone()
        valid[:, 0] = valid[:, 0] | empty
        tokens = tokens + self.timeframe_embedding(self.timeframe_ids).unsqueeze(0)
        attended = self.cross_timeframe(tokens, src_key_padding_mask=~valid)
        weights = valid.to(dtype=attended.dtype).unsqueeze(-1)
        pooled = (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = pooled * (~empty).to(dtype=pooled.dtype).unsqueeze(-1)
        market = cast(torch.Tensor, self.market_norm(pooled))
        return torch.cat((market, self.account_mlp(account)), dim=1)
