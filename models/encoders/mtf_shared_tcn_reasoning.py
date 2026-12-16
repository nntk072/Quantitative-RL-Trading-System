"""Shared-weight TCN alternative for nine-stream MTF reasoning."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from models.encoders.mtf_efficiency_components import (
    MTFReasoningOutput,
    batch_mask,
    observation_streams,
)
from models.encoders.tcn import _TemporalBlock


class _SharedTCNCore(nn.Module):
    """One temporal core applied to the M1 and grouped HTF batches."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        channels: tuple[int, ...],
        kernel_size: int,
        dropout: float,
    ) -> None:
        """Build the causal TCN stack and its latent projection.

        Block ``i`` dilates by ``2**i``.

        Args:
            input_dim: Input channel count, which is the adapter output width.
            latent_dim: Width of the projected latent taken from the last position.
            channels: Output width of each block, in order.
            kernel_size: Temporal convolution kernel width.
            dropout: Dropout probability inside each block.

        Raises:
            ValueError: If ``channels`` is empty.
        """
        super().__init__()
        if not channels:
            raise ValueError("channels must contain at least one width")
        self.channels = tuple(channels)
        self.tcn = nn.Sequential(
            *(
                _TemporalBlock(
                    input_dim if index == 0 else self.channels[index - 1],
                    out_channels,
                    kernel_size,
                    2**index,
                    dropout,
                )
                for index, out_channels in enumerate(self.channels)
            )
        )
        self.proj = nn.Linear(self.channels[-1], latent_dim)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode a masked stream batch through the causal TCN.

        Args:
            seq: Adapted stream values ``[batch, time, adapter_dim]``. Padded steps must already be zero.
            mask: Boolean validity mask ``[batch, time]``. Padded steps are re-zeroed after every block.

        Returns:
            Tensor ``[batch, latent_dim]``: the projection of the last position.
        """
        hidden = seq.transpose(1, 2)
        valid = mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(1)
        # Re-zero after each conv stage and residual: conv1.bias would otherwise leak through conv2 from left padding.
        for block in self.tcn:
            hidden = block.forward_masked(hidden, valid)  # type: ignore[operator]
        return cast(torch.Tensor, self.proj(hidden[:, :, -1]))


class SharedTCNMTFReasoningEncoder(MTFReasoningOutput):
    """Nine-stream MTF encoder with per-stream adapters feeding one shared causal TCN core.

    The M1 stream runs through the core alone. The eight higher-timeframe streams are
    left-padded to the longest of their windows, so they align at the latest step, and run
    through the same core as one batch. The nine tokens then go through cross-timeframe
    attention.
    """

    encoder_id = "mtf_shared_tcn_reasoning"

    def __init__(
        self,
        observation_space: Any,
        latent_dim: int = 128,
        channels: tuple[int, ...] = (128, 128, 256, 256),
        kernel_size: int = 3,
        dropout: float = 0.1,
        account_dim: int | None = None,
        attention_heads: int = 4,
        feedforward_dim: int = 256,
        adapter_dim: int = 64,
    ) -> None:
        """Build the per-stream adapters, the shared TCN core, and the attention head.

        Args:
            observation_space: Dict observation space with all nine M1+HTF ``seq``/``seq_mask``
                pairs and ``account``.
            latent_dim: Width of each stream token and of the pooled market vector.
            channels: Output width of each block in the shared TCN core.
            kernel_size: Temporal convolution kernel width in the shared core.
            dropout: Dropout probability in the shared core and the attention layer.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
            attention_heads: Number of attention heads. Must divide ``latent_dim``.
            feedforward_dim: Feed-forward width of the attention layer.
            adapter_dim: Output width of each per-stream adapter, which is the shared core's
                input width.

        Raises:
            ValueError: If ``adapter_dim`` is below 1, if ``channels`` is empty, or if
                ``latent_dim`` is not divisible by ``attention_heads``.
        """
        if adapter_dim < 1:
            raise ValueError("adapter_dim must be positive")
        super().__init__(
            observation_space,
            latent_dim=latent_dim,
            account_dim=account_dim,
            attention_heads=attention_heads,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
        )
        self.streams = observation_streams(observation_space)
        self.adapter_dim = adapter_dim
        self.branch_count = len(self.streams)
        self.shared_core = True
        self.adapters = nn.ModuleList(
            nn.Linear(feature_count, adapter_dim) for _, _, _, feature_count in self.streams
        )
        self.temporal_core = _SharedTCNCore(
            adapter_dim, latent_dim, tuple(channels), kernel_size, dropout
        )
        self.channels = tuple(channels)
        self.kernel_size = kernel_size

    @property
    def encoder_provenance(self) -> dict[str, Any]:
        """Describe the shared-core architecture for checkpoint provenance.

        Returns:
            Dict with ``encoder_id``, ``adapter_width``, ``branch_count``, ``shared_core``,
            ``token_dim``, ``latent_dim``, ``attention_heads``, ``attention_feedforward_dim``,
            and ``htf_summary_type`` (``"shared_causal_tcn"``).
        """
        return {
            "encoder_id": self.encoder_id,
            "adapter_width": self.adapter_dim,
            "branch_count": self.branch_count,
            "shared_core": self.shared_core,
            "token_dim": self.latent_dim,
            "latent_dim": self.latent_dim,
            "attention_heads": self.attention_heads,
            "attention_feedforward_dim": self.feedforward_dim,
            "htf_summary_type": "shared_causal_tcn",
        }

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode the nine streams through the shared core and attend over their tokens.

        Each stream's input and adapter output are zeroed on padded steps, so the adapter bias
        never reaches them. A stream is valid for a row when its mask has at least one valid step.

        Args:
            observations: Mapping with each stream's ``seq`` ``[batch, time, features]`` and
                ``seq_mask`` ``[batch, time]`` pair, plus ``account`` ``[batch, account_dim]``.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the pooled cross-timeframe latent
            followed by the account embedding.
        """
        adapted: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for adapter, (seq_key, mask_key, _, _) in zip(self.adapters, self.streams, strict=True):
            seq = observations[seq_key]
            mask = batch_mask(observations[mask_key], seq.shape[0], seq.shape[1]).to(seq.device)
            # Zero padded inputs and outputs so the adapter bias never reaches padded steps.
            valid_rows = mask.unsqueeze(-1)
            clean_seq = torch.where(valid_rows, seq, torch.zeros_like(seq))
            values = adapter(clean_seq)
            values = torch.where(valid_rows, values, torch.zeros_like(values))
            adapted.append(values)
            masks.append(mask)

        m1_token = self.temporal_core(adapted[0], masks[0])
        htf_values = adapted[1:]
        htf_masks = masks[1:]
        max_length = max(value.shape[1] for value in htf_values)
        padded_values = [
            F.pad(value, (0, 0, max_length - value.shape[1], 0)) for value in htf_values
        ]
        padded_masks = [
            F.pad(mask, (max_length - mask.shape[1], 0), value=False) for mask in htf_masks
        ]
        batch_size = m1_token.shape[0]
        grouped_values = torch.stack(padded_values, dim=1).reshape(
            batch_size * len(htf_values), max_length, self.adapter_dim
        )
        grouped_masks = torch.stack(padded_masks, dim=1).reshape(
            batch_size * len(htf_masks), max_length
        )
        grouped_tokens = self.temporal_core(grouped_values, grouped_masks).reshape(
            batch_size, len(htf_values), self.latent_dim
        )
        tokens = torch.cat((m1_token[:, None, :], grouped_tokens), dim=1)
        valid = torch.stack([mask.any(dim=1) for mask in masks], dim=1)
        return self.finish(tokens, valid, observations["account"])


__all__ = ["SharedTCNMTFReasoningEncoder"]
