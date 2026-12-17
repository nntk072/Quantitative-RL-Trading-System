"""Small cross-timeframe attention model over causal per-timeframe TCN tokens."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from models.encoders.mtf import MTFEncoder


class MTFReasoningEncoder(MTFEncoder):
    """MTF encoder whose per-stream TCN tokens are mixed by one cross-timeframe attention layer.

    The stream branches are inherited from ``MTFEncoder``. The parent's concatenation
    projection is removed, and the pooled attention output replaces it.
    """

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
    ) -> None:
        """Build the inherited stream TCNs, a timeframe embedding, and one attention layer.

        Args:
            observation_space: Dict observation space with the M1 ``seq`` pair and any configured
                higher-timeframe pairs.
            latent_dim: Width of each stream token and of the pooled market vector.
            channels: Output width of each block in every stream's TCN.
            kernel_size: Temporal convolution kernel width.
            dropout: Dropout probability in the stream TCNs and the attention layer.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
            attention_heads: Number of attention heads. Must divide ``latent_dim``.
            feedforward_dim: Feed-forward width of the attention layer.

        Raises:
            ValueError: If ``latent_dim`` is not divisible by ``attention_heads``. The
                ``MTFEncoder`` checks also apply.
        """
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        super().__init__(
            observation_space,
            latent_dim=latent_dim,
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
            account_dim=account_dim,
        )
        # Cross-timeframe attention replaces the parent's concatenation projection.
        del self.fuse
        stream_order = {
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
        self._timeframe_ids = tuple(stream_order[seq_key] for seq_key, _ in self._keys)
        self.register_buffer(
            "_timeframe_id_tensor",
            torch.tensor(self._timeframe_ids, dtype=torch.long),
            persistent=False,
        )
        self.timeframe_embedding = nn.Embedding(len(stream_order), latent_dim)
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

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode each present timeframe stream and pool the attended tokens over valid streams.

        A stream is valid for a row when its mask has at least one valid timestep. Rows with
        no valid stream keep stream 0 valid, so attention always has one unmasked token.

        Args:
            observations: Mapping with each configured stream's ``seq`` ``[batch, time, features]``
                and ``seq_mask`` ``[batch, time]`` pair, plus ``account`` ``[batch, account_dim]``.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the pooled cross-timeframe latent
            followed by the account embedding.
        """
        tokens = torch.stack(
            [
                branch(observations[seq_key], observations[mask_key])
                for branch, (seq_key, mask_key) in zip(self.branches, self._keys, strict=True)
            ],
            dim=1,
        )
        valid = torch.stack(
            [observations[mask_key].sum(dim=1) > 0.0 for _, mask_key in self._keys],
            dim=1,
        )
        # Tensor ops only: branching on these masks would force a device sync.
        empty_rows = ~valid.any(dim=1)
        first_stream = torch.zeros_like(valid)
        first_stream[:, 0] = True
        valid = valid | (empty_rows.unsqueeze(1) & first_stream)
        tokens = torch.where(empty_rows[:, None, None], torch.zeros_like(tokens), tokens)
        tokens = tokens + self.timeframe_embedding(self._timeframe_id_tensor).unsqueeze(0)
        tokens = self.cross_timeframe(tokens, src_key_padding_mask=~valid)
        weights = valid.to(dtype=tokens.dtype).unsqueeze(-1)
        pooled = (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = pooled * (~empty_rows).to(dtype=pooled.dtype).unsqueeze(-1)
        market = self.market_norm(pooled)
        return torch.cat((market, self.account_mlp(observations["account"])), dim=1)


__all__ = ["MTFReasoningEncoder"]
