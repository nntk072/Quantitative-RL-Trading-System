"""Causal Transformer sequence encoder."""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn

from models.encoders.sequence_encoder_components import (
    ACCOUNT_EMB_DIM,
    AccountMLP,
    BaseFeaturesExtractor,
    _normalized_valid_mask,
    _resolve_account_dim,
)


class _PositionalEncoding(nn.Module):
    """Sinusoidal position embeddings held in a non-trainable buffer."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        """Precompute sine and cosine position vectors for up to ``max_len`` positions.

        Args:
            d_model: Embedding width. Must be even, because sine and cosine fill alternating columns.
            max_len: Number of positions precomputed. ``forward`` fails for longer sequences.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        """Add the registered sinusoidal position vectors to sequence tokens.

        Args:
            x: Token embeddings with shape ``[batch, time, d_model]``.
            positions: Optional per-element position index tensor ``[batch, time]`` used to
                index suffix-aligned positions without host-device synchronization.

        Returns:
            Position-encoded tokens with the same shape as ``x``.
        """
        pe = cast(torch.Tensor, self.pe)
        if positions is None:
            return x + pe[:, : x.size(1)]
        return x + pe[0, positions]


class TransformerEncoder(BaseFeaturesExtractor):
    """Causal Transformer encoder (standard PyTorch ``TransformerEncoderLayer``).

    An upper-triangular ``-inf`` mask makes each position attend only to ≤ t. Layers are
    pre-norm with GELU activations.

    Args:
        seq_len: Window length in bars used to precompute the causal mask. Longer windows
            are masked on demand.
        n_features: Number of input features per bar.
        latent_dim: Width of the encoded sequence representation.
        d_model: Width of the Transformer token embeddings. Must be divisible by ``nhead``
            and even.
        nhead: Number of attention heads per Transformer layer.
        num_layers: Number of stacked Transformer encoder layers.
        dim_feedforward: Width of the feed-forward network in each layer.
        dropout: Dropout probability used inside Transformer layers.
        account_dim: Expected account width, validated against the observation space.
            ``None`` infers the width from the observation space.
    """

    def __init__(
        self,
        observation_space: Any,
        seq_len: int = 60,
        n_features: int = 64,
        latent_dim: int = 128,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        account_dim: int | None = None,
    ) -> None:
        """Build the input projection, positional encoding, Transformer stack, and causal mask.

        The causal mask is registered as a persistent buffer, so ``seq_len`` is part of the
        saved state dict.

        Args:
            observation_space: Dict observation space with a 1-D ``account`` Box.
            seq_len: Window length in bars used to precompute the causal mask.
            n_features: Feature count per bar, which is the input width of the token projection.
            latent_dim: Width of the projected latent read at the last valid position.
            d_model: Token embedding width.
            nhead: Attention heads per layer; must divide ``d_model``.
            num_layers: Number of stacked Transformer encoder layers.
            dim_feedforward: Feed-forward width in each layer.
            dropout: Dropout probability inside each Transformer layer.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
        """
        super().__init__(observation_space, features_dim=latent_dim + ACCOUNT_EMB_DIM)
        self.seq_len = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        resolved_account_dim = _resolve_account_dim(observation_space, account_dim)
        self.account_mlp = AccountMLP(resolved_account_dim)

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = _PositionalEncoding(d_model, max_len=max(seq_len, 512))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.proj = nn.Linear(d_model, latent_dim)

        mask = torch.triu(torch.ones(seq_len, seq_len) * float("-inf"), diagonal=1)
        self.register_buffer("_causal_mask", mask)

    def _get_mask(self, t: int, device: torch.device) -> torch.Tensor:
        """Return the additive causal mask for a sequence of length ``t``.

        Args:
            t: Sequence length of the group being encoded.
            device: Device for a freshly built mask when ``t`` exceeds the precomputed size.

        Returns:
            Float tensor ``[t, t]`` that is ``0`` on and below the diagonal and ``-inf`` above it.
        """
        causal_mask = cast(torch.Tensor, self._causal_mask)
        if t <= causal_mask.size(0):
            return causal_mask[:t, :t]
        mask = torch.triu(torch.ones(t, t, device=device) * float("-inf"), diagonal=1)
        return mask

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode sequence and account observations with causal self-attention.

        Non-finite values in ``seq`` are replaced with ``0`` before encoding. Each row is
        encoded over its valid suffix only, and the latent is read at the last valid position.

        Args:
            observations: Mapping with ``seq`` ``[batch, time, features]`` and
                ``account`` ``[batch, account_dim]``. An optional ``seq_mask`` marks real timesteps.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the latent followed by the account embedding.
        """
        seq = torch.nan_to_num(observations["seq"], nan=0.0, posinf=0.0, neginf=0.0)
        account = observations["account"]
        valid_mask = _normalized_valid_mask(seq, observations)
        if valid_mask is None:
            hidden_in = self.pos_enc(self.input_proj(seq))
            causal = self._get_mask(hidden_in.size(1), hidden_in.device)
            hidden = self.transformer(hidden_in, mask=causal)
        else:
            batch, timesteps, _ = seq.shape
            positions = (valid_mask.to(torch.long).cumsum(dim=-1) - 1).clamp(min=0)
            valid_f = valid_mask.unsqueeze(-1).to(dtype=seq.dtype)
            hidden_in = self.pos_enc(self.input_proj(seq * valid_f), positions) * valid_f
            causal = self._get_mask(timesteps, seq.device)
            valid_key = valid_mask.unsqueeze(1)
            diag = torch.eye(timesteps, device=seq.device, dtype=torch.bool).unsqueeze(0)
            invalid_query = (~valid_mask).unsqueeze(2)
            allow = (valid_key & ~invalid_query) | (invalid_query & diag)
            causal_allow = causal.unsqueeze(0) == 0.0
            per_row_mask = torch.where(
                causal_allow & allow,
                torch.zeros((), device=seq.device, dtype=hidden_in.dtype),
                torch.full((), float("-inf"), device=seq.device, dtype=hidden_in.dtype),
            )
            attn_mask = (
                per_row_mask.unsqueeze(1)
                .expand(batch, self.nhead, timesteps, timesteps)
                .reshape(batch * self.nhead, timesteps, timesteps)
            )
            hidden = self.transformer(hidden_in, mask=attn_mask)
        latent = cast(torch.Tensor, self.proj(hidden[:, -1, :]))
        return torch.cat([latent, self.account_mlp(account)], dim=1)
