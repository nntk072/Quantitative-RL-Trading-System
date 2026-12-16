"""Causal temporal convolution encoders."""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn

from models.encoders.sequence_encoder_components import (
    ACCOUNT_DIM,
    ACCOUNT_EMB_DIM,
    AccountMLP,
    BaseFeaturesExtractor,
    Chomp1d,
    _encode_valid_suffix,
    _resolve_account_dim,
    _valid_lengths,
)


class _TemporalBlock(nn.Module):
    """Dilated causal conv block with residual connection and weight-norm."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        """Build two weight-normalized causal convolutions and an optional 1x1 residual projection.

        Args:
            n_in: Input channel count.
            n_out: Output channel count of both convolutions and of the block.
            kernel_size: Convolution kernel width.
            dilation: Dilation of both convolutions; the causal padding is ``(kernel_size - 1) * dilation``.
            dropout: Dropout probability applied after each ReLU.
        """
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.utils.parametrizations.weight_norm(
                nn.Conv1d(n_in, n_out, kernel_size, padding=padding, dilation=dilation)
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.utils.parametrizations.weight_norm(
                nn.Conv1d(n_out, n_out, kernel_size, padding=padding, dilation=dilation)
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the dilated causal stack and add its projected residual input.

        Args:
            x: Channel-first sequence tensor with shape ``[batch, channels, time]``.

        Returns:
            Tensor ``[batch, n_out, time]`` after the residual addition and ReLU.
        """
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return cast(torch.Tensor, self.relu(out + res))

    def forward_masked(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Apply the dilated causal stack while keeping padded timesteps zeroed between convs.

        Args:
            x: Channel-first sequence tensor with shape ``[batch, channels, time]``.
            valid: Broadcastable validity mask ``[batch, 1, time]`` (1 for valid, 0 for pad).

        Returns:
            Tensor ``[batch, n_out, time]`` with padded positions zeroed.
        """
        res = x if self.downsample is None else self.downsample(x)
        out = self.net[:4](x) * valid
        out = self.net[4:](out) * valid
        return cast(torch.Tensor, self.relu(out + res) * valid)


class LegacyTCNEncoderV1(BaseFeaturesExtractor):
    """Archived Sep-2026 TCN layout retained for explicit 4D checkpoint migration.

    This reproduces the pre-valid-window/account-embedding extractor: three
    convolution blocks and the normalized six-value account vector appended
    directly to the 128-value sequence latent. It is used only when loading a
    checkpoint declared as ``legacy4_no_exit_v1``.
    """

    def __init__(
        self,
        observation_space: Any,
        seq_len: int = 60,
        n_features: int = 64,
        latent_dim: int = 128,
        channels: tuple[int, ...] = (128, 128, 256),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        """Build the legacy TCN stack and the latent projection.

        The account slice width comes from the ``account`` entry of ``observation_space``
        when present, otherwise ``ACCOUNT_DIM``. The account vector is not embedded.

        Args:
            observation_space: Observation space that supplies the account width.
            seq_len: Bars per input window. Stored on the module; no layer is sized from it.
            n_features: Feature count per bar, which is the input width of the first block.
            latent_dim: Width of the projected latent taken from the last timestep.
            channels: Output width of each temporal block. Block ``i`` uses dilation ``2**i``.
            kernel_size: Convolution kernel width for every block.
            dropout: Dropout probability inside each block.
        """
        account_space = getattr(observation_space, "spaces", {}).get("account")
        account_dim = int(account_space.shape[0]) if account_space is not None else ACCOUNT_DIM
        super().__init__(observation_space, features_dim=latent_dim + account_dim)
        self.seq_len = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.tcn = nn.Sequential(
            *(
                _TemporalBlock(
                    n_features if index == 0 else channels[index - 1],
                    out_channels,
                    kernel_size,
                    2**index,
                    dropout,
                )
                for index, out_channels in enumerate(channels)
            )
        )
        self.proj = nn.Linear(channels[-1], latent_dim)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode the legacy sequence and account layout.

        Args:
            observations: Mapping with ``seq`` ``[batch, time, features]`` and
                ``account`` ``[batch, account_dim]``. ``seq_mask`` is not read, so
                left padding is convolved over.

        Returns:
            Tensor ``[batch, latent_dim + account_dim]``: the projected last-step latent
            followed by the raw account vector.
        """
        seq = observations["seq"]
        account = observations["account"]
        hidden = self.tcn(seq.transpose(1, 2))
        latent = cast(torch.Tensor, self.proj(hidden[:, :, -1]))
        return torch.cat((latent, account), dim=1)


class TCNEncoder(BaseFeaturesExtractor):
    """Dilated causal TCN that maps a sequence window to a latent vector.

    With ``L`` blocks and kernel width ``k``, the receptive field at the last step is
    ``1 + 2 * (k - 1) * (2**L - 1)`` bars, because each block holds two kernel-sized
    convolutions and block ``i`` dilates by ``2**i``. The default four-block stack
    spans 61 bars.

    Args:
        seq_len: Observation window length in bars.
        n_features: Number of input features per bar.
        latent_dim: Width of the encoded sequence representation.
        channels: Output width for each successive temporal convolution block.
        kernel_size: Width of each temporal convolution kernel.
        dropout: Dropout probability inside each temporal block.
        account_dim: Expected account width, validated against the observation space.
            ``None`` infers the width from the observation space.
    """

    def __init__(
        self,
        observation_space: Any,
        seq_len: int = 60,
        n_features: int = 64,
        latent_dim: int = 128,
        channels: tuple[int, ...] = (128, 128, 256, 256),
        kernel_size: int = 3,
        dropout: float = 0.1,
        account_dim: int | None = None,
    ) -> None:
        """Build the TCN stack, the account embedding, and the latent projection.

        Args:
            observation_space: Dict observation space with a 1-D ``account`` Box.
            seq_len: Bars per input window. Stored on the module; no layer is sized from it.
            n_features: Feature count per bar, which is the input width of the first block.
            latent_dim: Width of the projected latent from the last valid timestep.
            channels: Output width of each temporal block. Block ``i`` uses dilation ``2**i``.
            kernel_size: Convolution kernel width for every block.
            dropout: Dropout probability inside each block.
            account_dim: Expected account width, validated against the observation space.
                ``None`` infers the width from the observation space.
        """
        super().__init__(observation_space, features_dim=latent_dim + ACCOUNT_EMB_DIM)
        self.seq_len = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.channels = tuple(int(channel) for channel in channels)
        self.kernel_size = kernel_size
        self.dilations = tuple(2**i for i in range(len(self.channels)))
        resolved_account_dim = _resolve_account_dim(observation_space, account_dim)
        self.account_mlp = AccountMLP(resolved_account_dim)

        tcn_layers: list[nn.Module] = []
        for i, out_ch in enumerate(self.channels):
            in_ch = n_features if i == 0 else self.channels[i - 1]
            tcn_layers.append(
                _TemporalBlock(in_ch, out_ch, kernel_size, self.dilations[i], dropout)
            )
        self.tcn = nn.Sequential(*tcn_layers)
        self.proj = nn.Linear(self.channels[-1], latent_dim)

    @property
    def receptive_field(self) -> int:
        """Bars visible at the last timestep for the configured kernel and dilations.

        Returns:
            Receptive field in bars: ``1 + 2 * (kernel_size - 1) * sum(dilations)``.
        """
        return int(1 + 2 * (self.kernel_size - 1) * sum(self.dilations))

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode sequence and account observations with a temporal convolutional network.

        Each row is convolved over its valid suffix only, so left padding never enters the
        convolution. The latent is read at the last valid timestep.

        Args:
            observations: Mapping with ``seq`` ``[batch, time, features]`` and
                ``account`` ``[batch, account_dim]``. An optional ``seq_mask`` marks real timesteps.

        Returns:
            Tensor ``[batch, latent_dim + ACCOUNT_EMB_DIM]``: the latent followed by the account embedding.
        """
        seq = observations["seq"]
        account = observations["account"]
        lengths = _valid_lengths(seq, observations)

        def _encode(valid: torch.Tensor) -> torch.Tensor:
            """Encode one group of valid suffixes into latent vectors.

            Args:
                valid: Valid suffixes ``[rows, length, features]``, all of one length.

            Returns:
                Latent vectors ``[rows, latent_dim]``.
            """
            hidden = self.tcn(valid.transpose(1, 2))
            return cast(torch.Tensor, self.proj(hidden[:, :, -1]))

        latent = _encode_valid_suffix(seq, lengths, _encode)
        return torch.cat([latent, self.account_mlp(account)], dim=1)
