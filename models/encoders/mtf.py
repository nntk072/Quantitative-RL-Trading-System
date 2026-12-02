"""Multi-timeframe causal convolution encoder."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch
import torch.nn as nn

from models.encoders.sequence_encoder_components import (
    ACCOUNT_EMB_DIM,
    AccountMLP,
    BaseFeaturesExtractor,
    _resolve_account_dim,
    _valid_lengths,
)

_AVAILABLE_MTF_TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")

_MTF_STREAMS: tuple[tuple[str, str], ...] = (("seq", "seq_mask"),) + tuple(
    (f"seq_{timeframe.lower()}", f"mask_{timeframe.lower()}")
    for timeframe in _AVAILABLE_MTF_TIMEFRAMES
    if timeframe != "M1"
)


class _Chomp2d(nn.Module):
    """Trim right-side width padding to preserve causal output length."""

    def __init__(self, chomp_size: int) -> None:
        """Initialize _Chomp2d with right-side trim width.

        Args:
            chomp_size: Number of trailing time elements to trim.
        """
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trim trailing causal padding along the time width axis.

        Args:
            x: 4D activation tensor of shape ``(B, C, 1, W)``.

        Returns:
            Causally trimmed 4D tensor.
        """
        return x if self.chomp_size == 0 else x[:, :, :, : -self.chomp_size]


def _upgrade_legacy_conv1d_state_dict(
    _module: nn.Module,
    state_dict: dict[str, Any],
    prefix: str,
    local_metadata: dict[str, Any],
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """Unsqueeze legacy 3D Conv1d weights to 4D (1, K) Conv2d weights on load.

    Args:
        _module: Target module receiving the state dict.
        state_dict: Mutable state dictionary being loaded.
        prefix: Key prefix for this module in ``state_dict``.
        local_metadata: Module serialization metadata.
        strict: Whether strict key matching is active.
        missing_keys: Accumulator for missing keys.
        unexpected_keys: Accumulator for unexpected keys.
        error_msgs: Accumulator for load error messages.
    """
    del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    for key in list(state_dict.keys()):
        if not key.startswith(prefix):
            continue
        tensor = state_dict[key]
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 3:
            state_dict[key] = tensor.unsqueeze(2)


class _CausalBlock2d(nn.Module):
    """Channels-last Conv2d (1, K) causal temporal block equivalent to 1D _TemporalBlock."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        """Initialize a causal 2D (1, K) temporal residual block.

        Args:
            n_in: Input channel count.
            n_out: Output channel count.
            kernel_size: Temporal convolution kernel width.
            dilation: Temporal dilation factor.
            dropout: Dropout probability.
        """
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.utils.parametrizations.weight_norm(
                nn.Conv2d(
                    n_in, n_out, (1, kernel_size), padding=(0, padding), dilation=(1, dilation)
                )
            ),
            _Chomp2d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.utils.parametrizations.weight_norm(
                nn.Conv2d(
                    n_out, n_out, (1, kernel_size), padding=(0, padding), dilation=(1, dilation)
                )
            ),
            _Chomp2d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv2d(n_in, n_out, (1, 1)) if n_in != n_out else None
        self.relu = nn.ReLU()
        self.register_load_state_dict_pre_hook(  # type: ignore[no-untyped-call]
            _upgrade_legacy_conv1d_state_dict
        )


class _CausalTCN(nn.Module):
    """One causal TCN. The last valid step is projected to ``latent_dim``."""

    def __init__(
        self,
        n_features: int,
        latent_dim: int,
        channels: tuple[int, ...] = (128, 128, 256, 256),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        """Initialize _CausalTCN and its owned state.

        Args:
            n_features: Number of feature columns in each observation.
            latent_dim: Number of dimensions in the learned latent representation.
            channels: Items supplied for the channels, in input order.
            kernel_size: Number specifying the kernel size for this operation.
            dropout: Numeric value used for the dropout.
        """
        super().__init__()
        dilations = tuple(2**i for i in range(len(channels)))
        layers: list[nn.Module] = []
        for i, out_ch in enumerate(channels):
            in_ch = n_features if i == 0 else channels[i - 1]
            layers.append(_CausalBlock2d(in_ch, out_ch, kernel_size, dilations[i], dropout))
        self.tcn = nn.Sequential(*layers)
        self.tcn.to(memory_format=torch.channels_last)
        self.proj = nn.Linear(channels[-1], latent_dim)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode each row's valid sequence suffix into its final latent state.

        Leading invalid steps are zeroed before every block. That gives each block the same
        zero left-padding a suffix-only run sees, without grouping rows by length or syncing.

        Args:
            seq: Batched timeframe features with shape ``[batch, time, features]``.
            mask: Valid-timestep mask aligned with ``seq``.

        Returns:
            One ``latent_dim`` vector per batch row.
        """
        lengths = _valid_lengths(seq, {"seq_mask": mask})
        steps = seq.shape[1]
        starts = steps - lengths
        is_valid = torch.arange(steps, device=seq.device).unsqueeze(0) >= starts.unsqueeze(1)
        target_dtype = (
            torch.get_autocast_dtype("cuda")
            if seq.is_cuda and torch.is_autocast_enabled("cuda")
            else seq.dtype
        )
        keep = is_valid.unsqueeze(1).unsqueeze(2).to(dtype=target_dtype)
        hidden = (
            seq.unsqueeze(1)
            .permute(0, 3, 1, 2)
            .to(dtype=target_dtype, memory_format=torch.channels_last)
            * keep
        )
        for block in self.tcn:
            temporal = cast(_CausalBlock2d, block)
            residual = hidden if temporal.downsample is None else temporal.downsample(hidden)
            hidden = temporal.net[:4](hidden) * keep
            hidden = temporal.net[4:](hidden) * keep
            hidden = temporal.relu(hidden + residual) * keep
        return cast(torch.Tensor, self.proj(hidden[:, :, 0, -1]))


class MTFEncoder(BaseFeaturesExtractor):
    """One causal TCN per configured timeframe window, fused to one latent.

    The account embedding is unchanged, so ``features_dim`` stays 160 and the
    actor and critic are the same heads used by ``TCNEncoder``.
    """

    def __init__(
        self,
        observation_space: Any,
        latent_dim: int = 128,
        channels: tuple[int, ...] = (128, 128, 256, 256),
        kernel_size: int = 3,
        dropout: float = 0.1,
        account_dim: int | None = None,
    ) -> None:
        """Initialize MTFEncoder and its owned state.

        Args:
            observation_space: Observation space used by the operation described above.
            latent_dim: Number of dimensions in the learned latent representation.
            channels: Items supplied for the channels, in input order.
            kernel_size: Number specifying the kernel size for this operation.
            dropout: Numeric value used for the dropout.
            account_dim: Account dim used by the operation described above.
        """
        super().__init__(observation_space, features_dim=latent_dim + ACCOUNT_EMB_DIM)
        spaces_map = getattr(observation_space, "spaces", None)
        if not isinstance(spaces_map, Mapping):
            raise TypeError("MTFEncoder requires a Dict observation space")
        self.latent_dim = latent_dim
        self.channels = tuple(int(channel) for channel in channels)
        self.dilations = tuple(2**i for i in range(len(self.channels)))
        self.kernel_size = kernel_size
        resolved_account_dim = _resolve_account_dim(observation_space, account_dim)
        self.account_mlp = AccountMLP(resolved_account_dim)
        self._keys = tuple(pair for pair in _MTF_STREAMS if pair[0] in spaces_map)
        if not self._keys or self._keys[0][0] != "seq":
            raise ValueError("MTFEncoder requires the M1 'seq' observation stream")
        self.branches = nn.ModuleList()
        for seq_key, mask_key in self._keys:
            if mask_key not in spaces_map:
                raise ValueError(f"missing mask observation for {seq_key}: {mask_key}")
            box = spaces_map[seq_key]
            shape = getattr(box, "shape", None)
            if shape is None or len(shape) < 2:
                raise TypeError(f"{seq_key} must be a Box")
            n_features = int(shape[1])
            self.branches.append(
                _CausalTCN(n_features, latent_dim, self.channels, kernel_size, dropout)
            )
        width = latent_dim * len(self._keys)
        self.fuse = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode aligned timeframe streams and account state into policy features.

        Args:
            observations: Mapping of timeframe sequences, masks, and account values.

        Returns:
            Fused timeframe latent concatenated with the account embedding.
        """
        parts = [
            branch(observations[seq_key], observations[mask_key])
            for branch, (seq_key, mask_key) in zip(self.branches, self._keys, strict=True)
        ]
        latent = self.fuse(torch.cat(parts, dim=1))
        return torch.cat([latent, self.account_mlp(observations["account"])], dim=1)
