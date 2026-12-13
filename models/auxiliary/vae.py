"""Variational autoencoder over a pre-NY bar window, producing a daily context embedding.

The VAE compresses a fixed-length sequence of 5-minute bars (default 186 bars, the
broker-local pre-NY window 01:05-16:29) into a latent vector ``z`` of width 16 by default.
Training lives in ``training.runner.vae`` and uses a sum-reduced MSE reconstruction loss
plus KL divergence, with no labels. Downstream, ``learning.rl.vae_extractor`` uses the
encoder as a feature extractor and freezes it by default.

The encoder is a stack of strided 1D convolutions. The decoder mirrors it with transposed
convolutions. Each bar has ``n_features`` columns, five by default: OHLC and tick-count
volume, which is ``TICKVOL`` renamed to ``volume``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    """Strided 1D-CNN encoder that maps a bar window to the mean and log-variance of a latent Gaussian.

    Args:
        seq_len (int): Number of bars in each input sequence.
        n_features (int): Number of features per bar (5 for OHLC plus tick-count volume).
        latent_dim (int): Dimension of the latent space (default: 16).
        channels (tuple[int, ...]): Output channels of each Conv1d layer, in order.
        kernel_size (int): Kernel width of each Conv1d layer. Padding is ``kernel_size // 2``.
        stride (int): Stride of each Conv1d layer.
    """

    def __init__(
        self,
        seq_len: int = 186,
        n_features: int = 5,
        latent_dim: int = 16,
        channels: tuple[int, ...] = (64, 32, 16),
        kernel_size: int = 3,
        stride: int = 2,
    ) -> None:
        """Build the Conv1d-ReLU stack and the two linear heads for ``mu`` and ``log_var``.

        Args:
            seq_len: Number of bars in each input sequence. Determines the flattened size.
            n_features: Features per bar, which is the first Conv1d layer's input channel count.
            latent_dim: Width of ``mu`` and of ``log_var``.
            channels: Output channels of each Conv1d layer, in order.
            kernel_size: Kernel width of each Conv1d layer.
            stride: Stride of each Conv1d layer.
        """
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim

        layers: list[nn.Module] = []
        in_channels = n_features
        for out_channels in channels:
            layers.append(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                )
            )
            layers.append(nn.ReLU())
            in_channels = out_channels

        self.encoder_cnn = nn.Sequential(*layers)

        self._flattened_size = self._calculate_flattened_size(
            seq_len, n_features, channels, kernel_size, stride
        )

        self.fc_mu = nn.Linear(self._flattened_size, latent_dim)
        self.fc_logvar = nn.Linear(self._flattened_size, latent_dim)

    def _calculate_flattened_size(
        self,
        seq_len: int,
        n_features: int,
        channels: tuple[int, ...],
        kernel_size: int,
        stride: int,
    ) -> int:
        """Return the flattened CNN output width for the configured layers.

        Each layer's output length is ``(L + 2 * (kernel_size // 2) - kernel_size) // stride + 1``,
        which is the Conv1d output length for that padding.

        Args:
            seq_len: Number of bars in each input sequence.
            n_features: Unused. Kept so the signature matches the layer configuration.
            channels: Output channels of each Conv1d layer. Its length sets the number of layers.
            kernel_size: Kernel width of each Conv1d layer.
            stride: Stride of each Conv1d layer.

        Returns:
            Flattened width ``channels[-1] * L_out``, where ``L_out`` is the length after the last layer.
        """
        current_len = seq_len
        for _ in channels:
            current_len = (current_len + 2 * (kernel_size // 2) - kernel_size) // stride + 1
        return channels[-1] * current_len

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of bar windows into the latent Gaussian's parameters.

        The input is transposed to channel-first ``[batch, n_features, seq_len]`` before the convolutions.

        Args:
            x (torch.Tensor): Input of shape (batch_size, seq_len, n_features).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``mu`` and ``log_var``, each of shape (batch_size, latent_dim).
        """
        x = x.transpose(1, 2)

        h: torch.Tensor = self.encoder_cnn(x)

        h = h.flatten(start_dim=1)

        mu: torch.Tensor = self.fc_mu(h)
        log_var: torch.Tensor = self.fc_logvar(h)

        return mu, log_var


class VAEDecoder(nn.Module):
    """Transposed-1D-CNN decoder that maps a latent vector back to a bar window.

    For odd ``kernel_size``, each transposed layer multiplies the length by ``stride``, so the
    output is linearly interpolated to ``seq_len`` whenever the lengths differ.

    Args:
        seq_len (int): Number of bars in the output sequence.
        n_features (int): Number of features per bar (5 for OHLC plus tick-count volume).
        latent_dim (int): Dimension of the latent space (default: 16).
        channels (tuple[int, ...]): Channels of the decoder stack, in order. The reverse of the encoder.
        kernel_size (int): Kernel width of each transposed layer.
        stride (int): Stride of each transposed layer.
    """

    def __init__(
        self,
        seq_len: int = 186,
        n_features: int = 5,
        latent_dim: int = 16,
        channels: tuple[int, ...] = (16, 32, 64),
        kernel_size: int = 3,
        stride: int = 2,
    ) -> None:
        """Build the latent-to-sequence linear layer and the transposed Conv1d stack.

        The linear layer expands the latent to ``channels[0]`` channels over
        ``seq_len // 2 ** len(channels)`` steps. The stack has one transposed layer per entry of
        ``channels``, and the last one maps to ``n_features``.

        Args:
            seq_len: Number of bars in the output sequence.
            n_features: Features per bar, which is the final layer's output channel count.
            latent_dim: Width of the latent input.
            channels: Channels of the decoder stack, in order.
            kernel_size: Kernel width of each transposed layer.
            stride: Stride of each transposed layer.
        """
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim

        self.fc = nn.Linear(latent_dim, channels[0] * (seq_len // (2 ** len(channels))))

        layers: list[nn.Module] = []
        in_channels = channels[0]
        for _i, out_channels in enumerate(channels[1:]):
            layers.append(
                nn.ConvTranspose1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                    output_padding=stride - 1,
                )
            )
            layers.append(nn.ReLU())
            in_channels = out_channels

        layers.append(
            nn.ConvTranspose1d(
                in_channels=in_channels,
                out_channels=n_features,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                output_padding=stride - 1,
            )
        )

        self.decoder_cnn = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors into bar windows.

        The decoder output is channel-first ``[batch, n_features, length]`` internally, then
        transposed back to ``[batch, seq_len, n_features]``.

        Args:
            z (torch.Tensor): Latent vectors of shape (batch_size, latent_dim).

        Returns:
            torch.Tensor: Reconstructed sequence of shape (batch_size, seq_len, n_features).
        """
        h = self.fc(z)
        h = h.unsqueeze(-1)

        # Batch size is explicit; -1 is reserved for the time axis.
        c = self.decoder_cnn[0].in_channels
        h = h.reshape(h.size(0), c, -1)

        x_recon: torch.Tensor = self.decoder_cnn(h)

        # Transposed convs rarely land on seq_len exactly (184 for 186 by default), so resample to it.
        if x_recon.size(2) != self.seq_len:
            x_recon = F.interpolate(x_recon, size=self.seq_len, mode="linear", align_corners=True)

        x_recon = x_recon.transpose(1, 2)

        return x_recon


class VAE(nn.Module):
    """Variational autoencoder pairing ``VAEEncoder`` with ``VAEDecoder`` for a daily context embedding.

    The latent ``z`` is intended to summarize a day's pre-NY context. Training uses a
    sum-reduced MSE reconstruction loss and KL divergence, owned by
    ``training.runner.vae``. ``learning.rl.vae_extractor`` can freeze the encoder and use it
    as a feature extractor.

    Args:
        seq_len (int): Number of bars in each sequence.
        n_features (int): Number of features per bar (5 for OHLC plus tick-count volume).
        latent_dim (int): Dimension of the latent space (default: 16).
        encoder_channels (tuple[int, ...]): Output channels of each encoder Conv1d layer.
        decoder_channels (tuple[int, ...]): Channels of the decoder stack.
        kernel_size (int): Kernel width of each convolution layer.
        stride (int): Stride of each convolution layer.
    """

    def __init__(
        self,
        seq_len: int = 186,
        n_features: int = 5,
        latent_dim: int = 16,
        encoder_channels: tuple[int, ...] = (64, 32, 16),
        decoder_channels: tuple[int, ...] = (16, 32, 64),
        kernel_size: int = 3,
        stride: int = 2,
    ) -> None:
        """Build the encoder and decoder with matching ``seq_len``, ``n_features``, and ``latent_dim``.

        Args:
            seq_len: Number of bars in each sequence.
            n_features: Features per bar.
            latent_dim: Dimension of the latent space.
            encoder_channels: Output channels of each encoder Conv1d layer, in order.
            decoder_channels: Channels of the decoder stack, in order.
            kernel_size: Kernel width of each convolution layer.
            stride: Stride of each convolution layer.
        """
        super().__init__()
        self.encoder = VAEEncoder(
            seq_len=seq_len,
            n_features=n_features,
            latent_dim=latent_dim,
            channels=encoder_channels,
            kernel_size=kernel_size,
            stride=stride,
        )
        self.decoder = VAEDecoder(
            seq_len=seq_len,
            n_features=n_features,
            latent_dim=latent_dim,
            channels=decoder_channels,
            kernel_size=kernel_size,
            stride=stride,
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input sequences to the latent Gaussian's parameters.

        Args:
            x (torch.Tensor): Input sequences of shape (batch_size, seq_len, n_features).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``mu`` and ``log_var``, each of shape (batch_size, latent_dim).
        """
        mu: torch.Tensor
        log_var: torch.Tensor
        mu, log_var = self.encoder(x)
        return mu, log_var

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors into reconstructed sequences.

        Args:
            z (torch.Tensor): Latent vectors of shape (batch_size, latent_dim).

        Returns:
            torch.Tensor: Reconstructed sequences of shape (batch_size, seq_len, n_features).
        """
        x_recon: torch.Tensor = self.decoder(z)
        return x_recon

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Sample ``z = mu + eps * exp(0.5 * log_var)`` with ``eps`` drawn from a standard normal.

        Sampling uses the global torch RNG, so results depend on its seed. Gradients flow
        through ``mu`` and ``log_var``.

        Args:
            mu (torch.Tensor): Mean of the latent Gaussian, shape (batch_size, latent_dim).
            log_var (torch.Tensor): Log-variance of the latent Gaussian, shape (batch_size, latent_dim).

        Returns:
            torch.Tensor: Sampled latent vectors of shape (batch_size, latent_dim).
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, sample ``z`` with reparameterization, and decode.

        Args:
            x (torch.Tensor): Input sequences of shape (batch_size, seq_len, n_features).

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Reconstructed sequences of shape
            (batch_size, seq_len, n_features), then ``mu`` and ``log_var`` of shape (batch_size, latent_dim).
        """
        mu: torch.Tensor
        log_var: torch.Tensor
        mu, log_var = self.encode(x)
        z: torch.Tensor = self.reparameterize(mu, log_var)
        x_recon: torch.Tensor = self.decode(z)
        return x_recon, mu, log_var
