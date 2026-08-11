"""Unsupervised Autoencoder for anomaly detection via reconstruction error.

The encoder compresses a flow-feature vector into a low-dimensional
bottleneck; the decoder reconstructs it.  High reconstruction error
signals anomalous / previously-unseen traffic patterns.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """Symmetric feed-forward autoencoder.

    Architecture
    ------------
    Encoder: Input → [FC → BatchNorm → ReLU] × N → Bottleneck
    Decoder: Bottleneck → [FC → BatchNorm → ReLU] × N → Output

    Parameters
    ----------
    encoder_dims : list[int]
        Layer widths for the encoder (first element = input dim).
    bottleneck_dim : int
        Dimensionality of the compressed representation.
    decoder_dims : list[int]
        Layer widths for the decoder (last element = output dim,
        should match the input dim).
    """

    def __init__(
        self,
        encoder_dims: List[int] | None = None,
        bottleneck_dim: int = 16,
        decoder_dims: List[int] | None = None,
    ):
        super().__init__()

        if encoder_dims is None:
            encoder_dims = [78, 64, 32]
        if decoder_dims is None:
            decoder_dims = [32, 64, 78]

        # ---- Encoder ----
        enc_layers: list[nn.Module] = []
        for i in range(len(encoder_dims) - 1):
            enc_layers.append(nn.Linear(encoder_dims[i], encoder_dims[i + 1]))
            enc_layers.append(nn.BatchNorm1d(encoder_dims[i + 1]))
            enc_layers.append(nn.ReLU(inplace=True))
        # Final projection to bottleneck
        enc_layers.append(nn.Linear(encoder_dims[-1], bottleneck_dim))
        enc_layers.append(nn.ReLU(inplace=True))
        self.encoder = nn.Sequential(*enc_layers)

        # ---- Decoder ----
        dec_layers: list[nn.Module] = []
        dec_layers.append(nn.Linear(bottleneck_dim, decoder_dims[0]))
        dec_layers.append(nn.BatchNorm1d(decoder_dims[0]))
        dec_layers.append(nn.ReLU(inplace=True))
        for i in range(len(decoder_dims) - 1):
            dec_layers.append(nn.Linear(decoder_dims[i], decoder_dims[i + 1]))
            if i < len(decoder_dims) - 2:
                dec_layers.append(nn.BatchNorm1d(decoder_dims[i + 1]))
                dec_layers.append(nn.ReLU(inplace=True))
            # No activation after the final layer (linear reconstruction)
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Shape ``(batch, num_features)``.

        Returns
        -------
        reconstruction : Tensor
            Reconstructed input, same shape as *x*.
        bottleneck : Tensor
            Compressed representation, shape ``(batch, bottleneck_dim)``.
        """
        bottleneck = self.encoder(x)
        reconstruction = self.decoder(bottleneck)
        return reconstruction, bottleneck

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE reconstruction error (anomaly score).

        Parameters
        ----------
        x : Tensor
            Shape ``(batch, num_features)``.

        Returns
        -------
        scores : Tensor
            Shape ``(batch,)`` — higher = more anomalous.
        """
        reconstruction, _ = self.forward(x)
        return torch.mean((x - reconstruction) ** 2, dim=1)
