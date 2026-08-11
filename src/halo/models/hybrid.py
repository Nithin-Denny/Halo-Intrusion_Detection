"""Hybrid IDS model — fuses LSTM classifier with Autoencoder anomaly detector.

The two sub-networks operate on the same input features but serve
complementary roles:
  * **LSTM** → supervised multi-class attack classification (sequence input)
  * **Autoencoder** → unsupervised anomaly scoring (flat input)

At inference time, their outputs are fused into a single
``severity_score`` that drives alert generation.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.models.autoencoder import Autoencoder
from halo.models.lstm_classifier import LSTMClassifier


class HybridIDS(nn.Module):
    """Combined LSTM + Autoencoder intrusion detection model.

    Parameters
    ----------
    num_features : int
        Number of flow feature columns.
    num_classes : int
        Attack-type classes (including Benign).
    lstm_hidden_dim, lstm_num_layers, lstm_dropout, lstm_bidirectional
        Passed through to :class:`LSTMClassifier`.
    ae_encoder_dims, ae_bottleneck_dim, ae_decoder_dims
        Passed through to :class:`Autoencoder`.
    fusion_alpha : float
        Weight for the LSTM component in severity fusion
        (``severity = α · attack_prob + (1-α) · anomaly_score``).
    """

    def __init__(
        self,
        num_features: int = 78,
        num_classes: int = 15,
        # LSTM params
        lstm_hidden_dim: int = 128,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.3,
        lstm_bidirectional: bool = False,
        # AE params
        ae_encoder_dims: Optional[List[int]] = None,
        ae_bottleneck_dim: int = 16,
        ae_decoder_dims: Optional[List[int]] = None,
        # Fusion
        fusion_alpha: float = 0.6,
    ):
        super().__init__()

        self.num_features = num_features
        self.num_classes = num_classes
        self.fusion_alpha = fusion_alpha

        self.lstm = LSTMClassifier(
            num_features=num_features,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            num_classes=num_classes,
            dropout=lstm_dropout,
            bidirectional=lstm_bidirectional,
        )

        # Default AE dims derived from num_features
        if ae_encoder_dims is None:
            ae_encoder_dims = [num_features, 64, 32]
        if ae_decoder_dims is None:
            ae_decoder_dims = [32, 64, num_features]

        self.autoencoder = Autoencoder(
            encoder_dims=ae_encoder_dims,
            bottleneck_dim=ae_bottleneck_dim,
            decoder_dims=ae_decoder_dims,
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        x_flat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through both sub-networks.

        Parameters
        ----------
        x_seq : Tensor
            Sequence input for LSTM, shape ``(batch, seq_len, num_features)``.
        x_flat : Tensor, optional
            Flat input for Autoencoder, shape ``(batch, num_features)``.
            If *None*, uses the last time-step of ``x_seq``.

        Returns
        -------
        dict with keys:
            ``logits``        — (batch, num_classes) raw LSTM logits
            ``probs``         — (batch, num_classes) softmax probabilities
            ``reconstruction``— (batch, num_features) AE output
            ``anomaly_score`` — (batch,) MSE reconstruction error
            ``severity_score``— (batch,) fused detection severity
        """
        # LSTM classification
        logits = self.lstm(x_seq)
        probs = F.softmax(logits, dim=-1)

        # Autoencoder anomaly detection
        if x_flat is None:
            x_flat = x_seq[:, -1, :]  # last timestep

        reconstruction, _ = self.autoencoder(x_flat)
        anomaly_score = torch.mean((x_flat - reconstruction) ** 2, dim=1)

        # Severity fusion
        # attack_prob = max probability of any non-benign class
        # Assuming class 0 = Benign
        if self.num_classes > 1:
            attack_probs = probs[:, 1:]  # exclude benign
            max_attack_prob, _ = attack_probs.max(dim=1)
        else:
            max_attack_prob = probs[:, 0]

        # Normalise anomaly score to [0, 1] range using sigmoid
        norm_anomaly = torch.sigmoid(anomaly_score)

        severity_score = (
            self.fusion_alpha * max_attack_prob
            + (1.0 - self.fusion_alpha) * norm_anomaly
        )

        return {
            "logits": logits,
            "probs": probs,
            "reconstruction": reconstruction,
            "anomaly_score": anomaly_score,
            "severity_score": severity_score,
        }

    def classify(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Convenience: return predicted class indices only."""
        logits = self.lstm(x_seq)
        return logits.argmax(dim=-1)
