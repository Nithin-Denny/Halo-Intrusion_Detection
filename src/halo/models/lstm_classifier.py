"""Supervised LSTM classifier for network flow sequence classification.

Processes temporal sequences of network flow features and outputs
per-class probabilities for intrusion-type identification.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    """Multi-class LSTM classifier for network intrusion detection.

    Architecture
    ------------
    Input → LSTM (multi-layer) → Dropout → FC → LogSoftmax

    Parameters
    ----------
    num_features : int
        Dimensionality of each flow-feature vector.
    hidden_dim : int
        LSTM hidden state size.
    num_layers : int
        Number of stacked LSTM layers.
    num_classes : int
        Number of output classes (Benign + attack types).
    dropout : float
        Dropout between LSTM layers (only applied when ``num_layers > 1``).
    bidirectional : bool
        Whether to use a bidirectional LSTM.
    """

    def __init__(
        self,
        num_features: int = 78,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 15,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        self.dropout = nn.Dropout(dropout)

        fc_input_dim = hidden_dim * self.num_directions
        self.fc = nn.Linear(fc_input_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Shape ``(batch, seq_len, num_features)``.
        hidden : tuple, optional
            Initial ``(h_0, c_0)`` states.

        Returns
        -------
        logits : Tensor
            Shape ``(batch, num_classes)`` — raw class logits.
        """
        # lstm_out: (batch, seq_len, hidden_dim * num_directions)
        lstm_out, _ = self.lstm(x, hidden)

        # Take the output of the last time-step
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden_dim * dirs)
        last_hidden = self.dropout(last_hidden)

        logits = self.fc(last_hidden)  # (batch, num_classes)
        return logits
