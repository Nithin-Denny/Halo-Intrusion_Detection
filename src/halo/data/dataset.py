"""PyTorch Dataset / DataLoader factories for HALO.

Provides two dataset classes:
* ``FlowDataset``         – flat (batch, num_features) for the Autoencoder.
* ``FlowSequenceDataset`` – windowed (batch, seq_len, num_features) for LSTM.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


class FlowDataset(Dataset):
    """Flat feature-vector dataset for the Autoencoder branch.

    Each sample is a ``(features, label)`` pair where *features* is a
    1-D tensor of length ``num_features``.
    """

    def __init__(self, data: pd.DataFrame, label_col: str = "label"):
        exclude = {label_col, "label_original"}
        feature_cols = [c for c in data.columns if c not in exclude]

        self.features = torch.tensor(
            data[feature_cols].values, dtype=torch.float32,
        )
        self.labels = torch.tensor(
            data[label_col].values, dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


class FlowSequenceDataset(Dataset):
    """Sliding-window sequence dataset for the LSTM branch.

    Groups consecutive flows into windows of ``seq_len`` to capture
    temporal patterns.  Each sample is a ``(seq, label)`` pair where
    *seq* has shape ``(seq_len, num_features)`` and *label* is the
    label of the **last** flow in the window.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        seq_len: int = 10,
        label_col: str = "label",
    ):
        exclude = {label_col, "label_original"}
        feature_cols = [c for c in data.columns if c not in exclude]

        features = data[feature_cols].values.astype(np.float32)
        labels = data[label_col].values.astype(np.int64)

        # Build windows
        n = len(features) - seq_len + 1
        if n <= 0:
            raise ValueError(
                f"Dataset has {len(features)} rows but seq_len={seq_len}. "
                "Need at least seq_len rows."
            )

        self.sequences = torch.zeros(n, seq_len, features.shape[1], dtype=torch.float32)
        self.labels = torch.zeros(n, dtype=torch.long)

        for i in range(n):
            self.sequences[i] = torch.from_numpy(features[i : i + seq_len])
            self.labels[i] = labels[i + seq_len - 1]  # label of last timestep

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# DataLoader factories
# ---------------------------------------------------------------------------


def build_dataloaders(
    data: pd.DataFrame,
    seq_len: int = 10,
    batch_size: int = 64,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    label_col: str = "label",
    seed: int = 42,
) -> dict:
    """Build train / val / test DataLoaders for both flat and sequence views.

    Returns
    -------
    dict with keys:
        ``train_flat``, ``val_flat``, ``test_flat``   – for Autoencoder
        ``train_seq``,  ``val_seq``,  ``test_seq``    – for LSTM
        ``num_features``, ``num_classes``
    """
    # Deterministic split
    n = len(data)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    train_df = data.iloc[train_idx].reset_index(drop=True)
    val_df = data.iloc[val_idx].reset_index(drop=True)
    test_df = data.iloc[test_idx].reset_index(drop=True)

    exclude = {label_col, "label_original"}
    num_features = len([c for c in data.columns if c not in exclude])
    num_classes = data[label_col].nunique()

    def _loaders(df: pd.DataFrame, shuffle: bool):
        flat_ds = FlowDataset(df, label_col=label_col)
        seq_ds = FlowSequenceDataset(df, seq_len=seq_len, label_col=label_col)
        flat_dl = DataLoader(flat_ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)
        seq_dl = DataLoader(seq_ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)
        return flat_dl, seq_dl

    train_flat, train_seq = _loaders(train_df, shuffle=True)
    val_flat, val_seq = _loaders(val_df, shuffle=False)
    test_flat, test_seq = _loaders(test_df, shuffle=False)

    logger.info(
        "DataLoaders: train=%d, val=%d, test=%d | features=%d, classes=%d",
        len(train_df), len(val_df), len(test_df), num_features, num_classes,
    )

    return {
        "train_flat": train_flat,
        "val_flat": val_flat,
        "test_flat": test_flat,
        "train_seq": train_seq,
        "val_seq": val_seq,
        "test_seq": test_seq,
        "num_features": num_features,
        "num_classes": num_classes,
    }
