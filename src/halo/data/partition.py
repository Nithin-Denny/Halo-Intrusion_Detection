"""Dirichlet-based non-IID data partitioning for federated clients.

Splits a cleaned dataset across *N* virtual clients using a Dirichlet
distribution so each client ends up with a heterogeneous (non-IID)
label distribution — the standard simulation approach in FL research.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def dirichlet_partition(
    data: pd.DataFrame,
    num_clients: int = 4,
    alpha: float = 0.5,
    label_col: str = "label",
    seed: int = 42,
) -> List[pd.DataFrame]:
    """Partition *data* into *num_clients* non-IID subsets.

    Parameters
    ----------
    data : DataFrame
        The full cleaned dataset.  Must contain ``label_col``.
    num_clients : int
        Number of virtual FL clients.
    alpha : float
        Dirichlet concentration parameter.  Lower values → more
        heterogeneous partitions.  ``alpha=100`` ≈ IID.
    label_col : str
        Name of the integer label column.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list[DataFrame]
        One DataFrame per client.
    """
    rng = np.random.default_rng(seed)
    labels = data[label_col].values
    unique_labels = np.unique(labels)
    num_classes = len(unique_labels)

    logger.info(
        "Partitioning %s rows into %d clients (α=%.2f, %d classes)",
        f"{len(data):,}", num_clients, alpha, num_classes,
    )

    # Draw a Dirichlet distribution for each class
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for cls in unique_labels:
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)

        # Draw proportions from Dir(alpha) for this class
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        # Convert proportions to actual counts
        proportions = (proportions * len(cls_indices)).astype(int)
        # Fix rounding so total matches
        proportions[-1] = len(cls_indices) - proportions[:-1].sum()

        split_points = np.cumsum(proportions)[:-1]
        splits = np.split(cls_indices, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Build per-client DataFrames
    partitions = []
    for client_id in range(num_clients):
        idx = client_indices[client_id]
        rng.shuffle(idx)
        client_df = data.iloc[idx].reset_index(drop=True)
        partitions.append(client_df)
        logger.info(
            "  Client %d: %s rows | label dist: %s",
            client_id,
            f"{len(client_df):,}",
            dict(client_df[label_col].value_counts().sort_index()),
        )

    return partitions


def save_partitions(
    partitions: List[pd.DataFrame],
    output_dir: str | Path,
) -> List[Path]:
    """Persist each client partition as a separate Parquet file.

    Creates ``output_dir/client_0/data.parquet``, etc.

    Returns
    -------
    list[Path]
        Paths to the saved Parquet files.
    """
    output_dir = Path(output_dir)
    paths = []

    for client_id, df in enumerate(partitions):
        client_dir = output_dir / f"client_{client_id}"
        client_dir.mkdir(parents=True, exist_ok=True)
        path = client_dir / "data.parquet"
        df.to_parquet(path, index=False)
        paths.append(path)
        logger.info("Saved client_%d → %s (%s rows)", client_id, path, f"{len(df):,}")

    return paths


def load_partition(
    processed_dir: str | Path,
    client_id: int,
) -> pd.DataFrame:
    """Load a single client's partitioned data.

    Parameters
    ----------
    processed_dir : path
        Root of the processed data directory (e.g., ``data/processed``).
    client_id : int
        Client index.

    Returns
    -------
    DataFrame
    """
    path = Path(processed_dir) / f"client_{client_id}" / "data.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Partition not found: {path}")
    return pd.read_parquet(path)
