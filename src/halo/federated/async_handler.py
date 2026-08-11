"""Asynchronous staleness handling via orthogonal projection.

When a client's update arrives later than a configurable threshold
(measured in FL rounds), it may be "stale" relative to the current
global model.  Rather than discarding it outright, we decompose the
update using SVD and project it onto the orthogonal complement of
the current global gradient direction, then scale by a decay factor.

Inspired by the FedSVD approach to asynchronous federated learning.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class StalenessTracker:
    """Tracks per-client round participation to compute staleness."""

    def __init__(self):
        # client_id → last round they participated in
        self._last_round: Dict[str, int] = {}
        # client_id → timestamp of last update
        self._last_time: Dict[str, float] = {}

    def record(self, client_id: str, round_number: int) -> None:
        """Record that *client_id* participated in *round_number*."""
        self._last_round[client_id] = round_number
        self._last_time[client_id] = time.time()

    def staleness(self, client_id: str, current_round: int) -> int:
        """Compute how many rounds behind *client_id* is."""
        last = self._last_round.get(client_id, current_round)
        return max(0, current_round - last - 1)

    def time_delta(self, client_id: str) -> float:
        """Seconds since client's last participation."""
        last = self._last_time.get(client_id, time.time())
        return time.time() - last


def orthogonal_projection_merge(
    global_weights: List[np.ndarray],
    stale_update: List[np.ndarray],
    staleness: int,
    decay_base: float = 1.0,
    rank_fraction: float = 0.5,
) -> List[np.ndarray]:
    """Merge a stale client update into the global model via orthogonal projection.

    Steps
    -----
    1. Compute the delta: ``Δ = stale_update - global_weights``
    2. Flatten Δ to a matrix and compute a truncated SVD.
    3. Project Δ onto the orthogonal complement of the dominant
       singular directions of the current global weights (approximated
       via the top singular vectors of the global weights themselves).
    4. Scale by decay factor ``1 / (1 + staleness * decay_base)``.
    5. Add the projected, scaled delta back to the global model.

    Parameters
    ----------
    global_weights : list[ndarray]
        Current global model parameters.
    stale_update : list[ndarray]
        The late-arriving client's model parameters.
    staleness : int
        Number of rounds the update is behind.
    decay_base : float
        Controls aggressiveness of the staleness penalty.
    rank_fraction : float
        Fraction of singular values to keep in truncated SVD (0, 1].

    Returns
    -------
    merged : list[ndarray]
        Updated global parameters incorporating the stale update.
    """
    decay = 1.0 / (1.0 + staleness * decay_base)
    logger.info(
        "Orthogonal merge: staleness=%d, decay=%.4f", staleness, decay,
    )

    merged = []

    for g_w, s_w in zip(global_weights, stale_update):
        delta = s_w - g_w

        # Only apply SVD projection to 2-D weight matrices
        if delta.ndim >= 2:
            original_shape = delta.shape
            # Reshape to 2D if needed
            delta_2d = delta.reshape(delta.shape[0], -1)
            g_2d = g_w.reshape(g_w.shape[0], -1)

            # Truncated SVD of global weights to find dominant direction
            try:
                U_g, S_g, Vt_g = np.linalg.svd(g_2d, full_matrices=False)
                rank = max(1, int(len(S_g) * rank_fraction))
                U_dominant = U_g[:, :rank]  # dominant left-singular vectors

                # Project delta onto orthogonal complement of dominant subspace
                # P_orth = I - U_dom @ U_dom^T
                projection = delta_2d - U_dominant @ (U_dominant.T @ delta_2d)
                projection = projection.reshape(original_shape)
            except np.linalg.LinAlgError:
                logger.warning("SVD failed for a layer — using raw delta.")
                projection = delta
        else:
            # 1-D params (biases): just use the raw delta
            projection = delta

        merged.append(g_w + decay * projection)

    return merged
