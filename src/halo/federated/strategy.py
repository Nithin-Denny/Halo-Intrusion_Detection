"""Custom Flower aggregation strategy: FedAvg + Krum + Agent Selection.

Implements a three-stage pipeline per aggregation round:
1. **Agent Selection** — filter out underperforming clients
2. **Krum Defence** — discard likely Byzantine/poisoned updates
3. **FedAvg** — weighted average of surviving updates
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

import flwr as fl
from flwr.common import (
    FitRes,
    MetricsAggregationFn,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Krum helpers
# ---------------------------------------------------------------------------


def _flatten(ndarrays: NDArrays) -> np.ndarray:
    """Concatenate all parameter arrays into a single 1-D vector."""
    return np.concatenate([arr.ravel() for arr in ndarrays])


def _krum_scores(
    updates: List[np.ndarray],
    num_byzantine: int,
) -> np.ndarray:
    """Compute Krum scores for a list of flattened update vectors.

    Each score is the sum of Euclidean distances to the
    ``n - f - 2`` nearest neighbours (where f = num_byzantine).
    Lower score ⇒ more "central" ⇒ more likely honest.

    Returns
    -------
    scores : ndarray of shape (n,)
    """
    n = len(updates)
    if n <= 2 * num_byzantine + 2:
        logger.warning(
            "Krum requires n > 2f+2 (n=%d, f=%d). Skipping Krum filter.",
            n, num_byzantine,
        )
        return np.zeros(n)

    # Pairwise Euclidean distances
    dists = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(updates[i] - updates[j])
            dists[i, j] = d
            dists[j, i] = d

    # For each update, sum distances to (n - f - 2) nearest neighbours
    k = n - num_byzantine - 2
    scores = np.zeros(n)
    for i in range(n):
        neighbours = np.sort(dists[i])[1 : k + 1]  # exclude self (0)
        scores[i] = neighbours.sum()

    return scores


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class HaloStrategy(fl.server.strategy.FedAvg):
    """FedAvg augmented with Agent Selection and Krum Byzantine defence.

    Parameters
    ----------
    byzantine_threshold : int
        Expected upper bound on the number of malicious clients.
    agent_selection_factor : float
        Reject clients whose F1-score is below
        ``moving_avg_f1 * agent_selection_factor``.
    f1_window : int
        Number of recent rounds used to compute the moving-average F1.
    **kwargs
        Forwarded to ``flwr.server.strategy.FedAvg``.
    """

    def __init__(
        self,
        byzantine_threshold: int = 1,
        agent_selection_factor: float = 0.8,
        f1_window: int = 5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.byzantine_threshold = byzantine_threshold
        self.agent_selection_factor = agent_selection_factor

        # Rolling window of per-round average F1 for threshold computation
        self._f1_history: deque[float] = deque(maxlen=f1_window)
        # Per-round logs (exposed via API)
        self.round_metrics: List[dict] = []

    # ------------------------------------------------------------------
    # Override aggregate_fit
    # ------------------------------------------------------------------

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Three-stage aggregation: Agent Selection → Krum → FedAvg."""
        if not results:
            return None, {}

        logger.info("=== Round %d: %d results, %d failures ===",
                     server_round, len(results), len(failures))

        # ----------------------------------------------------------
        # Stage 1 — Agent Selection
        # ----------------------------------------------------------
        selected = self._agent_selection(results, server_round)
        if not selected:
            logger.warning("No clients survived agent selection! Using all.")
            selected = results

        # ----------------------------------------------------------
        # Stage 2 — Krum Defence
        # ----------------------------------------------------------
        surviving = self._krum_filter(selected)
        if not surviving:
            logger.warning("No clients survived Krum filter! Using selected.")
            surviving = selected

        # ----------------------------------------------------------
        # Stage 3 — FedAvg on survivors
        # ----------------------------------------------------------
        weights_results = [
            (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
            for _, fit_res in surviving
        ]

        aggregated = self._fedavg(weights_results)

        # ----------------------------------------------------------
        # Logging
        # ----------------------------------------------------------
        round_info = {
            "round": server_round,
            "total_clients": len(results),
            "selected_clients": len(selected),
            "surviving_clients": len(surviving),
        }
        self.round_metrics.append(round_info)
        logger.info("Round %d summary: %s", server_round, round_info)

        return ndarrays_to_parameters(aggregated), round_info

    # ------------------------------------------------------------------
    # Agent Selection
    # ------------------------------------------------------------------

    def _agent_selection(
        self,
        results: List[Tuple[ClientProxy, FitRes]],
        server_round: int,
    ) -> List[Tuple[ClientProxy, FitRes]]:
        """Filter clients whose F1 score falls below the dynamic threshold."""

        # Collect F1 scores from fit metrics
        f1_scores = []
        for proxy, fit_res in results:
            f1 = fit_res.metrics.get("f1_score", None)
            if f1 is not None:
                f1_scores.append(f1)

        if not f1_scores:
            logger.info("Agent Selection: no F1 metrics available — passing all.")
            return results

        round_avg_f1 = float(np.mean(f1_scores))
        self._f1_history.append(round_avg_f1)
        moving_avg = float(np.mean(self._f1_history))
        threshold = moving_avg * self.agent_selection_factor

        logger.info(
            "Agent Selection: round_avg_f1=%.4f, moving_avg=%.4f, threshold=%.4f",
            round_avg_f1, moving_avg, threshold,
        )

        selected = []
        for proxy, fit_res in results:
            f1 = fit_res.metrics.get("f1_score", 0.0)
            if f1 >= threshold:
                selected.append((proxy, fit_res))
            else:
                cid = fit_res.metrics.get("client_id", "?")
                logger.info("  Rejected client %s (F1=%.4f < threshold=%.4f)",
                             cid, f1, threshold)

        logger.info("Agent Selection: %d / %d clients passed.",
                     len(selected), len(results))
        return selected

    # ------------------------------------------------------------------
    # Krum
    # ------------------------------------------------------------------

    def _krum_filter(
        self,
        results: List[Tuple[ClientProxy, FitRes]],
    ) -> List[Tuple[ClientProxy, FitRes]]:
        """Discard outlier updates via Krum scoring."""
        if len(results) <= 2 * self.byzantine_threshold + 2:
            logger.info("Krum: not enough clients (%d) for f=%d. Skipping.",
                        len(results), self.byzantine_threshold)
            return results

        # Flatten each client's update
        flat_updates = []
        for _, fit_res in results:
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            flat_updates.append(_flatten(ndarrays))

        scores = _krum_scores(flat_updates, self.byzantine_threshold)

        # Outlier detection: reject if score > mean + 2 * std
        mean_score = scores.mean()
        std_score = scores.std() + 1e-9
        cutoff = mean_score + 2 * std_score

        surviving = []
        for i, (proxy, fit_res) in enumerate(results):
            if scores[i] <= cutoff:
                surviving.append((proxy, fit_res))
            else:
                cid = fit_res.metrics.get("client_id", "?")
                logger.info(
                    "  Krum rejected client %s (score=%.2f > cutoff=%.2f)",
                    cid, scores[i], cutoff,
                )

        logger.info("Krum: %d / %d clients passed.", len(surviving), len(results))
        return surviving

    # ------------------------------------------------------------------
    # FedAvg
    # ------------------------------------------------------------------

    @staticmethod
    def _fedavg(weights_results: List[Tuple[NDArrays, int]]) -> NDArrays:
        """Weighted average of model parameters."""
        total_examples = sum(n for _, n in weights_results)
        aggregated = [
            np.zeros_like(w) for w in weights_results[0][0]
        ]

        for weights, num_examples in weights_results:
            weight_factor = num_examples / total_examples
            for i, w in enumerate(weights):
                aggregated[i] += w * weight_factor

        return aggregated
