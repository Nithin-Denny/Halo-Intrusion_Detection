"""Unit tests for aggregation strategy — FedAvg, Krum, Agent Selection."""

import numpy as np
import pytest

from halo.federated.strategy import _flatten, _krum_scores, HaloStrategy
from halo.federated.async_handler import (
    StalenessTracker,
    orthogonal_projection_merge,
)


# ---------------------------------------------------------------------------
# Krum scoring
# ---------------------------------------------------------------------------


class TestKrumScores:
    def test_honest_majority(self):
        """With 5 honest + 1 outlier, the outlier should have the highest score."""
        rng = np.random.default_rng(42)
        honest = [rng.normal(0, 0.1, size=100) for _ in range(5)]
        outlier = [rng.normal(10, 0.1, size=100)]  # far from honest cluster

        all_updates = honest + outlier
        scores = _krum_scores(all_updates, num_byzantine=1)

        # Outlier (index 5) should have the highest score
        assert scores.argmax() == 5

    def test_all_identical(self):
        """When all updates are identical, all scores should be zero."""
        identical = [np.zeros(50) for _ in range(5)]
        scores = _krum_scores(identical, num_byzantine=1)
        assert np.allclose(scores, 0)

    def test_too_few_clients(self):
        """With n <= 2f+2, should return zero scores (no filtering)."""
        updates = [np.random.randn(50) for _ in range(3)]
        scores = _krum_scores(updates, num_byzantine=1)
        # n=3, f=1 → need n > 4, so should skip
        assert np.allclose(scores, 0)


# ---------------------------------------------------------------------------
# Agent Selection (logic test)
# ---------------------------------------------------------------------------


class TestAgentSelection:
    def test_threshold_filtering(self):
        """Clients below the F1 threshold should be rejected."""
        strategy = HaloStrategy(
            byzantine_threshold=1,
            agent_selection_factor=0.8,
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=1,
            min_evaluate_clients=1,
            min_available_clients=1,
        )

        # Seed the F1 history with a known average
        strategy._f1_history.append(0.9)
        # Threshold = 0.9 * 0.8 = 0.72

        # Mock FitRes-like objects
        class MockProxy:
            pass

        class MockFitRes:
            def __init__(self, f1, client_id):
                self.parameters = None
                self.num_examples = 100
                self.metrics = {"f1_score": f1, "client_id": client_id}

        results = [
            (MockProxy(), MockFitRes(0.95, "0")),  # Pass
            (MockProxy(), MockFitRes(0.85, "1")),  # Pass
            (MockProxy(), MockFitRes(0.50, "2")),  # Fail (0.50 < 0.72)
            (MockProxy(), MockFitRes(0.75, "3")),  # Pass
        ]

        selected = strategy._agent_selection(results, server_round=1)
        selected_ids = [r[1].metrics["client_id"] for r in selected]

        assert "0" in selected_ids
        assert "1" in selected_ids
        assert "3" in selected_ids
        assert "2" not in selected_ids


# ---------------------------------------------------------------------------
# Staleness Tracker
# ---------------------------------------------------------------------------


class TestStalenessTracker:
    def test_staleness_computation(self):
        tracker = StalenessTracker()
        tracker.record("client_0", round_number=5)

        # At round 8, client_0 has staleness = 8 - 5 - 1 = 2
        assert tracker.staleness("client_0", current_round=8) == 2

    def test_unknown_client(self):
        tracker = StalenessTracker()
        # Unknown client defaults to current round → staleness 0
        assert tracker.staleness("unknown", current_round=5) == 0


# ---------------------------------------------------------------------------
# Orthogonal Projection Merge
# ---------------------------------------------------------------------------


class TestOrthogonalMerge:
    def test_merge_produces_valid_weights(self):
        rng = np.random.default_rng(42)
        global_w = [rng.randn(10, 5), rng.randn(5)]
        stale_w = [rng.randn(10, 5), rng.randn(5)]

        merged = orthogonal_projection_merge(
            global_w, stale_w, staleness=3, decay_base=1.0,
        )

        assert len(merged) == len(global_w)
        for m, g in zip(merged, global_w):
            assert m.shape == g.shape

    def test_high_staleness_reduces_impact(self):
        """Higher staleness should lead to merged weights closer to global."""
        rng = np.random.default_rng(42)
        global_w = [rng.randn(10, 5)]
        stale_w = [rng.randn(10, 5)]

        merged_low = orthogonal_projection_merge(
            global_w, stale_w, staleness=1, decay_base=1.0,
        )
        merged_high = orthogonal_projection_merge(
            global_w, stale_w, staleness=10, decay_base=1.0,
        )

        # High-staleness merge should be closer to global
        delta_low = np.linalg.norm(merged_low[0] - global_w[0])
        delta_high = np.linalg.norm(merged_high[0] - global_w[0])

        assert delta_high < delta_low
