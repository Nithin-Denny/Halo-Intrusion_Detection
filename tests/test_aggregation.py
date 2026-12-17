"""Tests for halo/aggregation.py.

Covers FedSVD maths (parallel, orthogonal, random and zero-drift deltas), Krum
outlier rejection, the size limit, the version history, the update buffer, and
the rules in aggregate().
"""

import logging

import numpy as np
import pytest

from halo.aggregation import (
    AggregationSettings,
    BufferSettings,
    Update,
    UpdateBuffer,
    VersionHistory,
    aggregate,
    compare_to_kept,
    krum,
    limit_sizes,
    project_delta,
)

EPS = 1e-12
DIM = 50
SETTINGS = AggregationSettings(
    assumed_attackers=1, step_size=0.5, zero_drift_eps=EPS, max_staleness=3
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def history(rng: np.random.Generator) -> VersionHistory:
    """Versions 0 to 5, of which only 2 to 5 are still stored."""
    history = VersionHistory(size=4)
    for version in range(6):
        history.add(version, rng.normal(size=DIM))
    return history


def make_updates(
    rng: np.random.Generator, count: int, base_version: int = 5
) -> list[Update]:
    """Return similar deltas from peer_00, peer_01, ..."""
    common = rng.normal(size=DIM)
    return [
        Update(
            peer_id=f"peer_{i:02d}",
            base_version=base_version,
            vector=common + rng.normal(scale=0.1, size=DIM),
            n_samples=100,
        )
        for i in range(count)
    ]


def changed(update: Update, **changes: object) -> Update:
    """Return a copy of `update` with some fields replaced."""
    return Update(**{**vars(update), **changes})


# FedSVD


def test_fedsvd_parallel_delta_becomes_zero(rng):
    drift = rng.normal(size=DIM)
    np.testing.assert_allclose(project_delta(-2.5 * drift, drift, EPS), 0, atol=1e-6)


def test_fedsvd_orthogonal_delta_is_unchanged():
    delta, drift = np.array([0.0, 4.0, 1.0]), np.array([2.0, 0.0, 0.0])
    np.testing.assert_allclose(project_delta(delta, drift, EPS), delta, atol=1e-6)


def test_fedsvd_known_example():
    result = project_delta(np.array([3.0, 4.0]), np.array([2.0, 0.0]), EPS)
    np.testing.assert_allclose(result, [0.0, 4.0], atol=1e-6)


def test_fedsvd_random_vectors_match_the_spec_formula(rng):
    for _ in range(20):
        delta, drift = rng.normal(size=(2, DIM))
        expected = delta - (np.dot(delta, drift) / np.dot(drift, drift)) * drift
        result = project_delta(delta, drift, EPS)
        np.testing.assert_allclose(result, expected, atol=1e-6)
        assert abs(np.dot(result, drift)) < 1e-6


@pytest.mark.parametrize("drift_size", [0.0, 1e-14])
def test_fedsvd_zero_drift_returns_the_delta(rng, drift_size):
    delta = rng.normal(size=DIM)
    result = project_delta(delta, np.full(DIM, drift_size), EPS)
    np.testing.assert_array_equal(result, delta)


# Krum


@pytest.mark.parametrize("count", [5, 8])
def test_krum_drops_only_the_x10_outlier(rng, count):
    updates = make_updates(rng, count)
    updates[2] = changed(updates[2], vector=updates[2].vector * 10)
    result = krum(updates, assumed_attackers=1)
    assert [u.peer_id for u in result.rejected] == ["peer_02"]
    assert len(result.kept) == count - 1


def test_krum_scores_match_a_hand_calculation():
    values = [0.9, 1.0, 1.1, 1.2, 10.0]
    updates = [Update(f"peer_{i}", 0, np.array([v]), 1) for i, v in enumerate(values)]
    scores = krum(updates, assumed_attackers=1).scores
    expected = [0.05, 0.02, 0.02, 0.05, 156.65]
    np.testing.assert_allclose(list(scores.values()), expected)


def test_krum_breaks_ties_by_peer_id():
    updates = [Update(f"peer_{i}", 0, np.ones(3), 1) for i in (3, 0, 4, 2, 1)]
    assert [u.peer_id for u in krum(updates, 1).rejected] == ["peer_4"]


def test_krum_needs_2f_plus_3_updates(rng):
    with pytest.raises(ValueError, match="at least 5"):
        krum(make_updates(rng, 4), assumed_attackers=1)


@pytest.mark.parametrize(
    ("vector", "size_ratio", "similarity"),
    [
        ([10.0, 0.0], 10, 1),  # much too large
        ([-1.0, 0.0], 1, -1),  # reversed
        ([0.0, 1.0], 1, 0),  # unrelated
        ([0.0, 0.0], 0, 0),  # empty
    ],
)
def test_compare_to_kept(vector, size_ratio, similarity):
    kept = [Update(f"peer_{i}", 0, np.array([1.0, 0.0]), 1) for i in range(4)]
    result = compare_to_kept(Update("peer_4", 0, np.array(vector), 1), kept)
    assert result == pytest.approx((size_ratio, similarity))


def test_compare_to_kept_handles_empty_kept_updates():
    kept = [Update(f"peer_{i}", 0, np.zeros(2), 1) for i in range(4)]
    assert compare_to_kept(Update("peer_4", 0, np.ones(2), 1), kept) == (np.inf, 0)


# Size limit


def sized_updates(*sizes: float) -> list[Update]:
    """Return updates that point the same way and have these sizes."""
    return [Update(f"peer_{i}", 0, np.array([s, 0.0]), 1) for i, s in enumerate(sizes)]


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ((1, 2, 3, 100), (1, 2, 2, 2)),
        ((1, 2, 100), (1, 2, 2)),
        ((1, 100), (1, 1)),
        ((100,), (100,)),
        ((0, 0, 5), (0, 0, 0)),
    ],
)
def test_limit_sizes_shrinks_to_the_lower_median(sizes, expected):
    limited, shrunk = limit_sizes(sized_updates(*sizes))
    np.testing.assert_allclose([u.vector[0] for u in limited], expected)
    changed_ids = [f"peer_{i}" for i, s in enumerate(sizes) if s != expected[i]]
    assert shrunk == changed_ids


# Version history


def test_history_evicts_the_oldest_version(history):
    assert len(history) == 4
    assert history.version == 5
    assert history.get(1) is None
    assert history.get(2) is not None


def test_history_rejects_a_version_that_is_not_newer(history):
    with pytest.raises(ValueError, match="not newer"):
        history.add(5, np.zeros(DIM))


def test_history_keeps_its_own_copy():
    weights = np.zeros(3)
    history = VersionHistory(size=2)
    history.add(0, weights)
    weights[0] = 1
    np.testing.assert_array_equal(history.weights, np.zeros(3))


# aggregate()


def test_aggregate_runs_krum_then_fedsvd_then_averages(rng, history):
    updates = make_updates(rng, 5)
    updates[0] = changed(updates[0], base_version=3)
    updates[4] = changed(updates[4], vector=updates[4].vector * 10)
    new_weights, report = aggregate(updates, history, SETTINGS)

    drift = history.weights - history.get(3)
    corrected = [project_delta(updates[0].vector, drift, EPS)]
    corrected += [u.vector for u in updates[1:4]]
    expected = history.weights + SETTINGS.step_size * np.mean(corrected, axis=0)
    np.testing.assert_allclose(new_weights, expected)
    assert report.version == 6
    assert report.krum_rejected == ["peer_04"]
    assert report.used == ["peer_00", "peer_01", "peer_02", "peer_03"]
    assert not report.krum_skipped
    assert history.version == 5  # the caller adds the new version


def test_aggregate_runs_krum_on_the_uncorrected_deltas(rng, history):
    """A delta that FedSVD would shrink to zero must still be seen by Krum."""
    updates = make_updates(rng, 5)
    drift = history.weights - history.get(3)
    updates[1] = changed(updates[1], base_version=3, vector=100 * drift)
    _, report = aggregate(updates, history, SETTINGS)
    assert report.krum_rejected == ["peer_01"]


def test_aggregate_ignores_arrival_order(rng, history):
    updates = make_updates(rng, 8, base_version=4)
    expected, expected_report = aggregate(updates, history, SETTINGS)
    for _ in range(5):
        shuffled = [updates[i] for i in rng.permutation(8)]
        result, report = aggregate(shuffled, history, SETTINGS)
        np.testing.assert_array_equal(result, expected)
        assert report == expected_report


def test_aggregate_ignores_n_samples(rng, history):
    updates = make_updates(rng, 5)
    expected, _ = aggregate(updates, history, SETTINGS)
    updates = [changed(u, n_samples=10 ** (2 * i)) for i, u in enumerate(updates)]
    result, _ = aggregate(updates, history, SETTINGS)
    np.testing.assert_array_equal(result, expected)


def test_aggregate_drops_a_delta_over_max_staleness(rng, caplog):
    history = VersionHistory(size=6)  # still holds version 1, so only the limit applies
    for version in range(6):
        history.add(version, rng.normal(size=DIM))
    updates = make_updates(rng, 6)
    updates[0] = changed(updates[0], base_version=1)
    updates[1] = changed(updates[1], base_version=2)
    _, report = aggregate(updates, history, SETTINGS)
    assert report.stale_dropped == ["peer_00"]
    assert "stale_dropped: sender=peer_00, staleness=4" in caplog.text


def test_aggregate_drops_a_delta_missing_from_the_history(rng, history):
    settings = AggregationSettings(1, 0.5, EPS, max_staleness=100)
    updates = make_updates(rng, 6)
    updates[0] = changed(updates[0], base_version=1)
    _, report = aggregate(updates, history, settings)
    assert report.stale_dropped == ["peer_00"]


def test_aggregate_treats_a_future_version_as_fresh(rng, history, caplog):
    update = make_updates(rng, 1, base_version=9)[0]
    new_weights, report = aggregate([update], history, SETTINGS)
    expected = history.weights + SETTINGS.step_size * update.vector
    np.testing.assert_allclose(new_weights, expected)
    assert report.ahead == ["peer_00"]
    assert "peer_ahead" in caplog.text


@pytest.mark.parametrize(
    "changes",
    [
        {"base_version": -1},
        {"vector": np.full(DIM, np.nan)},
        {"vector": np.full(DIM, np.inf)},
        {"vector": np.zeros(DIM + 1)},
    ],
)
def test_aggregate_rejects_malformed_updates(rng, history, changes):
    updates = make_updates(rng, 6)
    updates[3] = changed(updates[3], **changes)
    new_weights, report = aggregate(updates, history, SETTINGS)
    assert report.invalid == ["peer_03"]
    assert "peer_03" not in report.used
    assert np.isfinite(new_weights).all()


def test_aggregate_skips_krum_below_the_minimum(rng, history, caplog):
    updates = make_updates(rng, 4, base_version=3)
    new_weights, report = aggregate(updates, history, SETTINGS)
    drift = history.weights - history.get(3)
    limited, shrunk = limit_sizes(updates)
    corrected = [project_delta(u.vector, drift, EPS) for u in limited]
    expected = history.weights + SETTINGS.step_size * np.mean(corrected, axis=0)
    np.testing.assert_allclose(new_weights, expected)
    assert report.size_limited == shrunk
    assert report.krum_skipped
    assert len(report.used) == 4
    assert "krum_skipped" in caplog.text


def test_aggregate_limits_a_huge_update_when_krum_is_skipped(rng, history):
    updates = make_updates(rng, 4)
    honest, _ = aggregate(updates, history, SETTINGS)
    updates[0] = changed(updates[0], vector=updates[0].vector * 1000)
    attacked, report = aggregate(updates, history, SETTINGS)
    assert "peer_00" in report.size_limited
    honest_step = np.linalg.norm(honest - history.weights)
    assert np.linalg.norm(attacked - honest) < 0.1 * honest_step


def test_aggregate_does_not_limit_sizes_when_krum_runs(rng, history):
    _, report = aggregate(make_updates(rng, 5), history, SETTINGS)
    assert report.size_limited == []


def test_aggregate_without_usable_updates_changes_nothing(rng, history):
    updates = make_updates(rng, 2, base_version=-1)
    new_weights, report = aggregate(updates, history, SETTINGS)
    np.testing.assert_array_equal(new_weights, history.weights)
    assert report.version == 5
    assert report.used == []


def test_aggregate_refuses_two_updates_from_one_peer(rng, history):
    updates = make_updates(rng, 5)
    with pytest.raises(ValueError, match="one update per peer"):
        aggregate([*updates, updates[0]], history, SETTINGS)


def test_aggregate_logs_krum_rejections_with_staleness(rng, history, caplog):
    updates = make_updates(rng, 5)
    updates[1] = changed(updates[1], base_version=3, vector=updates[1].vector * 10)
    with caplog.at_level(logging.INFO):
        aggregate(updates, history, SETTINGS)
    rejections = [m for m in caplog.messages if m.startswith("krum_rejected")]
    assert len(rejections) == 1
    assert "sender=peer_01" in rejections[0]
    assert "staleness=2" in rejections[0]
    assert "size_ratio=" in rejections[0]
    assert "similarity=" in rejections[0]


def test_aggregate_keeps_float32_weights(rng):
    history = VersionHistory(size=1)
    history.add(0, np.zeros(DIM, dtype=np.float32))
    new_weights, _ = aggregate(make_updates(rng, 5, base_version=0), history, SETTINGS)
    assert new_weights.dtype == np.float32


# Update buffer


class FakeClock:
    """A clock that only moves when told to, so tests never wait."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def make_buffer(history: VersionHistory, clock: FakeClock, k: int = 5) -> UpdateBuffer:
    settings = BufferSettings(k=k, timeout_s=30, hard_cap_s=90)
    return UpdateBuffer(settings, SETTINGS, history, clock)


def test_buffer_is_ready_at_k_updates(rng, history, clock):
    buffer = make_buffer(history, clock)
    updates = make_updates(rng, 5)
    for update in updates[:4]:
        assert buffer.add(update)
        assert not buffer.is_ready()
    buffer.add(updates[4])
    assert buffer.is_ready()


def test_buffer_waits_past_the_timeout_until_the_hard_cap(rng, history, clock):
    buffer = make_buffer(history, clock)
    for update in make_updates(rng, 4):
        buffer.add(update)
    clock.now += 89.9
    assert not buffer.is_ready()
    clock.now += 0.1
    assert buffer.is_ready()


def test_buffer_timeout_applies_when_k_is_above_the_krum_minimum(rng, history, clock):
    buffer = make_buffer(history, clock, k=8)
    for update in make_updates(rng, 5):
        buffer.add(update)
    clock.now += 29.9
    assert not buffer.is_ready()
    clock.now += 0.1
    assert buffer.is_ready()


def test_buffer_clock_starts_at_the_first_update_of_each_round(rng, history, clock):
    buffer = make_buffer(history, clock)
    updates = make_updates(rng, 2)
    clock.now += 500
    assert not buffer.is_ready()  # empty, however long it waited
    buffer.add(updates[0])
    clock.now += 60
    buffer.add(updates[1])  # does not restart the clock
    clock.now += 30
    assert buffer.is_ready()
    assert len(buffer.take()) == 2
    buffer.add(updates[0])
    assert not buffer.is_ready()


def test_buffer_keeps_only_the_newest_update_per_peer(rng, history, clock):
    buffer = make_buffer(history, clock)
    update = make_updates(rng, 1, base_version=4)[0]
    newer, retrained = changed(update, base_version=5), changed(update, base_version=5)
    assert buffer.add(update)
    assert buffer.add(newer)
    assert not buffer.add(update)  # arrived late
    assert buffer.add(retrained)
    assert buffer.take() == [retrained]


@pytest.mark.parametrize(
    "changes", [{"base_version": 1}, {"vector": np.full(DIM, np.nan)}]
)
def test_buffer_does_not_count_unusable_updates(rng, history, clock, changes):
    buffer = make_buffer(history, clock)
    updates = make_updates(rng, 5)
    assert not buffer.add(changed(updates[0], **changes))
    for update in updates[1:]:
        buffer.add(update)
    assert len(buffer) == 4
    assert not buffer.is_ready()


def test_buffer_saves_later_updates_for_the_next_round(rng, history, clock):
    buffer = make_buffer(history, clock)
    updates = make_updates(rng, 6)
    for update in updates[:5]:
        buffer.add(update)
    assert buffer.take() == updates[:5]
    buffer.add(updates[5])
    assert buffer.take() == [updates[5]]
    assert buffer.take() == []


@pytest.mark.parametrize(
    "settings",
    [BufferSettings(4, 30, 90), BufferSettings(5, 91, 90), BufferSettings(5, 0, 90)],
)
def test_buffer_refuses_bad_settings(history, settings):
    with pytest.raises(ValueError):
        UpdateBuffer(settings, SETTINGS, history)


def test_buffer_and_aggregate_run_for_many_rounds(rng, clock):
    """peer_00 always attacks and peer_01 is always 3 versions behind."""
    history = VersionHistory(size=4)
    history.add(0, np.zeros(DIM))
    buffer = make_buffer(history, clock)
    for _ in range(20):
        updates = make_updates(rng, 5, base_version=history.version)
        updates[0] = changed(updates[0], vector=updates[0].vector * 10)
        updates[1] = changed(updates[1], base_version=max(0, history.version - 3))
        for update in updates:
            buffer.add(update)
        assert buffer.is_ready()
        new_weights, report = aggregate(buffer.take(), history, SETTINGS)
        assert report.krum_rejected == ["peer_00"]
        history.add(report.version, new_weights)
    assert history.version == 20
