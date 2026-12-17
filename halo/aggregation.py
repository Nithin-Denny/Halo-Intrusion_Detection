"""Robust asynchronous aggregation.

F08: FedSVD projection that corrects stale deltas.
F09: Krum rejection of poisoned deltas.

Also holds the global version history, the update buffer that decides when a
round starts, and aggregate(), which applies Krum first and then FedSVD.

Everything here works on flat NumPy vectors. peer.py turns each DeltaMessage
into an Update, so this module needs no network or PyTorch code.

Tasks: 1.6, 2.6, 3.4. Owner: Divya.
"""

import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import pdist, squareform

logger = logging.getLogger(__name__)

# Log labels for updates that cannot be used
INVALID = "invalid_update"
STALE = "stale_dropped"


@dataclass(frozen=True, eq=False)
class Update:
    """One peer's weight delta. Internal type, never sent over the network."""

    peer_id: str
    base_version: int
    vector: np.ndarray
    n_samples: int  # logged only: a peer could lie about it to gain influence


@dataclass(frozen=True)
class AggregationSettings:
    """Values from config.yaml that aggregate() needs."""

    assumed_attackers: int  # peers.assumed_attackers (Krum f)
    step_size: float  # federated.step_size (FedSVD eta)
    zero_drift_eps: float  # federated.zero_drift_eps
    max_staleness: int  # federated.max_staleness


@dataclass(frozen=True)
class BufferSettings:
    """Values from federated.buffer in config.yaml that UpdateBuffer needs."""

    k: int
    timeout_s: float
    hard_cap_s: float


@dataclass
class AggregationReport:
    """What happened in one aggregate() call. The lists hold peer IDs."""

    version: int  # version of the returned weights
    used: list[str] = field(default_factory=list)
    krum_rejected: list[str] = field(default_factory=list)
    stale_dropped: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    ahead: list[str] = field(default_factory=list)  # claim a newer version than ours
    krum_skipped: bool = False
    size_limited: list[str] = field(default_factory=list)  # only if Krum was skipped


class KrumResult(NamedTuple):
    """Outcome of krum(). Both lists are in peer ID order."""

    kept: list[Update]
    rejected: list[Update]
    scores: dict[str, float]


class VersionHistory:
    """Ring buffer of the last `size` global versions, including the current one.

    Correcting a delta that is s versions old needs size >= s + 1.
    """

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(f"History size must be at least 1, got {size}.")
        self._size = size
        self._entries: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, version: int, weights: np.ndarray) -> None:
        """Store a copy of `weights` as the new current version."""
        if self._entries and version <= self.version:
            raise ValueError(
                f"Version {version} is not newer than the current {self.version}."
            )
        stored = np.array(weights)
        stored.flags.writeable = False
        self._entries[version] = stored
        if len(self._entries) > self._size:
            self._entries.popitem(last=False)

    def get(self, version: int) -> np.ndarray | None:
        """Return the weights of `version`, or None if they are not stored."""
        return self._entries.get(version)

    @property
    def version(self) -> int:
        """The current version."""
        if not self._entries:
            raise ValueError("The version history is empty.")
        return next(reversed(self._entries))

    @property
    def weights(self) -> np.ndarray:
        """The current weights (read-only)."""
        return self._entries[self.version]


class UpdateBuffer:
    """Collects updates and decides when there are enough to aggregate.

    Holds at most one update per peer, the newest. The peer's own update is added
    like any other and counts towards k. The clock starts at the first update of
    a round. Not thread-safe: call it from the event loop, and only run
    aggregate() in a background thread.
    """

    def __init__(
        self,
        settings: BufferSettings,
        aggregation: AggregationSettings,
        history: VersionHistory,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        needed = min_updates_for_krum(aggregation.assumed_attackers)
        if settings.k < needed:
            raise ValueError(f"Buffer k must be at least {needed}, got {settings.k}.")
        if not 0 < settings.timeout_s <= settings.hard_cap_s:
            raise ValueError("Buffer needs 0 < timeout_s <= hard_cap_s.")
        self._settings = settings
        self._needed_for_krum = needed
        self._max_staleness = aggregation.max_staleness
        self._history = history
        self._clock = clock
        self._updates: dict[str, Update] = {}
        self._started_at = 0.0

    def __len__(self) -> int:
        return len(self._updates)

    def add(self, update: Update) -> bool:
        """Store an update and return True, or return False if it is refused.

        Unusable updates are refused here so that they never count towards k.
        Otherwise one stale update could leave too few for Krum.
        """
        refusal = _find_refusal(update, self._history, self._max_staleness)
        if refusal:
            logger.warning("%s: sender=%s, %s", refusal[0], update.peer_id, refusal[1])
            return False
        stored = self._updates.get(update.peer_id)
        if stored and update.base_version < stored.base_version:
            return False  # an older update that arrived late
        if not self._updates:
            self._started_at = self._clock()
        self._updates[update.peer_id] = update
        return True

    def is_ready(self) -> bool:
        """Return True if a round should start now."""
        count = len(self._updates)
        if count == 0:
            return False
        waited = self._clock() - self._started_at
        return (
            count >= self._settings.k
            or waited >= self._settings.hard_cap_s
            or (waited >= self._settings.timeout_s and count >= self._needed_for_krum)
        )

    def take(self) -> list[Update]:
        """Empty the buffer and return its updates, ready for aggregate()."""
        updates = list(self._updates.values())
        if updates:
            waited = self._clock() - self._started_at
            logger.info("buffer: %d updates after %.1f s", len(updates), waited)
        self._updates = {}
        return updates


def project_delta(
    delta: np.ndarray, drift: np.ndarray, zero_drift_eps: float
) -> np.ndarray:
    """Return the part of `delta` orthogonal to `drift` (FedSVD).

    `drift` is the current weights minus the weights the delta was trained from.
    If it is (almost) zero the delta is fresh and is returned unchanged.
    """
    delta = np.asarray(delta, dtype=np.float64)
    drift = np.asarray(drift, dtype=np.float64)
    norm = np.linalg.norm(drift)
    if norm < zero_drift_eps:
        return delta.copy()
    direction = drift / norm
    return delta - (delta @ direction) * direction


def min_updates_for_krum(assumed_attackers: int) -> int:
    """Return the fewest updates Krum needs to tolerate that many attackers."""
    return 2 * assumed_attackers + 3


def krum(updates: Sequence[Update], assumed_attackers: int) -> KrumResult:
    """Keep the n - f updates that lie closest to their neighbours.

    Each update is scored by the sum of squared Euclidean distances to its
    n - f - 2 nearest neighbours, and the f highest scores are rejected. Ties
    are broken by peer ID, so arrival order never changes the result.
    """
    n, f = len(updates), assumed_attackers
    if f < 0:
        raise ValueError(f"assumed_attackers cannot be negative, got {f}.")
    if n < min_updates_for_krum(f):
        raise ValueError(
            f"Krum needs at least {min_updates_for_krum(f)} updates for f = {f}, "
            f"got {n}."
        )
    ordered = sorted(updates, key=lambda u: u.peer_id)
    vectors = np.stack([np.asarray(u.vector, dtype=np.float64) for u in ordered])
    distances = squareform(pdist(vectors, "sqeuclidean"))
    np.fill_diagonal(distances, np.inf)  # an update is not its own neighbour
    nearest = np.sort(distances, axis=1)[:, : n - f - 2]
    scores = {u.peer_id: float(s) for u, s in zip(ordered, nearest.sum(axis=1))}

    ranked = sorted(ordered, key=lambda u: (scores[u.peer_id], u.peer_id))
    rejected_ids = {u.peer_id for u in ranked[n - f :]}
    return KrumResult(
        kept=[u for u in ordered if u.peer_id not in rejected_ids],
        rejected=[u for u in ordered if u.peer_id in rejected_ids],
        scores=scores,
    )


def limit_sizes(updates: Sequence[Update]) -> tuple[list[Update], list[str]]:
    """Shrink oversized updates to the median size, for rounds without Krum.

    Returns the updates and the IDs of the shrunk ones. With an even count the
    lower of the two middle sizes is used, so one huge update cannot raise the
    limit. This stops oversized updates only, not reversed ones, and a single
    update has nothing to be compared with.
    """
    sizes = [float(np.linalg.norm(u.vector.astype(np.float64))) for u in updates]
    limit = sorted(sizes)[(len(sizes) - 1) // 2]
    limited, shrunk = [], []
    for update, size in zip(updates, sizes):
        if size > limit:
            logger.info(
                "size_limited: sender=%s, size=%.6g, limit=%.6g",
                update.peer_id,
                size,
                limit,
            )
            vector = update.vector.astype(np.float64) * (limit / size)
            update = replace(update, vector=vector)
            shrunk.append(update.peer_id)
        limited.append(update)
    return limited, shrunk


def compare_to_kept(update: Update, kept: Sequence[Update]) -> tuple[float, float]:
    """Compare a rejected update with the kept ones, to help explain the rejection.

    Returns its size relative to their median size, and its cosine similarity to
    their mean (1 = same direction, 0 = unrelated or empty, -1 = opposite). A
    large size or a negative similarity is suspicious. Normal values can still
    come from either an attacker or an honest peer with unusual data.
    """
    vector = np.asarray(update.vector, dtype=np.float64)
    others = np.stack([np.asarray(u.vector, dtype=np.float64) for u in kept])
    size = np.linalg.norm(vector)
    median_size = np.median(np.linalg.norm(others, axis=1))
    mean = others.mean(axis=0)
    norms = size * np.linalg.norm(mean)
    size_ratio = size / median_size if median_size > 0 else np.inf
    similarity = vector @ mean / norms if norms > 0 else 0.0
    return float(size_ratio), float(similarity)


def aggregate(
    updates: Sequence[Update], history: VersionHistory, settings: AggregationSettings
) -> tuple[np.ndarray, AggregationReport]:
    """Combine buffered updates into new global weights: Krum, then FedSVD.

    Takes at most one update per peer. Does not change `history`: if
    report.version went up, the caller adds the new weights to it. If no update
    is usable, the current weights and version are returned.
    """
    peer_ids = [u.peer_id for u in updates]
    if len(set(peer_ids)) != len(peer_ids):
        raise ValueError("aggregate() takes at most one update per peer.")

    report = AggregationReport(version=history.version)
    kept = _filter_usable(updates, history, settings.max_staleness, report)
    if not kept:
        logger.warning("aggregate: no usable updates, version stays %d", report.version)
        return history.weights.copy(), report

    kept = _apply_krum(kept, history.version, settings.assumed_attackers, report)
    corrected = [
        project_delta(u.vector, _drift_since(u, history), settings.zero_drift_eps)
        for u in kept
    ]
    step = settings.step_size * np.mean(corrected, axis=0)
    new_weights = (history.weights + step).astype(history.weights.dtype)

    report.version = history.version + 1
    report.used = [u.peer_id for u in kept]
    logger.info(
        "aggregate: version %d from %s",
        report.version,
        ", ".join(f"{u.peer_id} (n_samples={u.n_samples})" for u in kept),
    )
    return new_weights, report


def _filter_usable(
    updates: Sequence[Update],
    history: VersionHistory,
    max_staleness: int,
    report: AggregationReport,
) -> list[Update]:
    """Return the usable updates in peer ID order and note the others in `report`."""
    usable = []
    for update in sorted(updates, key=lambda u: u.peer_id):
        refusal = _find_refusal(update, history, max_staleness)
        if refusal:
            label, reason = refusal
            logger.warning("%s: sender=%s, %s", label, update.peer_id, reason)
            dropped = report.stale_dropped if label == STALE else report.invalid
            dropped.append(update.peer_id)
            continue

        if update.base_version > history.version:
            logger.warning(
                "peer_ahead: sender=%s is %d versions ahead, treating its delta as "
                "fresh",
                update.peer_id,
                update.base_version - history.version,
            )
            report.ahead.append(update.peer_id)
        usable.append(update)
    return usable


def _find_refusal(
    update: Update, history: VersionHistory, max_staleness: int
) -> tuple[str, str] | None:
    """Return (log label, reason) if an update cannot be used, or None if it can."""
    problem = _find_problem(update, history.weights.shape)
    if problem:
        return INVALID, problem
    staleness = history.version - update.base_version
    forgotten = staleness >= 0 and history.get(update.base_version) is None
    if staleness > max_staleness or forgotten:
        return STALE, f"staleness={staleness}"
    return None


def _find_problem(update: Update, shape: tuple[int, ...]) -> str | None:
    """Return why an update is malformed, or None if it is fine."""
    if update.base_version < 0:
        return f"negative base_version {update.base_version}"
    if update.vector.shape != shape:
        return f"delta shape {update.vector.shape}, expected {shape}"
    if not np.isfinite(update.vector).all():
        return "delta contains NaN or Inf"
    return None


def _apply_krum(
    updates: list[Update],
    version: int,
    assumed_attackers: int,
    report: AggregationReport,
) -> list[Update]:
    """Return the updates Krum keeps, or all with limited sizes if too few."""
    needed = min_updates_for_krum(assumed_attackers)
    if len(updates) < needed:
        logger.warning("krum_skipped: %d updates, need %d", len(updates), needed)
        report.krum_skipped = True
        limited, report.size_limited = limit_sizes(updates)
        return limited

    result = krum(updates, assumed_attackers)
    for update in result.rejected:
        size_ratio, similarity = compare_to_kept(update, result.kept)
        logger.info(
            "krum_rejected: sender=%s, score=%.6g, staleness=%d, size_ratio=%.2f, "
            "similarity=%.2f",
            update.peer_id,
            result.scores[update.peer_id],
            version - update.base_version,
            size_ratio,
            similarity,
        )
    report.krum_rejected = [u.peer_id for u in result.rejected]
    return result.kept


def _drift_since(update: Update, history: VersionHistory) -> np.ndarray:
    """Return how far the global weights moved since the update's base version."""
    current = history.weights.astype(np.float64)
    if update.base_version > history.version:
        return np.zeros_like(current)  # the sender is ahead: treat as fresh
    return current - history.get(update.base_version)
