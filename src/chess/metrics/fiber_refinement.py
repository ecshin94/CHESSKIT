"""First-moment refinement of non-singleton Hard-CHESS fibers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist, squareform

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    fcluster = linkage = pdist = squareform = None
    _HAS_SCIPY = False


@dataclass(frozen=True)
class FiberRefinement:
    """Clustering and medoid result for one Hard-CHESS fiber."""

    fiber_id: int
    frame_ids: np.ndarray
    labels: np.ndarray
    medoid_frame_ids: np.ndarray
    max_cluster_diameter: float


def first_residual_moment(
    embedding: np.ndarray,
    centers: np.ndarray,
    *,
    assign_batch: int = 200_000,
) -> np.ndarray:
    """Compute frame-normalized, hard-codeword first residual moments.

    Each atom is assigned to its nearest codeword and contributes ``z_i-c_a``
    to that codeword block. All blocks are normalized by the total number of
    atoms in the frame. Empty blocks remain zero.
    """
    Z = np.ascontiguousarray(embedding, dtype=np.float32)
    C = np.ascontiguousarray(centers, dtype=np.float32)
    if Z.ndim != 2 or C.ndim != 2 or Z.shape[1] != C.shape[1]:
        raise ValueError("embedding and codebook centers must be aligned 2D arrays")
    if C.shape[0] == 0:
        raise ValueError("moment=1 requires at least one codebook center")
    step = int(assign_batch)
    if step <= 0:
        raise ValueError("sample.assign_batch must be positive")

    sums = np.zeros((C.shape[0], C.shape[1]), dtype=np.float64)
    center_sq = np.sum(C * C, axis=1, dtype=np.float64)
    for lo in range(0, Z.shape[0], step):
        block = Z[lo : min(lo + step, Z.shape[0])]
        block_sq = np.sum(block * block, axis=1, dtype=np.float64)
        d2 = block_sq[:, None] - 2.0 * (block @ C.T) + center_sq[None, :]
        labels = np.argmin(d2, axis=1)
        residuals = block.astype(np.float64, copy=False) - C[labels].astype(np.float64, copy=False)
        np.add.at(sums, labels, residuals)
    if Z.shape[0]:
        sums /= float(Z.shape[0])
    return sums.astype(np.float32, copy=False)


def _cluster_and_select_medoids(
    X: np.ndarray,
    frame_ids: np.ndarray,
    *,
    epsilon_R: float,
    hard_center_id: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, float]:
    if not _HAS_SCIPY:
        raise RuntimeError("scipy is required for moment=1 fiber refinement")
    eps = float(epsilon_R)
    if eps < 0.0:
        raise ValueError("sample.epsilon_R must be non-negative")

    n = int(frame_ids.size)
    if n == 1:
        return np.ones(1, dtype=np.int32), frame_ids.copy(), 0.0

    condensed = pdist(np.asarray(X, dtype=np.float64), metric="euclidean")
    distances = squareform(condensed).astype(np.float32, copy=False)
    if n == 2:
        labels = np.asarray(
            [1, 1] if float(distances[0, 1]) <= eps else [1, 2],
            dtype=np.int32,
        )
    else:
        labels = fcluster(linkage(condensed, method="complete"), t=eps, criterion="distance").astype(
            np.int32, copy=False
        )

    hard_local = None
    if hard_center_id is not None:
        hits = np.flatnonzero(frame_ids == int(hard_center_id))
        if hits.size:
            hard_local = int(hits[0])

    cluster_ids = [int(value) for value in np.unique(labels)]
    if hard_local is not None:
        hard_cluster = int(labels[hard_local])
        cluster_ids = [hard_cluster] + [value for value in cluster_ids if value != hard_cluster]

    medoids = []
    max_diameter = 0.0
    for cluster_id in cluster_ids:
        members = np.flatnonzero(labels == cluster_id)
        cluster_distances = distances[np.ix_(members, members)]
        if cluster_distances.size:
            max_diameter = max(max_diameter, float(np.max(cluster_distances)))
        if hard_local is not None and np.any(members == hard_local):
            medoids.append(hard_local)
        else:
            medoids.append(int(members[np.argmin(np.sum(cluster_distances, axis=1))]))
    return labels, frame_ids[np.asarray(medoids, dtype=np.int64)], max_diameter


def refine_hard_chess_fibers(
    Z_atoms: np.ndarray,
    frame_counts: Sequence[int],
    fiber_labels: Sequence[int],
    centers: np.ndarray,
    hard_center_frame_ids: Sequence[int],
    *,
    epsilon_R: float,
    assign_batch: int = 200_000,
) -> Tuple[list[int], Dict[int, FiberRefinement]]:
    """Refine every non-singleton Voronoi fiber and retain all hard centers."""
    counts = np.asarray(frame_counts, dtype=np.int64).reshape(-1)
    labels_all = np.asarray(fiber_labels, dtype=np.int64).reshape(-1).copy()
    hard_centers = np.asarray(hard_center_frame_ids, dtype=np.int64).reshape(-1)
    if labels_all.size != counts.size:
        raise ValueError("fiber_labels and frame_counts length mismatch")
    if int(np.sum(counts)) != int(np.asarray(Z_atoms).shape[0]):
        raise ValueError("Z_atoms and frame_counts size mismatch")
    if np.any(hard_centers < 0) or np.any(hard_centers >= counts.size):
        raise ValueError("hard_center_frame_ids are out of range")
    if np.unique(hard_centers).size != hard_centers.size:
        raise ValueError("hard_center_frame_ids must be unique")

    # Preserve the defining center of every fiber under exact-distance ties.
    # This also makes the public refinement API uphold its hard-center
    # retention contract when labels came from a generic nearest-neighbor pass.
    labels_all[hard_centers] = np.arange(hard_centers.size, dtype=np.int64)

    offsets = np.concatenate([[0], np.cumsum(counts)])
    selected: list[int] = []
    seen = set()
    details: Dict[int, FiberRefinement] = {}
    for fiber_id in sorted(int(value) for value in np.unique(labels_all) if int(value) >= 0):
        frame_ids = np.flatnonzero(labels_all == fiber_id).astype(np.int64, copy=False)
        hard_center_id = int(hard_centers[fiber_id]) if fiber_id < hard_centers.size else None
        if frame_ids.size == 1:
            medoids = frame_ids.copy()
        else:
            moments = np.stack(
                [
                    first_residual_moment(
                        Z_atoms[int(offsets[fid]) : int(offsets[fid + 1])],
                        centers,
                        assign_batch=assign_batch,
                    ).reshape(-1)
                    for fid in frame_ids
                ],
                axis=0,
            )
            cluster_labels, medoids, max_diameter = _cluster_and_select_medoids(
                moments,
                frame_ids,
                epsilon_R=epsilon_R,
                hard_center_id=hard_center_id,
            )
            details[fiber_id] = FiberRefinement(
                fiber_id=fiber_id,
                frame_ids=frame_ids,
                labels=cluster_labels,
                medoid_frame_ids=medoids,
                max_cluster_diameter=max_diameter,
            )
        for frame_id in medoids:
            value = int(frame_id)
            if value not in seen:
                seen.add(value)
                selected.append(value)
    # Defensive contract check: refinement may add representatives but must
    # never remove a Hard-CHESS center.
    for frame_id in hard_centers:
        value = int(frame_id)
        if value not in seen:
            seen.add(value)
            selected.append(value)
    return selected, details


__all__ = ["FiberRefinement", "first_residual_moment", "refine_hard_chess_fibers"]
