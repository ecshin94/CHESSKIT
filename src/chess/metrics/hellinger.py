"""Hellinger distance metric on probability simplexes.

The Hellinger distance between two probability vectors P, Q is::

    H(P, Q) = (1 / sqrt(2)) * ||sqrt(P) - sqrt(Q)||_2

We map every frame histogram ``H_i`` (Bag-of-Environments count vector)
through the square-root map onto the positive orthant of the unit sphere::

    P_i = (H_i + eps) / (sum(H_i) + K * eps)        # probability simplex
    U_i = sqrt(P_i)                                  # unit sphere, U_i >= 0
    ||U_i||_2 = 1

In this representation the Hellinger chord distance becomes::

    H(P_i, P_j) = sqrt(1 - U_i . U_j)                # range [0, sqrt(2)]

which is a Euclidean distance on the square-root feature space and therefore
admissible as a Gaussian kernel input without further PSD proofs.

This module exposes:
    - ``prepare_hellinger_u_np``  /  ``prepare_hellinger_u_torch``
    - ``hellinger_distance_block``
    - ``hellinger_pairwise_distance_matrix_block``
"""

from typing import Optional

import numpy as np

from ..core import _HAS_TORCH


__all__ = [
    "prepare_hellinger_u_np",
    "prepare_hellinger_u_torch",
    "hellinger_distance_block",
    "hellinger_pairwise_distance_matrix_block",
]


def prepare_hellinger_u_np(H: np.ndarray, fr_eps: float) -> np.ndarray:
    """Square-root-normalize frame histograms (NumPy).

    Maps ``H_i`` to ``U_i = sqrt(P_i)`` where ``P_i = (H_i + fr_eps) /
    (sum_j H_ij + K * fr_eps)``. The result lies on the positive orthant of
    the unit sphere (``||U_i||_2 == 1``), which makes the Hellinger chord
    distance a plain Euclidean distance in this representation.
    """
    H_ = H.astype(np.float64, copy=False)
    if H_.ndim != 2:
        raise ValueError(f"H must be 2-D (N, K); got shape {H_.shape!r}")
    K = H_.shape[1]
    P = H_ + fr_eps
    P /= (P.sum(axis=1, keepdims=True) + 1e-18)
    U = np.sqrt(P, dtype=np.float64)
    # Numerical hygiene: rows that happen to round to all-zero
    # (only possible when fr_eps == 0) get reset to uniform 1/sqrt(K).
    row_norms = np.linalg.norm(U, axis=1)
    zero_rows = row_norms <= 0.0
    if zero_rows.any():
        U[zero_rows] = 1.0 / np.sqrt(K)
    return U


def prepare_hellinger_u_torch(
    H: np.ndarray,
    fr_eps: float,
    device: str,
):
    """Torch counterpart of :func:`prepare_hellinger_u_np`.

    Returns a float32 tensor of shape ``(N, K)`` with rows on the unit sphere.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for prepare_hellinger_u_torch")
    import torch

    T = torch.from_numpy(H).to(device=device, dtype=torch.float32)
    T = T + fr_eps
    T = T / (T.sum(dim=1, keepdim=True) + 1e-18)
    T = torch.sqrt(T)
    return T


def hellinger_distance_block(U: np.ndarray, u_target: np.ndarray) -> np.ndarray:
    """Hellinger chord distance from every row of ``U`` to the target ``u_target``.

    Returns ``sqrt(1 - clip(U . u_target, -1, 1))`` — i.e. the chord between
    the two square-root probability vectors, which equals
    ``sqrt(2) * H(P, Q_target)`` for the Hellinger metric. Range is
    ``[0, sqrt(2)]``.

    ``U`` is ``(N, K)`` and ``u_target`` is ``(K,)``.
    """
    if U.ndim != 2:
        raise ValueError(f"U must be 2-D (N, K); got shape {U.shape!r}")
    target = np.asarray(u_target, dtype=np.float64).reshape(-1)
    if target.shape[0] != U.shape[1]:
        raise ValueError(
            f"u_target dimension {target.shape[0]} does not match U dim {U.shape[1]}"
        )
    sim = U.astype(np.float64, copy=False) @ target
    np.clip(sim, -1.0, 1.0, out=sim)
    d_sq = np.clip(1.0 - sim, 0.0, 2.0)
    return np.sqrt(d_sq)


def hellinger_pairwise_distance_matrix_block(
    U: np.ndarray,
    block_size: int = 4096,
) -> np.ndarray:
    """Full pairwise Hellinger chord matrix between rows of ``U``.

    Returned matrix ``D`` has ``D[i, j] = sqrt(1 - U_i . U_j)``. Diagonal
    entries are zero by construction. The block size controls peak memory.

    Useful for multiscale bandwidth estimation and small-dataset diagnostics.
    For full-scale datasets prefer chunkwise kNN rather than this materialised
    matrix.
    """
    if U.ndim != 2:
        raise ValueError(f"U must be 2-D (N, K); got shape {U.shape!r}")
    n = U.shape[0]
    U64 = U.astype(np.float64, copy=False)
    D = np.zeros((n, n), dtype=np.float64)
    for lo in range(0, n, block_size):
        hi = min(lo + block_size, n)
        sim = U64[lo:hi] @ U64.T
        np.clip(sim, -1.0, 1.0, out=sim)
        block_d = np.sqrt(np.clip(1.0 - sim, 0.0, 2.0))
        D[lo:hi] = block_d
    return D
