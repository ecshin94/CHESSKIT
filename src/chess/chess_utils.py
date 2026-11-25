"""Helper routines specific to CHESS selection.

This module exposes codebook fitting and bag-of-embeddings histogram
construction originally defined in the monolithic script.
"""
import atexit
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .core import info, _pct_bin, fmt_count, fmt_progress

__all__ = [
    "fit_boe_codebook",
    "fit_soft_boe_bandwidth",
    "fit_kme_rff_basis",
    "build_frame_boe_hist",
    "build_frame_kme",
    "project_frame_kme",
    "build_kme_streaming_params",
    "compute_kme_for_frames",
]

try:
    from sklearn.cluster import MiniBatchKMeans
    _HAS_SK = True
except ImportError:  # pragma: no cover
    MiniBatchKMeans = None
    _HAS_SK = False


def _cleanup_kme_memmap(path: str) -> None:
    """Remove a KME memmap temporary file at process exit."""
    try:
        if os.path.exists(path):
            os.unlink(path)
    except Exception:
        pass


def _resolve_torch_accelerator(device_preference: str = "auto") -> Optional[str]:
    """Return an available Torch accelerator, or ``None`` for the NumPy path."""
    pref = str(device_preference).strip().lower()
    if pref == "cpu":
        return None
    try:
        import torch
    except ImportError:
        return None
    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return None
    if pref.startswith("cuda") and torch.cuda.is_available():
        return pref
    if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return None


def _resolve_boe_multi_gpu_devices(
    multi_gpu: bool,
    device_preference: str = "auto",
) -> List[str]:
    """Return visible CUDA devices eligible for frame-sharded BoE work."""
    if not multi_gpu:
        return []
    pref = str(device_preference).strip().lower()
    if pref in {"cpu", "mps"} or pref.startswith("cuda:"):
        return []
    if pref not in {"auto", "cuda"}:
        return []
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    return [f"cuda:{idx}" for idx in range(torch.cuda.device_count())]


def _balanced_frame_shards(
    frame_counts: Sequence[int],
    n_shards: int,
) -> List[Tuple[int, int, int, int]]:
    """Split contiguous frames into atom-balanced, non-overlapping shards.

    Each tuple is ``(frame_lo, frame_hi, atom_lo, atom_hi)``.  Keeping frame
    boundaries intact lets every device construct its histogram locally, so
    the final merge is a concatenate rather than a cross-device reduction.
    """
    counts = np.asarray(frame_counts, dtype=np.int64)
    n_frames = int(counts.size)
    if n_frames == 0:
        return []
    n_parts = max(1, min(int(n_shards), n_frames))
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    boundaries = [0]
    for shard_idx in range(1, n_parts):
        target = int(round(int(offsets[-1]) * shard_idx / n_parts))
        boundary = int(np.searchsorted(offsets, target, side="left"))
        min_boundary = boundaries[-1] + 1
        max_boundary = n_frames - (n_parts - shard_idx)
        boundaries.append(min(max(boundary, min_boundary), max_boundary))
    boundaries.append(n_frames)
    return [
        (frame_lo, frame_hi, int(offsets[frame_lo]), int(offsets[frame_hi]))
        for frame_lo, frame_hi in zip(boundaries[:-1], boundaries[1:])
    ]


def _nearest_soft_distances_np(
    X: np.ndarray,
    centers: np.ndarray,
    top_m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted nearest-center squared distances and center indices."""
    Xf = np.asarray(X, dtype=np.float32)
    Cf = np.asarray(centers, dtype=np.float32)
    x_sq = np.sum(Xf * Xf, axis=1, keepdims=True)
    c_sq = np.sum(Cf * Cf, axis=1, keepdims=True).T
    d2 = x_sq - 2.0 * (Xf @ Cf.T) + c_sq
    np.maximum(d2, 0.0, out=d2)

    m = min(max(1, int(top_m)), int(Cf.shape[0]))
    if m < Cf.shape[0]:
        idx = np.argpartition(d2, kth=m - 1, axis=1)[:, :m]
        values = np.take_along_axis(d2, idx, axis=1)
    else:
        idx = np.broadcast_to(np.arange(Cf.shape[0], dtype=np.int64), d2.shape).copy()
        values = d2
    order = np.argsort(values, axis=1)
    return (
        np.take_along_axis(values, order, axis=1),
        np.take_along_axis(idx, order, axis=1).astype(np.int64, copy=False),
    )


def _truncate_soft_weights_np(
    nearest_d2: np.ndarray,
    sigma: float,
    keep_mass: float,
) -> np.ndarray:
    """Build normalized soft weights and retain the smallest prefix mass."""
    scale = max(float(2.0 * sigma * sigma), 1e-30)
    logits = -nearest_d2.astype(np.float64, copy=False) / scale
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= np.sum(weights, axis=1, keepdims=True) + 1e-30

    cumulative = np.cumsum(weights, axis=1)
    n_keep = np.sum(cumulative < float(keep_mass), axis=1) + 1
    n_keep = np.clip(n_keep, 1, weights.shape[1])
    mask = np.arange(weights.shape[1])[None, :] < n_keep[:, None]
    weights *= mask
    weights /= np.sum(weights, axis=1, keepdims=True) + 1e-30
    return weights


def _estimate_soft_sigma(
    Z_atoms: np.ndarray,
    centers: np.ndarray,
    *,
    target_leakage: float,
    top_m: int,
    subsample_atoms: int,
    bisect_tol: float,
) -> tuple[float, float]:
    """Estimate sigma so mean non-nearest assignment mass matches a target.

    Leakage is defined as ``mean(1 - q_nearest)`` before ``keep_mass``
    truncation.  An evenly spaced atom subsample keeps the estimate
    deterministic across CPU and GPU hosts.
    """
    n_atoms = int(Z_atoms.shape[0])
    if n_atoms == 0:
        return 1.0, 0.0
    m = min(max(1, int(top_m)), int(centers.shape[0]))
    target = float(target_leakage)
    tol = max(float(bisect_tol), 1e-8)
    if not 0.0 <= target < 1.0:
        raise ValueError(f"soft_target_leakage must be in [0, 1), got {target_leakage!r}")
    if m == 1:
        if target > tol:
            raise ValueError("soft_top_m=1 can only realize zero leakage")
        return 1.0, 0.0

    max_leakage = 1.0 - 1.0 / float(m)
    if target >= max_leakage:
        raise ValueError(
            f"soft_target_leakage={target:g} is not attainable with soft_top_m={m}; "
            f"use a value below {max_leakage:g}"
        )

    n_sub = min(n_atoms, max(1, int(subsample_atoms)))
    sub_idx = np.linspace(0, n_atoms - 1, num=n_sub, dtype=np.int64)
    nearest_parts = []
    # Bound the temporary full distance matrix used for sigma fitting.
    fit_batch = max(1, min(n_sub, 2_000_000 // max(1, int(centers.shape[0]))))
    for lo in range(0, n_sub, fit_batch):
        hi = min(lo + fit_batch, n_sub)
        nearest_d2, _ = _nearest_soft_distances_np(Z_atoms[sub_idx[lo:hi]], centers, m)
        nearest_parts.append(nearest_d2.astype(np.float64, copy=False))
    nearest = np.concatenate(nearest_parts, axis=0)

    def _leakage(sigma: float) -> float:
        scale = max(2.0 * float(sigma) ** 2, 1e-30)
        logits = -nearest / scale
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        q_nearest = exp_logits[:, 0] / (np.sum(exp_logits, axis=1) + 1e-30)
        return float(np.mean(1.0 - q_nearest))

    positive_gap = nearest[:, 1:] - nearest[:, :1]
    positive_gap = positive_gap[np.isfinite(positive_gap) & (positive_gap > 0.0)]
    scale_hint = float(np.sqrt(np.median(positive_gap))) if positive_gap.size else 1.0
    low = max(1e-8, scale_hint * 1e-8)
    low_leakage = _leakage(low)
    if target <= low_leakage + tol:
        return low, low_leakage

    high = max(scale_hint, low * 2.0)
    high_leakage = _leakage(high)
    for _ in range(60):
        if high_leakage >= target:
            break
        high *= 2.0
        high_leakage = _leakage(high)

    sigma = high
    achieved = high_leakage
    for _ in range(80):
        sigma = 0.5 * (low + high)
        achieved = _leakage(sigma)
        if abs(achieved - target) <= tol:
            break
        if achieved < target:
            low = sigma
        else:
            high = sigma
    return float(sigma), float(achieved)


def fit_soft_boe_bandwidth(
    Z_atoms: np.ndarray,
    kmeans,
    *,
    target_leakage: float = 0.05,
    top_m: int = 16,
    subsample_atoms: int = 100000,
    bisect_tol: float = 1e-3,
) -> Tuple[float, float]:
    """Fit a Soft-CHESS bandwidth for later fixed-basis inference.

    Pass the returned ``sigma`` to :func:`build_frame_boe_hist` as
    ``soft_sigma`` to assign new embeddings without recalibration.
    """
    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    effective_top_m = min(int(top_m), int(centers.shape[0]))
    return _estimate_soft_sigma(
        np.asarray(Z_atoms, dtype=np.float32),
        centers,
        target_leakage=float(target_leakage),
        top_m=effective_top_m,
        subsample_atoms=int(subsample_atoms),
        bisect_tol=float(bisect_tol),
    )


def _build_soft_boe_numpy(
    Z_atoms: np.ndarray,
    frames_idx: np.ndarray,
    centers: np.ndarray,
    *,
    n_frames: int,
    sigma: float,
    top_m: int,
    keep_mass: float,
    assign_batch: int,
    log_step_pct: int,
    return_labels: bool,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """CPU reference implementation of batched Soft-CHESS assignment."""
    K = int(centers.shape[0])
    H = np.zeros((n_frames, K), dtype=np.float64)
    labels_all = np.empty((Z_atoms.shape[0],), dtype=np.int32) if return_labels else None
    last_bin = -1
    for i in range(0, Z_atoms.shape[0], assign_batch):
        j = min(i + assign_batch, Z_atoms.shape[0])
        nearest_d2, nearest_idx = _nearest_soft_distances_np(Z_atoms[i:j], centers, top_m)
        weights = _truncate_soft_weights_np(nearest_d2, sigma, keep_mass)
        frame_batch = frames_idx[i:j]
        np.add.at(
            H,
            (np.repeat(frame_batch, nearest_idx.shape[1]), nearest_idx.reshape(-1)),
            weights.reshape(-1),
        )
        if labels_all is not None:
            labels_all[i:j] = nearest_idx[:, 0].astype(np.int32, copy=False)
        pct = 100.0 * j / max(1, Z_atoms.shape[0])
        bin_idx = _pct_bin(pct, log_step_pct)
        if bin_idx > last_bin or j == Z_atoms.shape[0]:
            info(f"  - soft assignment progress: {fmt_progress(j, Z_atoms.shape[0], pct)}")
            last_bin = bin_idx
    return H.astype(np.float32, copy=False), labels_all


def _build_soft_boe_torch(
    Z_atoms: np.ndarray,
    frames_idx: np.ndarray,
    centers: np.ndarray,
    *,
    n_frames: int,
    sigma: float,
    top_m: int,
    keep_mass: float,
    assign_batch: int,
    log_step_pct: int,
    return_labels: bool,
    accelerator: str,
    log_progress: bool = True,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Torch accelerator implementation of batched Soft-CHESS assignment."""
    import torch

    K = int(centers.shape[0])
    m = min(max(1, int(top_m)), K)
    centers_t = torch.as_tensor(centers, dtype=torch.float32, device=accelerator)
    center_sq_t = torch.sum(centers_t * centers_t, dim=1)
    hist_t = torch.zeros(n_frames * K, dtype=torch.float32, device=accelerator)
    labels_all = np.empty((Z_atoms.shape[0],), dtype=np.int32) if return_labels else None
    denom = max(2.0 * float(sigma) ** 2, 1e-30)
    last_bin = -1

    for i in range(0, Z_atoms.shape[0], assign_batch):
        j = min(i + assign_batch, Z_atoms.shape[0])
        x_t = torch.as_tensor(
            np.ascontiguousarray(Z_atoms[i:j], dtype=np.float32), device=accelerator
        )
        x_sq_t = torch.sum(x_t * x_t, dim=1)
        d2_t = x_sq_t[:, None] - 2.0 * (x_t @ centers_t.T) + center_sq_t[None, :]
        d2_t.clamp_min_(0.0)
        nearest_d2_t, nearest_idx_t = torch.topk(
            d2_t, k=m, dim=1, largest=False, sorted=True
        )
        weights_t = torch.softmax(-nearest_d2_t / denom, dim=1)
        cumulative_t = torch.cumsum(weights_t, dim=1)
        n_keep_t = torch.sum(cumulative_t < float(keep_mass), dim=1) + 1
        n_keep_t.clamp_(min=1, max=m)
        positions_t = torch.arange(m, device=accelerator)[None, :]
        weights_t *= positions_t < n_keep_t[:, None]
        weights_t /= torch.sum(weights_t, dim=1, keepdim=True).clamp_min_(1e-30)

        frame_t = torch.as_tensor(frames_idx[i:j], dtype=torch.int64, device=accelerator)
        flat_idx_t = frame_t[:, None] * K + nearest_idx_t
        hist_t.scatter_add_(0, flat_idx_t.reshape(-1), weights_t.reshape(-1))
        if labels_all is not None:
            labels_all[i:j] = nearest_idx_t[:, 0].cpu().numpy().astype(np.int32, copy=False)
        pct = 100.0 * j / max(1, Z_atoms.shape[0])
        bin_idx = _pct_bin(pct, log_step_pct)
        if log_progress and (bin_idx > last_bin or j == Z_atoms.shape[0]):
            info(f"  - soft assignment progress: {fmt_progress(j, Z_atoms.shape[0], pct)}")
            last_bin = bin_idx

    H = hist_t.reshape(n_frames, K).cpu().numpy()
    return H.astype(np.float32, copy=False), labels_all


def _build_hard_boe_torch(
    Z_atoms: np.ndarray,
    frames_idx: np.ndarray,
    centers: np.ndarray,
    *,
    n_frames: int,
    assign_batch: int,
    log_step_pct: int,
    return_labels: bool,
    accelerator: str,
    log_progress: bool = True,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Torch implementation that fuses hard assignment and histogramming."""
    import torch

    K = int(centers.shape[0])
    centers_t = torch.as_tensor(centers, dtype=torch.float32, device=accelerator)
    center_sq_t = torch.sum(centers_t * centers_t, dim=1)
    hist_t = torch.zeros(n_frames * K, dtype=torch.float32, device=accelerator)
    labels_all = np.empty((Z_atoms.shape[0],), dtype=np.int32) if return_labels else None
    last_bin = -1

    for i in range(0, Z_atoms.shape[0], assign_batch):
        j = min(i + assign_batch, Z_atoms.shape[0])
        x_t = torch.as_tensor(
            np.ascontiguousarray(Z_atoms[i:j], dtype=np.float32), device=accelerator
        )
        x_sq_t = torch.sum(x_t * x_t, dim=1)
        d2_t = x_sq_t[:, None] - 2.0 * (x_t @ centers_t.T) + center_sq_t[None, :]
        labels_t = torch.argmin(d2_t, dim=1)
        frame_t = torch.as_tensor(frames_idx[i:j], dtype=torch.int64, device=accelerator)
        flat_t = frame_t * K + labels_t
        hist_t.scatter_add_(0, flat_t, torch.ones_like(flat_t, dtype=torch.float32))
        if labels_all is not None:
            labels_all[i:j] = labels_t.cpu().numpy().astype(np.int32, copy=False)
        pct = 100.0 * j / max(1, Z_atoms.shape[0])
        bin_idx = _pct_bin(pct, log_step_pct)
        if log_progress and (bin_idx > last_bin or j == Z_atoms.shape[0]):
            info(f"  - assignment progress: {fmt_progress(j, Z_atoms.shape[0], pct)}")
            last_bin = bin_idx

    H = hist_t.reshape(n_frames, K).cpu().numpy()
    return H.astype(np.float32, copy=False), labels_all


def _run_frame_sharded_boe_torch(
    Z_atoms: np.ndarray,
    frame_counts: Sequence[int],
    centers: np.ndarray,
    *,
    devices: Sequence[str],
    assign_batch: int,
    log_step_pct: int,
    return_labels: bool,
    soft_chess: bool,
    sigma: float = 1.0,
    top_m: int = 1,
    keep_mass: float = 1.0,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Run fused assignment/histogram work concurrently on frame shards."""
    shards = _balanced_frame_shards(frame_counts, len(devices))
    active_devices = list(devices[: len(shards)])
    counts = np.asarray(frame_counts, dtype=np.int64)

    def _run_one(device: str, shard: Tuple[int, int, int, int]):
        frame_lo, frame_hi, atom_lo, atom_hi = shard
        local_counts = counts[frame_lo:frame_hi]
        local_frame_ids = np.repeat(
            np.arange(frame_hi - frame_lo, dtype=np.int64), local_counts
        )
        common = dict(
            n_frames=frame_hi - frame_lo,
            assign_batch=assign_batch,
            log_step_pct=log_step_pct,
            return_labels=return_labels,
            accelerator=device,
            log_progress=False,
        )
        local_atoms = Z_atoms[atom_lo:atom_hi]
        if soft_chess:
            return _build_soft_boe_torch(
                local_atoms,
                local_frame_ids,
                centers,
                sigma=sigma,
                top_m=top_m,
                keep_mass=keep_mass,
                **common,
            )
        return _build_hard_boe_torch(
            local_atoms,
            local_frame_ids,
            centers,
            **common,
        )

    shard_atoms = [atom_hi - atom_lo for _, _, atom_lo, atom_hi in shards]
    info(
        f"  - Frame shards: {len(shards)} across {', '.join(active_devices)} "
        f"(atoms per shard: {', '.join(f'{value:,}' for value in shard_atoms)})"
    )
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        futures = [
            pool.submit(_run_one, device, shard)
            for device, shard in zip(active_devices, shards)
        ]
        parts = [future.result() for future in futures]

    H = np.concatenate([part[0] for part in parts], axis=0)
    labels = None
    if return_labels:
        labels = np.concatenate([part[1] for part in parts], axis=0)
    info(f"  - assignment progress: {fmt_progress(Z_atoms.shape[0], Z_atoms.shape[0], 100.0)}")
    return H.astype(np.float32, copy=False), labels


def fit_boe_codebook(Z_atoms: np.ndarray, k: int, batch_size: int = 50000, random_state: int = 0, log_step_pct: int = 10):
    """Fit a MiniBatchKMeans codebook on atomic PCA features.

    Returns the trained MiniBatchKMeans object.
    """
    if not _HAS_SK:
        raise RuntimeError("scikit-learn required for BoE codebook")
    N = Z_atoms.shape[0]
    mb = MiniBatchKMeans(
        n_clusters=int(k),
        random_state=int(random_state),
        batch_size=int(min(batch_size, max(1024, N))),
        n_init="auto",
    )
    info("")
    info("BoE codebook fitting:")
    info(f"  - Clusters (k): {k:,}")
    info(f"  - N atoms: {N:,}")
    info(f"  - Batch size: {batch_size:,}")
    info("  - Method: MiniBatchKMeans partial_fit")
    last_bin = -1
    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        mb.partial_fit(Z_atoms[i:j])
        pct = 100.0 * j / N
        bin_idx = _pct_bin(pct, log_step_pct)
        if bin_idx > last_bin or j == N:
            info(f"  - partial_fit progress: {fmt_progress(j, N, pct)}")
            last_bin = bin_idx
    return mb


def build_frame_boe_hist(
    Z_atoms: np.ndarray,
    frame_counts: List[int],
    kmeans,
    assign_batch: int = 200000,
    log_step_pct: int = 10,
    return_labels: bool = False,
    # Soft CHESS options
    soft_chess: bool = False,
    soft_keep_mass: float = 0.99,
    soft_target_leakage: float = 0.05,
    soft_top_m: int = 16,
    soft_subsample_atoms: int = 100000,
    soft_bisect_tol: float = 1e-3,
    soft_sigma: Optional[float] = None,
    compute_device: str = "auto",
    multi_gpu: bool = False,
):
    """Construct frame-level BoE histograms from atom embeddings and codebook.

    ``kmeans`` must be a fitted MiniBatchKMeans.
    ``frame_counts`` contains number of atoms per frame in the same order as
    rows of ``Z_atoms``. When ``return_labels=True``, the per-atom codeword
    labels are returned alongside the frame histogram matrix. Soft CHESS fits
    a Gaussian bandwidth to ``soft_target_leakage`` unless a previously fitted
    ``soft_sigma`` is supplied, computes a nearest-top-m softmax, truncates it
    to ``soft_keep_mass``, and uses the requested Torch accelerator when
    available. With ``multi_gpu=True``, contiguous frames are atom-balanced
    across all visible CUDA devices and histogrammed locally.
    """
    n_frames = len(frame_counts)
    N = Z_atoms.shape[0]
    K = int(kmeans.n_clusters)
    H = np.zeros((n_frames, K), dtype=np.float64)
    labels_all = np.empty((N,), dtype=np.int32) if return_labels else None

    if N != int(np.sum(frame_counts)):
        raise ValueError(
            f"Inconsistent atom counts: Z_atoms has {N:,} rows but "
            f"sum(frame_counts)={int(np.sum(frame_counts)):,}."
        )
    if int(assign_batch) <= 0:
        raise ValueError(f"assign_batch must be positive, got {assign_batch!r}")

    info("")
    info("BoE atom assignment:")
    info(f"  - N atoms: {N:,}")
    info(f"  - Batch size: {assign_batch:,}")
    frames_idx = np.repeat(np.arange(n_frames, dtype=np.int64), frame_counts)
    multi_devices = _resolve_boe_multi_gpu_devices(multi_gpu, compute_device)

    if soft_chess:
        centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
        keep_mass = float(soft_keep_mass)
        if not 0.0 < keep_mass <= 1.0:
            raise ValueError(f"soft_keep_mass must be in (0, 1], got {soft_keep_mass!r}")
        if int(soft_top_m) <= 0:
            raise ValueError(f"soft_top_m must be positive, got {soft_top_m!r}")
        if int(soft_subsample_atoms) <= 0:
            raise ValueError(
                f"soft_subsample_atoms must be positive, got {soft_subsample_atoms!r}"
            )
        if float(soft_bisect_tol) <= 0.0:
            raise ValueError(f"soft_bisect_tol must be positive, got {soft_bisect_tol!r}")
        effective_top_m = min(int(soft_top_m), K)
        if soft_sigma is None:
            sigma, achieved_leakage = fit_soft_boe_bandwidth(
                Z_atoms,
                kmeans,
                target_leakage=float(soft_target_leakage),
                top_m=effective_top_m,
                subsample_atoms=int(soft_subsample_atoms),
                bisect_tol=float(soft_bisect_tol),
            )
            sigma_source = "fitted"
        else:
            sigma = float(soft_sigma)
            if not np.isfinite(sigma) or sigma <= 0.0:
                raise ValueError(
                    f"soft_sigma must be positive and finite, got {soft_sigma!r}"
                )
            achieved_leakage = float("nan")
            sigma_source = "fixed"
        info(
            f"  - Soft CHESS: sigma={sigma:.6g} ({sigma_source}), "
            f"target_leakage={float(soft_target_leakage):.6g}, "
            f"achieved={achieved_leakage:.6g}, top_m={effective_top_m}, "
            f"keep_mass={keep_mass:.6g}"
        )

        if len(multi_devices) > 1:
            try:
                info(
                    f"  - Soft assignment backend: Torch multi-GPU "
                    f"({len(multi_devices)} devices, frame-sharded)"
                )
                H_soft, soft_labels = _run_frame_sharded_boe_torch(
                    Z_atoms,
                    frame_counts,
                    centers,
                    devices=multi_devices,
                    assign_batch=int(assign_batch),
                    log_step_pct=int(log_step_pct),
                    return_labels=bool(return_labels),
                    soft_chess=True,
                    sigma=sigma,
                    top_m=effective_top_m,
                    keep_mass=keep_mass,
                )
                if return_labels:
                    return H_soft, soft_labels
                return H_soft
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
                info("  - Multi-GPU Soft-CHESS ran out of memory; retrying on one device.")

        accelerator = _resolve_torch_accelerator(compute_device)
        if accelerator is not None:
            try:
                info(f"  - Soft assignment backend: Torch ({accelerator})")
                H_soft, soft_labels = _build_soft_boe_torch(
                    Z_atoms,
                    frames_idx,
                    centers,
                    n_frames=n_frames,
                    sigma=sigma,
                    top_m=effective_top_m,
                    keep_mass=keep_mass,
                    assign_batch=int(assign_batch),
                    log_step_pct=int(log_step_pct),
                    return_labels=bool(return_labels),
                    accelerator=accelerator,
                )
                if return_labels:
                    return H_soft, soft_labels
                return H_soft
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                try:
                    import torch

                    if str(accelerator).startswith("cuda"):
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                info("  - GPU Soft-CHESS computation ran out of memory; falling back to NumPy.")

        info("  - Soft assignment backend: NumPy (CPU)")
        H_soft, soft_labels = _build_soft_boe_numpy(
            Z_atoms,
            frames_idx,
            centers,
            n_frames=n_frames,
            sigma=sigma,
            top_m=effective_top_m,
            keep_mass=keep_mass,
            assign_batch=int(assign_batch),
            log_step_pct=int(log_step_pct),
            return_labels=bool(return_labels),
        )
        if return_labels:
            return H_soft, soft_labels
        return H_soft

    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    if len(multi_devices) > 1:
        try:
            info(
                f"  - Assignment backend: Torch multi-GPU "
                f"({len(multi_devices)} devices, frame-sharded)"
            )
            H_hard, hard_labels = _run_frame_sharded_boe_torch(
                Z_atoms,
                frame_counts,
                centers,
                devices=multi_devices,
                assign_batch=int(assign_batch),
                log_step_pct=int(log_step_pct),
                return_labels=bool(return_labels),
                soft_chess=False,
            )
            if return_labels:
                return H_hard, hard_labels
            return H_hard
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
            info("  - Multi-GPU hard-BoE ran out of memory; retrying on one device.")

    accelerator = _resolve_torch_accelerator(compute_device)
    if accelerator is not None:
        # Keep the full histogram on the accelerator and transfer it once. This
        # avoids the CPU ``kmeans.predict`` and ``np.add.at`` bottleneck in the
        # hard-CHESS path while preserving the same H5 output representation.
        try:
            info(f"  - Assignment backend: Torch ({accelerator})")
            H_gpu, labels_gpu = _build_hard_boe_torch(
                Z_atoms,
                frames_idx,
                centers,
                n_frames=n_frames,
                assign_batch=int(assign_batch),
                log_step_pct=int(log_step_pct),
                return_labels=bool(return_labels),
                accelerator=accelerator,
            )
            H = H_gpu.astype(np.float64, copy=False)
            if labels_all is not None:
                labels_all[:] = labels_gpu
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            # The batch distance matrix can fail as well as the histogram
            # itself.  Discard device references before the CPU retry so an
            # automatic backend never turns an otherwise viable run into OOM.
            if str(accelerator).startswith("cuda"):
                import torch

                torch.cuda.empty_cache()
            info("  - GPU hard-BoE computation ran out of memory; falling back to NumPy.")
            H.fill(0.0)
            accelerator = None

    if accelerator is None:
        last_bin = -1
        for i in range(0, N, assign_batch):
            j = min(i + assign_batch, N)
            labels = kmeans.predict(Z_atoms[i:j])
            if labels_all is not None:
                labels_all[i:j] = labels.astype(np.int32, copy=False)
            np.add.at(H, (frames_idx[i:j], labels), 1)
            pct = 100.0 * j / N
            bin_idx = _pct_bin(pct, log_step_pct)
            if bin_idx > last_bin or j == N:
                filled = int(np.count_nonzero(H.sum(axis=1)))
                info(
                    f"  - assignment progress: {fmt_progress(j, N, pct)} | "
                    f"frames_nonzero={fmt_count(filled, n_frames)}"
                )
                last_bin = bin_idx

    H_out = H.astype(np.float32, copy=False)
    if return_labels:
        return H_out, labels_all
    return H_out


def _estimate_rbf_sigma(
    Z_atoms: np.ndarray,
    subsample_atoms: int,
    seed: int,
    sigma_scale: float,
) -> float:
    """Estimate RBF bandwidth with a robust median-distance heuristic."""
    X = np.asarray(Z_atoms, dtype=np.float32)
    n_atoms = X.shape[0]
    if n_atoms < 2:
        return 1.0

    rng = np.random.default_rng(int(seed))
    n_sub = min(int(subsample_atoms), n_atoms)
    if n_sub < n_atoms:
        sub_idx = rng.choice(n_atoms, size=n_sub, replace=False)
        Y = X[sub_idx]
    else:
        Y = X

    n_pairs = min(max(5000, 4 * n_sub), 200000)
    i = rng.integers(0, n_sub, size=n_pairs, endpoint=False)
    j = rng.integers(0, n_sub, size=n_pairs, endpoint=False)
    valid = i != j
    if not np.any(valid):
        return 1.0

    d = np.linalg.norm(Y[i[valid]] - Y[j[valid]], axis=1)
    d = d[np.isfinite(d) & (d > 1e-12)]
    if d.size == 0:
        return 1.0

    sigma = float(np.median(d))
    sigma = sigma * float(sigma_scale)
    return float(max(sigma, 1e-8))


def fit_kme_rff_basis(
    Z_atoms: np.ndarray,
    *,
    rff_dim: int = 128,
    sigma_scale: float = 1.0,
    subsample_atoms: int = 100000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Fit the deterministic RFF basis used by frame-level KME.

    Reuse the returned mapping with :func:`project_frame_kme` to project new
    frames without recalibrating the bandwidth or drawing a new random basis.
    """
    X = np.ascontiguousarray(Z_atoms, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("Z_atoms must be a 2D array")
    if int(rff_dim) <= 0:
        raise ValueError(f"rff_dim must be positive, got {rff_dim!r}")
    if int(subsample_atoms) <= 0:
        raise ValueError(f"subsample_atoms must be positive, got {subsample_atoms!r}")

    sigma = _estimate_rbf_sigma(
        X,
        subsample_atoms=int(max(2, subsample_atoms)),
        seed=int(seed),
        sigma_scale=float(sigma_scale),
    )
    rng = np.random.default_rng(int(seed))
    dimension = int(rff_dim)
    weights = rng.normal(
        loc=0.0,
        scale=1.0 / sigma,
        size=(dimension, X.shape[1]),
    ).astype(np.float32)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(dimension,)).astype(np.float32)
    return {
        "weights": weights,
        "phases": phases,
        "scale": float(np.sqrt(2.0 / dimension)),
        "sigma": sigma,
        "rff_dim": dimension,
        "seed": int(seed),
    }


def project_frame_kme(
    Z_atoms: np.ndarray,
    frame_counts: List[int],
    basis: Mapping[str, Any],
    *,
    block_size: int = 20000,
) -> np.ndarray:
    """Project frames onto an already fitted KME-RFF basis."""
    X = np.ascontiguousarray(Z_atoms, dtype=np.float32)
    counts = np.asarray(frame_counts, dtype=np.int64)
    weights = np.asarray(basis["weights"], dtype=np.float32)
    phases = np.asarray(basis["phases"], dtype=np.float32)
    scale = np.float32(basis.get("scale", np.sqrt(2.0 / weights.shape[0])))
    if X.ndim != 2 or weights.ndim != 2 or X.shape[1] != weights.shape[1]:
        raise ValueError("Z_atoms and RFF weights must have the same embedding dimension")
    if phases.shape != (weights.shape[0],):
        raise ValueError("RFF phases must contain one value per RFF component")
    if X.shape[0] != int(np.sum(counts)):
        raise ValueError(
            f"Inconsistent atom counts: Z_atoms has {X.shape[0]:,} rows but "
            f"sum(frame_counts)={int(np.sum(counts)):,}."
        )
    if int(block_size) <= 0:
        raise ValueError(f"block_size must be positive, got {block_size!r}")

    frame_ids = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    output = np.zeros((len(counts), weights.shape[0]), dtype=np.float32)
    for lo in range(0, len(X), int(block_size)):
        hi = min(lo + int(block_size), len(X))
        projected = X[lo:hi] @ weights.T
        projected += phases
        np.cos(projected, out=projected)
        projected *= scale
        np.add.at(output, frame_ids[lo:hi], projected)
    output /= np.maximum(counts, 1).astype(np.float32)[:, None]
    return output


def build_frame_kme(
    Z_atoms: np.ndarray,
    frame_counts: List[int],
    rff_dim: int = 128,
    sigma_scale: float = 1.0,
    subsample_atoms: int = 100000,
    block_size: int = 20000,
    frame_chunk_size: int = 50000,
    memmap_threshold_gb: float = 2.0,
    memmap_dir: Optional[str] = None,
    seed: int = 0,
    compute_device: str = "auto",
) -> np.ndarray:
    """Build frame-level KME-RFF features with global pooling.

    Frame representation is constructed as:
    1) map each atomic feature to random Fourier features for an RBF kernel,
    2) aggregate per frame,
    3) normalize by total frame atom count.

    Returns:
        Float32 frame feature matrix, shape (n_frames, rff_dim).
    """
    X = np.ascontiguousarray(Z_atoms, dtype=np.float32)
    n_atoms, embed_dim = X.shape
    frame_counts_arr = np.asarray(frame_counts, dtype=np.int64)
    n_frames = int(frame_counts_arr.shape[0])

    if n_atoms != int(frame_counts_arr.sum()):
        raise ValueError(
            f"Inconsistent atom counts: Z_atoms has {n_atoms:,} rows but "
            f"sum(frame_counts)={int(frame_counts_arr.sum()):,}."
        )
    if int(rff_dim) <= 0:
        raise ValueError(f"rff_dim must be positive, got {rff_dim!r}")

    frame_ids = np.repeat(np.arange(n_frames, dtype=np.int64), frame_counts_arr)

    sigma = _estimate_rbf_sigma(
        X,
        subsample_atoms=int(max(2, subsample_atoms)),
        seed=int(seed),
        sigma_scale=float(sigma_scale),
    )

    rng = np.random.default_rng(int(seed))
    D = int(rff_dim)
    W = rng.normal(loc=0.0, scale=1.0 / sigma, size=(D, embed_dim)).astype(np.float32)
    b = rng.uniform(0.0, 2.0 * np.pi, size=(D,)).astype(np.float32)
    scale = np.float32(np.sqrt(2.0 / D))
    atom_step = int(max(1, block_size))

    mem_gb = n_frames * D * 4 / 1e9
    info(f"  - X_frame memory  : ~{mem_gb:.2f} GB  ({n_frames:,} frames × {D} dims)")
    if mem_gb > 4.0:
        info(
            f"  - Warning: X_frame is large ({mem_gb:.1f} GB). "
            f"Reduce featurizer.config.rff_dim (currently {D}) to lower memory usage."
        )

    denom_1d = np.maximum(frame_counts_arr.astype(np.float32), 1.0)
    fc_cumsum = np.concatenate([[np.int64(0)], np.cumsum(frame_counts_arr)])

    if mem_gb > float(memmap_threshold_gb):
        _mmap_dir = str(memmap_dir) if memmap_dir else tempfile.gettempdir()
        _mmap_path = os.path.join(_mmap_dir, f"_chess_kme_{os.getpid()}.mmap")
        X_frame = np.memmap(_mmap_path, dtype=np.float32, mode="w+", shape=(n_frames, D))
        info(f"  - Using memmap  : {_mmap_path}")
        info(f"    ({mem_gb:.1f} GB on disk — RAM usage stays small during build & FPS)")
        atexit.register(_cleanup_kme_memmap, _mmap_path)
    else:
        X_frame = np.empty((n_frames, D), dtype=np.float32)

    chunk = max(1, int(frame_chunk_size)) if int(frame_chunk_size) > 0 else n_frames
    n_chunks = (n_frames + chunk - 1) // chunk
    if n_chunks > 1:
        info(f"  - Accumulation    : {n_chunks} frame-chunk(s) of ≤{chunk:,} frames each")

    accelerator = _resolve_torch_accelerator(compute_device)
    if accelerator is not None:
        try:
            import torch

            info(f"  - RFF backend      : Torch ({accelerator})")
            W_t = torch.as_tensor(W, device=accelerator)
            b_t = torch.as_tensor(b, device=accelerator)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if str(accelerator).startswith("cuda"):
                torch.cuda.empty_cache()
            info("  - GPU RFF setup ran out of memory; falling back to NumPy.")
            accelerator = None

    for fi_lo in range(0, n_frames, chunk):
        fi_hi = min(fi_lo + chunk, n_frames)
        atom_lo = int(fc_cumsum[fi_lo])
        atom_hi = int(fc_cumsum[fi_hi])
        chunk_n = fi_hi - fi_lo

        local_fi = frame_ids[atom_lo:atom_hi] - np.int64(fi_lo)
        if accelerator is not None:
            # Accumulate each frame chunk on-device. HDF5 remains the output
            # contract; only the completed X_frame chunk returns to host RAM.
            x_sum_t = z_t = proj_t = local_t = denom_t = None
            try:
                x_sum_t = torch.zeros((chunk_n, D), dtype=torch.float32, device=accelerator)
                for lo in range(0, atom_hi - atom_lo, atom_step):
                    hi = min(lo + atom_step, atom_hi - atom_lo)
                    z_t = torch.as_tensor(
                        np.ascontiguousarray(X[atom_lo + lo:atom_lo + hi]), device=accelerator
                    )
                    proj_t = torch.cos(z_t @ W_t.T + b_t) * float(scale)
                    local_t = torch.as_tensor(local_fi[lo:hi], dtype=torch.int64, device=accelerator)
                    x_sum_t.scatter_add_(0, local_t[:, None].expand(-1, D), proj_t)
                denom_t = torch.as_tensor(denom_1d[fi_lo:fi_hi], device=accelerator)
                x_sum_t /= denom_t[:, None]
                X_frame[fi_lo:fi_hi] = x_sum_t.cpu().numpy()
                continue
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                x_sum_t = z_t = proj_t = local_t = denom_t = None
                if str(accelerator).startswith("cuda"):
                    torch.cuda.empty_cache()
                info("  - GPU RFF accumulation ran out of memory; using NumPy for remaining chunks.")
                accelerator = None

        X_sum_chunk = np.zeros((chunk_n, D), dtype=np.float32)
        for lo in range(0, atom_hi - atom_lo, atom_step):
            hi = min(lo + atom_step, atom_hi - atom_lo)
            proj = X[atom_lo + lo: atom_lo + hi] @ W.T
            proj += b
            np.cos(proj, out=proj)
            proj *= scale
            np.add.at(X_sum_chunk, local_fi[lo:hi], proj)
        X_sum_chunk /= denom_1d[fi_lo:fi_hi, np.newaxis]
        X_frame[fi_lo:fi_hi] = X_sum_chunk

    info(
        f"Euclidean KME-RFF frame feature: {n_frames} frames × "
        f"RFF {D} (sigma={sigma:.6g}) -> feature dim {X_frame.shape[1]}"
    )
    return X_frame


# ── Streaming KME parameter builder (does not store full X_frame) ────

def build_kme_streaming_params(
    Z_atoms: np.ndarray,
    frame_counts: List[int],
    rff_dim: int = 128,
    sigma_scale: float = 1.0,
    subsample_atoms: int = 100000,
    block_size: int = 20000,
    frame_chunk_size: int = 50000,
    seed: int = 0,
) -> dict:
    """Build KME-RFF parameters for streaming Euclidean FPS.

    Unlike :func:`build_frame_kme`, this function **never allocates
    the full** ``(n_frames × D)`` feature matrix.  Instead it
    returns all parameters needed to compute per-frame dot products on-the-fly
    during FPS via two streaming passes over ``Z_atoms``:

    - Pass 1: accumulate global mean ``mu`` and ``E[x²]`` (for variance).
    - Pass 2: compute per-frame squared norms ``‖x_i_norm‖²``.

    Peak RAM per pass: ``O(frame_chunk_size × D)`` — a few MB
    regardless of ``n_frames``.

    Returns:
        dict with keys:

        ====================  ===============================================
        ``W``                 (D, embed_dim) RFF weight matrix
        ``b``                 (D,) RFF bias
        ``scale``             float32 = sqrt(2/D)
        ``mu``                (feat_dim,) global z-score mean
        ``sd``                (feat_dim,) global z-score std
        ``frame_norm_sq``     (n_frames,) float32 — ‖x_i_norm‖² per frame
        ``fc_cumsum``         (n_frames+1,) int64 — cumulative atom counts
        ``frame_ids``         (N_atoms,) int32 — frame index per atom
        ``D``                 rff_dim
        ``n_frames``          int
        ``frame_sizes``       (n_frames,) float32 atom counts
        ====================  ===============================================
    """
    X = np.ascontiguousarray(Z_atoms, dtype=np.float32)
    n_atoms, embed_dim = X.shape
    frame_counts_arr = np.asarray(frame_counts, dtype=np.int64)
    n_frames = int(frame_counts_arr.shape[0])

    if n_atoms != int(frame_counts_arr.sum()):
        raise ValueError(
            f"Inconsistent atom counts: Z_atoms has {n_atoms:,} rows but "
            f"sum(frame_counts)={int(frame_counts_arr.sum()):,}."
        )

    fc_cumsum = np.concatenate([[np.int64(0)], np.cumsum(frame_counts_arr)])
    # int32 frame_ids saves RAM vs int64 (n_frames < 2^31 for any realistic dataset)
    frame_ids = np.repeat(np.arange(n_frames, dtype=np.int32), frame_counts_arr)
    frame_sizes = np.maximum(frame_counts_arr.astype(np.float32), 1.0)

    D = int(rff_dim)
    feat_dim = D

    sigma = _estimate_rbf_sigma(
        X,
        subsample_atoms=int(max(2, subsample_atoms)),
        seed=int(seed),
        sigma_scale=float(sigma_scale),
    )

    rng = np.random.default_rng(int(seed))
    W = rng.normal(0.0, 1.0 / sigma, size=(D, embed_dim)).astype(np.float32)
    b = rng.uniform(0.0, 2.0 * np.pi, size=(D,)).astype(np.float32)
    scale = np.float32(np.sqrt(2.0 / D))

    atom_step = int(max(1, block_size))
    chunk = max(1, int(frame_chunk_size)) if int(frame_chunk_size) > 0 else n_frames
    n_chunks = (n_frames + chunk - 1) // chunk
    mem_est_gb = n_frames * D * 4 / 1e9

    info("")
    info("KME-RFF streaming parameter build (X_frame-free):")
    info(f"  - n_frames    : {n_frames:,}")
    info(f"  - rff_dim (D) : {D}  →  feat_dim = {feat_dim:,}")
    info(f"  - X_frame est : {mem_est_gb:.2f} GB  (NOT stored — streaming)")
    info(f"  - sigma       : {sigma:.6g}")
    info(f"  - Passes      : 2 × {n_chunks} chunk(s) of ≤{chunk:,} frames")

    # ── Detect GPU availability for _chunk_raw acceleration ─────────────────
    _build_device = "cpu"
    _W_build = None
    _b_build = None
    _X_pin = None
    try:
        import torch as _torch_build
        if _torch_build.cuda.is_available():
            _build_device = "cuda"
            _W_build = _torch_build.from_numpy(W).to(_build_device)
            _b_build = _torch_build.from_numpy(b).to(_build_device)
            # Pin X to page-locked memory for fast non-blocking H2D
            try:
                _X_pin = _torch_build.from_numpy(X).pin_memory()
            except Exception:
                _X_pin = None
            info(f"  - Build device    : GPU ({_torch_build.cuda.get_device_name(0)})")
        else:
            info("  - Build device    : CPU (no CUDA)")
    except ImportError:
        info("  - Build device    : CPU (torch not found)")

    # ── shared inner helper: compute raw (atom-count-normalised) KME chunk ──
    def _chunk_raw(fi_lo: int, fi_hi: int) -> np.ndarray:
        """Return (chunk_n, feat_dim) float32 raw (pre-z-score) KME."""
        chunk_n = fi_hi - fi_lo
        a_lo = int(fc_cumsum[fi_lo])
        a_hi = int(fc_cumsum[fi_hi])

        if _build_device == "cuda":
            import torch as _t
            local_fi = frame_ids[a_lo:a_hi].astype(np.int64) - np.int64(fi_lo)
            fi_dev = _t.from_numpy(local_fi).to(_build_device)
            X_sum_dev = _t.zeros(chunk_n, D, dtype=_t.float32, device=_build_device)
            n_chunk_atoms = a_hi - a_lo
            for lo in range(0, n_chunk_atoms, atom_step):
                hi = min(lo + atom_step, n_chunk_atoms)
                if _X_pin is not None:
                    z_t = _X_pin[a_lo + lo: a_lo + hi].to(_build_device, non_blocking=True)
                else:
                    z_t = _t.from_numpy(X[a_lo + lo: a_lo + hi]).to(_build_device)
                proj = z_t @ _W_build.T
                proj += _b_build
                proj.cos_()
                proj *= float(scale)
                X_sum_dev.scatter_add_(0, fi_dev[lo:hi].unsqueeze(1).expand(-1, D), proj)
            fs_t = _t.from_numpy(frame_sizes[fi_lo:fi_hi].astype(np.float32)).to(_build_device)
            X_sum_dev /= fs_t.unsqueeze(1)
            return X_sum_dev.cpu().numpy()
        else:
            # CPU path (original)
            local_fi = frame_ids[a_lo:a_hi].astype(np.int64) - np.int64(fi_lo)
            X_sum = np.zeros((chunk_n, D), dtype=np.float32)
            for lo in range(0, a_hi - a_lo, atom_step):
                hi = min(lo + atom_step, a_hi - a_lo)
                proj = X[a_lo + lo: a_lo + hi] @ W.T
                proj += b
                np.cos(proj, out=proj)
                proj *= scale
                np.add.at(X_sum, local_fi[lo:hi], proj)
            X_sum /= frame_sizes[fi_lo:fi_hi, np.newaxis]
            return X_sum

    # ── Pass 1: mean (mu) and E[x²] (for variance via König's identity) ────
    mu_acc = np.zeros(feat_dim, dtype=np.float64)
    sq_acc = np.zeros(feat_dim, dtype=np.float64)
    for fi_lo in range(0, n_frames, chunk):
        fi_hi = min(fi_lo + chunk, n_frames)
        x_c = _chunk_raw(fi_lo, fi_hi)                          # (chunk_n, feat_dim)
        mu_acc += x_c.sum(axis=0).astype(np.float64)
        sq_acc += x_c.astype(np.float64).__pow__(2).sum(axis=0)

    mu = (mu_acc / n_frames).astype(np.float32)
    var = np.maximum(sq_acc / n_frames - mu.astype(np.float64) ** 2, 0.0)
    sd = np.sqrt(var).astype(np.float32)
    sd[sd <= np.float32(1e-8)] = np.float32(1.0)
    info("  - Pass 1 done  (mu, sd)")

    # ── Pass 2: per-frame squared norms ‖x_i_norm‖² ────────────────────────
    frame_norm_sq = np.empty(n_frames, dtype=np.float32)
    for fi_lo in range(0, n_frames, chunk):
        fi_hi = min(fi_lo + chunk, n_frames)
        x_c = _chunk_raw(fi_lo, fi_hi)                          # (chunk_n, feat_dim)
        x_norm = (x_c - mu) / sd                                # in-place safe
        frame_norm_sq[fi_lo:fi_hi] = (x_norm * x_norm).sum(axis=1)
    info(f"  - Pass 2 done  (frame_norm_sq, {n_frames * 4 / 1e6:.1f} MB)")

    return {
        "W": W, "b": b, "scale": scale,
        "mu": mu, "sd": sd,
        "frame_norm_sq": frame_norm_sq,
        "fc_cumsum": fc_cumsum,
        "frame_ids": frame_ids,
        "D": D,
        "n_frames": n_frames,
        "frame_sizes": frame_sizes,
    }


def compute_kme_for_frames(
    Z_atoms: np.ndarray,
    kme_params: dict,
    frame_indices,
    block_size: int = 20000,
) -> np.ndarray:
    """Compute normalised KME-RFF vectors for a subset of frames.

    Uses the pre-built ``kme_params`` dict from
    :func:`build_kme_streaming_params`.  Useful for producing a small
    ``X_frame`` subsample for PCA visualisation without re-running the full
    two-pass build.

    Args:
        Z_atoms: Full atomic feature matrix (N_atoms, embed_dim).
        kme_params: Dict from :func:`build_kme_streaming_params`.
        frame_indices: Iterable of frame indices to compute.
        block_size: Atom batch size for the projection loop.

    Returns:
        Float32 array of shape ``(len(frame_indices), D)``.
    """
    W = kme_params["W"]
    b = kme_params["b"]
    scale = kme_params["scale"]
    mu = kme_params["mu"]
    sd = kme_params["sd"]
    fc_cumsum = kme_params["fc_cumsum"]
    D = kme_params["D"]
    feat_dim = D

    X = np.ascontiguousarray(Z_atoms, dtype=np.float32)
    atom_step = int(max(1, block_size))
    frame_indices = list(frame_indices)
    n_sub = len(frame_indices)
    X_sub = np.empty((n_sub, feat_dim), dtype=np.float32)

    for k, fi in enumerate(frame_indices):
        a_lo = int(fc_cumsum[fi])
        a_hi = int(fc_cumsum[fi + 1])
        N_f = max(a_hi - a_lo, 1)
        raw = np.zeros((D,), dtype=np.float32)
        for lo in range(a_lo, a_hi, atom_step):
            hi = min(lo + atom_step, a_hi)
            proj = X[lo:hi] @ W.T
            proj += b
            np.cos(proj, out=proj)
            proj *= scale
            raw += proj.sum(axis=0)
        raw /= N_f
        X_sub[k] = (raw - mu) / sd

    return X_sub
