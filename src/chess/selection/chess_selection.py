"""Frame selection with Fisher–Rao, Hellinger, and Euclidean distances."""

from typing import List, Tuple

import numpy as np

from ..core import info, _pct_bin, fmt_float, fmt_progress
from ..metrics import (
    prepare_fisherrao_phi_np,
    prepare_fisherrao_phi_torch,
    prepare_hellinger_u_np,
    prepare_hellinger_u_torch,
)

from ..core import _HAS_TORCH, _pick_device

__all__ = [
    "chess_kcenter_fisherrao",
    "chess_kcenter_hellinger",
    "euclidean_fps",
    "streaming_euclidean_fps",
]


def _fmt_angle(value: float, width: int = 8) -> str:
    """Format a Fisher-Rao angle in radians with degree interpretation."""
    base = fmt_float(value, width=width)
    if not np.isfinite(value):
        return base
    return f"{base} rad ({np.degrees(value):.2f} deg)"


def _affinity_radius_np(affinity: float, metric: str) -> float:
    """Convert square-root-space affinity to the requested scalar radius."""
    value = float(np.clip(affinity, 0.0, 1.0))
    if metric == "fisherrao":
        return float(np.arccos(value))
    if metric == "hellinger":
        return float(np.sqrt(max(0.0, 1.0 - value)))
    raise ValueError(f"Unknown spherical FPS metric {metric!r}")


def _spherical_affinity_fps_numpy(
    embedding: np.ndarray,
    K_select: int,
    seed_idx: int,
    radius_stop: float,
    metric: str,
    block_size: int,
):
    """Exact spherical FPS while maintaining affinity instead of distances.

    Both Fisher--Rao ``acos(s)`` and Hellinger ``sqrt(1-s)`` are decreasing
    functions of affinity ``s``.  Maintaining the maximum affinity to the
    selected set therefore preserves the exact greedy ordering and avoids an
    element-wise transcendental operation over every frame at every step.
    """
    X = np.ascontiguousarray(embedding)
    n_frames = int(X.shape[0])
    selected = [int(seed_idx)]
    nearest_affinity = np.full(n_frames, -np.inf, dtype=X.dtype)
    info("")
    info(f"{'Fisher-Rao' if metric == 'fisherrao' else 'Hellinger'} k-center selection:")
    info(f"  - N frames: {n_frames:,}")
    info(f"  - Target K: {K_select:,}")
    info(f"  - Seed index: {seed_idx:,}")
    info(f"  - Block size: {block_size:,}")
    info(f"  - Radius stop: {radius_stop}")
    info("  - Device: NumPy")
    info("  - Distance state: maximum affinity (no per-frame acos/sqrt)")

    def _update(center_idx: int):
        similarity = X @ X[center_idx]
        np.clip(similarity, 0.0, 1.0, out=similarity)
        np.maximum(nearest_affinity, similarity, out=nearest_affinity)
        nearest_affinity[center_idx] = np.inf
        next_idx = int(np.argmin(nearest_affinity))
        return next_idx, float(nearest_affinity[next_idx])

    next_idx, affinity = _update(int(seed_idx))
    radius = _affinity_radius_np(affinity, metric)
    # Preserve the historical CHESS radius contract: the post-seed radius is
    # recorded once before the loop and once when its farthest point is picked.
    radius_hist = [radius]

    while len(selected) < K_select:
        selected.append(next_idx)
        radius_hist.append(radius)
        if radius_stop > 0.0 and radius <= radius_stop:
            break
        if len(selected) < K_select:
            next_idx, affinity = _update(next_idx)
            radius = _affinity_radius_np(affinity, metric)
    return selected, radius_hist


def _spherical_affinity_fps_torch(
    H_boe_all: np.ndarray,
    K_select: int,
    seed_idx: int,
    radius_stop: float,
    metric: str,
    device: str,
    log_step_pct: int,
    fr_eps: float,
    block_size: int,
    _disable_triton: bool = False,
):
    """GPU/CPU-resident exact spherical FPS with optional fused Triton update."""
    import torch

    prepare = (
        prepare_fisherrao_phi_torch
        if metric == "fisherrao"
        else prepare_hellinger_u_torch
    )
    X = prepare(H_boe_all, fr_eps, device)
    n_frames = int(X.shape[0])
    K_select = min(int(K_select), n_frames)
    idx_width = len(f"{max(0, n_frames - 1):,}")

    use_triton = False
    triton_buffers = None
    if not _disable_triton:
        try:
            from ._fps_triton import allocate_reduction_buffers, can_use_triton_fps

            use_triton = can_use_triton_fps(X)
            if use_triton:
                triton_buffers = allocate_reduction_buffers(X)
        except Exception:
            use_triton = False
            triton_buffers = None

    info("")
    info(f"{'Fisher-Rao' if metric == 'fisherrao' else 'Hellinger'} k-center selection:")
    info(f"  - N frames: {n_frames:,}")
    info(f"  - Target K: {K_select:,}")
    info(f"  - Seed index: {seed_idx:,}")
    info(f"  - Block size: {block_size:,}")
    info(f"  - Radius stop: {radius_stop}")
    info(f"  - Device: {device}")
    info("  - Distance state: maximum affinity (no per-frame acos/sqrt)")
    info(f"  - Fused update: {'Triton' if use_triton else 'PyTorch'}")

    selected_t = torch.empty(K_select, dtype=torch.int64, device=device)
    radius_t = torch.empty(K_select, dtype=torch.float32, device=device)
    selected_t[0] = int(seed_idx)
    nearest_affinity = torch.full(
        (n_frames,), -float("inf"), dtype=torch.float32, device=device
    )

    def _update(center_idx):
        if use_triton:
            from ._fps_triton import affinity_update_reduce

            return affinity_update_reduce(
                X,
                center_idx,
                nearest_affinity,
                triton_buffers[0],
                triton_buffers[1],
            )
        similarity = X @ X[center_idx]
        similarity.clamp_(0.0, 1.0)
        torch.maximum(nearest_affinity, similarity, out=nearest_affinity)
        nearest_affinity[center_idx] = float("inf")
        next_idx = torch.argmin(nearest_affinity)
        return next_idx, nearest_affinity[next_idx]

    def _radius_tensor(affinity):
        affinity = affinity.clamp(0.0, 1.0)
        if metric == "fisherrao":
            return torch.acos(affinity)
        return torch.sqrt((1.0 - affinity).clamp(min=0.0))

    try:
        with torch.inference_mode():
            next_idx, affinity = _update(selected_t[0])
            radius = _radius_tensor(affinity)
            radius_t[0] = radius
            n_selected = 1
            n_radii = 1
            last_bin = -1

            for pos in range(1, K_select):
                selected_t[pos] = next_idx
                radius_t[pos] = radius
                n_selected = pos + 1
                n_radii = pos + 1

                # radius_stop needs a data-dependent decision.  Numeric
                # k_select disables it in the pipeline, so the hot path has no
                # per-step host synchronization.
                if radius_stop > 0.0 and float(radius.item()) <= radius_stop:
                    break

                pct = 100.0 * n_selected / K_select
                bin_idx = _pct_bin(pct, log_step_pct)
                if bin_idx > last_bin or n_selected == K_select:
                    info(
                        f"  - Progress: {fmt_progress(n_selected, K_select, pct)} | "
                        f"picked={int(next_idx.item()):>{idx_width},d} | "
                        f"radius={_fmt_angle(float(radius.item())) if metric == 'fisherrao' else fmt_float(float(radius.item()))}"
                    )
                    last_bin = bin_idx

                if n_selected < K_select:
                    next_idx, affinity = _update(next_idx)
                    radius = _radius_tensor(affinity)
    except Exception as exc:
        if use_triton:
            info(f"  - Triton FPS unavailable at runtime ({exc}); retrying with PyTorch.")
            return _spherical_affinity_fps_torch(
                H_boe_all,
                K_select,
                seed_idx,
                radius_stop,
                metric,
                device,
                log_step_pct,
                fr_eps,
                block_size,
                _disable_triton=True,
            )
        raise

    selected = selected_t[:n_selected].cpu().tolist()
    radii = radius_t[:n_radii].cpu().tolist()
    info(f"  - Selection done: {len(selected):,} frame(s) selected.")
    return [int(i) for i in selected], [float(r) for r in radii]


def _spherical_affinity_fps_multi_gpu(
    H_boe_all: np.ndarray,
    K_select: int,
    seed_idx: int,
    radius_stop: float,
    metric: str,
    device_ids,
    fr_eps: float,
    block_size: int,
):
    """Frame-sharded exact affinity FPS with scalar-only host coordination."""
    import torch

    prepare_np = prepare_fisherrao_phi_np if metric == "fisherrao" else prepare_hellinger_u_np
    X_cpu = torch.from_numpy(prepare_np(H_boe_all, fr_eps).astype(np.float32))
    n_frames = int(X_cpu.shape[0])
    n_gpus = len(device_ids)
    shard_size = (n_frames + n_gpus - 1) // n_gpus
    shard_lo = [i * shard_size for i in range(n_gpus)]
    shard_hi = [min((i + 1) * shard_size, n_frames) for i in range(n_gpus)]
    devs = [f"cuda:{idx}" for idx in device_ids]
    shards = [X_cpu[lo:hi].to(dev) for lo, hi, dev in zip(shard_lo, shard_hi, devs)]
    nearest = [
        torch.full((hi - lo,), -float("inf"), dtype=torch.float32, device=dev)
        for lo, hi, dev in zip(shard_lo, shard_hi, devs)
    ]

    info("")
    info(f"{'Fisher-Rao' if metric == 'fisherrao' else 'Hellinger'} k-center selection:")
    info(f"  - N frames: {n_frames:,}")
    info(f"  - Target K: {K_select:,}")
    info(f"  - Seed index: {seed_idx:,}")
    info(f"  - Block size: {block_size:,}")
    info(f"  - Radius stop: {radius_stop}")
    info(f"  - Device: {n_gpus} GPU(s), resident frame shards")
    info("  - Distance state: maximum affinity (scalar-only host reduction)")

    def _center_cpu(global_idx: int):
        shard_id = min(global_idx // shard_size, n_gpus - 1)
        return shards[shard_id][global_idx - shard_lo[shard_id]].cpu()

    def _update(global_center: int):
        center_cpu = _center_cpu(global_center)
        best_aff = float("inf")
        best_idx = n_frames
        for shard_id, (dev, lo, hi) in enumerate(zip(devs, shard_lo, shard_hi)):
            center = center_cpu.to(dev)
            similarity = shards[shard_id] @ center
            similarity.clamp_(0.0, 1.0)
            torch.maximum(nearest[shard_id], similarity, out=nearest[shard_id])
            if lo <= global_center < hi:
                nearest[shard_id][global_center - lo] = float("inf")
            local_aff, local_idx = torch.min(nearest[shard_id], dim=0)
            aff = float(local_aff.item())
            idx = lo + int(local_idx.item())
            if aff < best_aff or (aff == best_aff and idx < best_idx):
                best_aff, best_idx = aff, idx
        return best_idx, best_aff

    selected = [int(seed_idx)]
    next_idx, affinity = _update(int(seed_idx))
    radius = _affinity_radius_np(affinity, metric)
    radii = [radius]
    while len(selected) < K_select:
        selected.append(next_idx)
        radii.append(radius)
        if radius_stop > 0.0 and radius <= radius_stop:
            break
        if len(selected) < K_select:
            next_idx, affinity = _update(next_idx)
            radius = _affinity_radius_np(affinity, metric)
    info(f"  - Selection done: {len(selected):,} frame(s) selected.")
    return selected, radii


def _euclidean_fps_torch_resident(
    X: np.ndarray,
    K_select: int,
    seed_idx: int,
    device: str,
    radius_stop: float,
    log_step_pct: int,
    _disable_triton: bool = False,
):
    """Exact Euclidean FPS with all hot state resident on one accelerator."""
    import torch

    X_t = torch.as_tensor(
        np.ascontiguousarray(X, dtype=np.float32), device=device, dtype=torch.float32
    )
    n_frames = int(X_t.shape[0])
    K_select = min(int(K_select), n_frames)
    norm_sq = (X_t * X_t).sum(dim=1)
    min_dist_sq = torch.full(
        (n_frames,), float("inf"), dtype=torch.float32, device=device
    )
    selected_t = torch.empty(K_select, dtype=torch.int64, device=device)
    radii_t = torch.empty(max(0, K_select - 1), dtype=torch.float32, device=device)
    selected_t[0] = int(seed_idx)

    use_triton = False
    triton_buffers = None
    if not _disable_triton:
        try:
            from ._fps_triton import allocate_reduction_buffers, can_use_triton_fps

            use_triton = can_use_triton_fps(X_t)
            if use_triton:
                triton_buffers = allocate_reduction_buffers(X_t)
        except Exception:
            use_triton = False
            triton_buffers = None

    info(f"  - GPU resident: enabled ({X_t.numel() * X_t.element_size() / 1e6:.1f} MB)")
    info(f"  - Fused update: {'Triton' if use_triton else 'PyTorch'}")

    def _update(center_idx):
        if use_triton:
            from ._fps_triton import euclidean_update_reduce

            return euclidean_update_reduce(
                X_t,
                norm_sq,
                center_idx,
                min_dist_sq,
                triton_buffers[0],
                triton_buffers[1],
            )
        center = X_t[center_idx]
        new_dist_sq = norm_sq - 2.0 * (X_t @ center) + norm_sq[center_idx]
        new_dist_sq.clamp_(min=0.0)
        torch.minimum(min_dist_sq, new_dist_sq, out=min_dist_sq)
        min_dist_sq[center_idx] = -float("inf")
        next_idx = torch.argmax(min_dist_sq)
        return next_idx, min_dist_sq[next_idx]

    try:
        with torch.inference_mode():
            n_selected = 1
            n_radii = 0
            center_idx = selected_t[0]
            last_bin = -1
            for pos in range(1, K_select):
                next_idx, radius_sq = _update(center_idx)
                radius = torch.sqrt(radius_sq.clamp(min=0.0))
                radii_t[pos - 1] = radius
                n_radii = pos

                # Historical Euclidean contract: the threshold-crossing
                # candidate is not appended, but its radius is recorded.
                if radius_stop > 0.0 and float(radius.item()) <= radius_stop:
                    break

                selected_t[pos] = next_idx
                center_idx = next_idx
                n_selected = pos + 1

                pct = 100.0 * n_selected / K_select
                bin_idx = _pct_bin(pct, log_step_pct)
                if bin_idx > last_bin or n_selected == K_select:
                    info(
                        f"  - Progress: {fmt_progress(n_selected, K_select, pct)} | "
                        f"picked={int(next_idx.item()):,} | radius={fmt_float(float(radius.item()), width=8)}"
                    )
                    last_bin = bin_idx
    except Exception as exc:
        if use_triton:
            info(f"  - Triton FPS unavailable at runtime ({exc}); retrying with PyTorch.")
            return _euclidean_fps_torch_resident(
                X,
                K_select,
                seed_idx,
                device,
                radius_stop,
                log_step_pct,
                _disable_triton=True,
            )
        raise

    selected = selected_t[:n_selected].cpu().tolist()
    radii = radii_t[:n_radii].cpu().tolist()
    info(f"  - Selection done: {len(selected):,} frame(s) selected.")
    return [int(i) for i in selected], [float(r) for r in radii]


def chess_kcenter_fisherrao(
    H_boe_all: np.ndarray,
    K_select: int,
    block_size: int = 200_000,
    fr_eps: float = 1e-12,
    seed: int = 0,
    radius_stop: float = 0.001,
    log_step_pct: int = 10,
    multi_gpu: bool = False,
):
    """k-center selection on BoE histograms with Fisher–Rao distance."""
    n_frames = H_boe_all.shape[0]
    if n_frames == 0 or K_select <= 0:
        return [], []

    row_sums = H_boe_all.sum(axis=1)
    zero_rows = np.flatnonzero(row_sums <= 0.0)
    if zero_rows.size == n_frames:
        info("Error: all frame histograms are zero. Fisher-Rao distances cannot be computed.")
        return [], []
    elif zero_rows.size > 0:
        info(f"Warning: {zero_rows.size:,} of {n_frames:,} frame histogram(s) are zero.")
    valid_frames = np.flatnonzero(row_sums > 0.0)
    if K_select > valid_frames.size:
        info(
            f"Requested K={K_select:,} exceeds the number of nonzero histograms. "
            f"Clamping to {valid_frames.size:,}."
        )
        K_select = max(1, valid_frames.size)

    rng = np.random.RandomState(int(seed))
    seed_idx = int(valid_frames[rng.randint(0, valid_frames.size)])

    # Optimized exact path.  Fisher--Rao distance is a monotone transform of
    # square-root-space affinity, so the greedy order can be computed without
    # applying acos to every frame at every iteration.
    if _HAS_TORCH:
        from ..core import _pick_devices

        _, device_ids = _pick_devices(multi_gpu=True) if multi_gpu else (_pick_device(), None)
        if device_ids and len(device_ids) > 1:
            return _spherical_affinity_fps_multi_gpu(
                H_boe_all,
                K_select,
                seed_idx,
                radius_stop,
                "fisherrao",
                list(device_ids),
                fr_eps,
                block_size,
            )
        device = f"cuda:{device_ids[0]}" if device_ids else _pick_device()
        return _spherical_affinity_fps_torch(
            H_boe_all,
            K_select,
            seed_idx,
            radius_stop,
            "fisherrao",
            device,
            log_step_pct,
            fr_eps,
            block_size,
        )

    Phi = prepare_fisherrao_phi_np(H_boe_all, fr_eps)
    return _spherical_affinity_fps_numpy(
        Phi, K_select, seed_idx, radius_stop, "fisherrao", block_size
    )


def euclidean_fps(
    X: np.ndarray,
    K_select: int,
    block_size: int = 200_000,
    seed: int = 0,
    radius_stop: float = 0.001,
    log_step_pct: int = 10,
    multi_gpu: bool = False,
) -> Tuple[List[int], List[float]]:
    """Greedy furthest-point sampling (k-center) in Euclidean (L2) space.

    Selects up to ``K_select`` frames by iteratively choosing the frame
    furthest (in L2 distance) from the current selected set.  This is the
    Euclidean analogue of :func:`chess_kcenter_fisherrao`.

    Uses the identity  ||x_i - c||^2 = ||x_i||^2 - 2*(x_i·c) + ||c||^2
    so that each step only requires a single matrix-vector multiply (BLAS dgemv /
    cuBLAS gemv) rather than materialising the full N×D difference matrix.
    When PyTorch is available the computation runs on GPU (same device selection
    logic as Fisher-Rao).

    Args:
        X:            Frame-level feature matrix, shape (n_frames, feature_dim).
                      Typically the KME-RFF frame embeddings.
        K_select:     Maximum number of frames to select.
        block_size:   Rows processed per block in the NumPy fallback path
                      (controls peak memory; ignored on GPU where the full
                      matrix fits in VRAM).
        seed:         Random seed for the initial frame.
        radius_stop:  Stop early when the max L2 distance drops below this
                      threshold (0.0 = run until K_select is reached).
        log_step_pct: Log a progress line every this many percent of K_select.
        multi_gpu:    Enable multi-GPU (uses first available GPU; sharding not
                      needed for a single matrix-vector multiply per step).

    Returns:
        ``(selected, radius_hist)`` where *selected* is the list of selected
        frame indices (in selection order) and *radius_hist* records the L2
        radius at each step.
    """
    n_frames = X.shape[0]
    if n_frames == 0 or K_select <= 0:
        return [], []

    K_select = min(K_select, n_frames)
    idx_width = len(f"{max(0, n_frames - 1):,}")

    rng = np.random.RandomState(int(seed))
    seed_idx = int(rng.randint(0, n_frames))

    selected: List[int] = [seed_idx]
    radius_hist: List[float] = []

    info("")
    info("Euclidean k-center selection:")
    info(f"  - N frames: {n_frames:,}")
    info(f"  - Target K: {K_select:,}")
    info(f"  - Seed index: {seed_idx:,}")
    info(f"  - Block size: {block_size:,}")
    info(f"  - Radius stop: {radius_stop}")

    # ── Torch (GPU/CPU) path ─────────────────────────────────────────────────
    if _HAS_TORCH:
        import torch
        from ..core import _pick_devices

        _use_multi = False
        _device_ids: List[int] = []
        if multi_gpu:
            _, _device_ids_raw = _pick_devices(multi_gpu=True)
            _device_ids = (list(_device_ids_raw) if _device_ids_raw else [])[:n_frames]
            _use_multi = len(_device_ids) > 1

        if _use_multi:
            # ── Multi-GPU sharded Euclidean k-center ───────────────────────
            X32 = np.ascontiguousarray(X, dtype=np.float32)
            n_gpus = len(_device_ids)
            shard_size = (n_frames + n_gpus - 1) // n_gpus
            shard_lo = [i * shard_size for i in range(n_gpus)]
            shard_hi = [min((i + 1) * shard_size, n_frames) for i in range(n_gpus)]
            devs = [f"cuda:{d}" for d in _device_ids]

            X_cpu = torch.from_numpy(X32)
            X_shards = [
                X_cpu[lo:hi].to(devs[i])
                for i, (lo, hi) in enumerate(zip(shard_lo, shard_hi))
            ]
            X_sq_shards = [
                (xs * xs).sum(dim=1)
                for xs in X_shards
            ]
            min_dist_sq_shards = [
                torch.full((hi - lo,), float("inf"), device=devs[i], dtype=torch.float32)
                for i, (lo, hi) in enumerate(zip(shard_lo, shard_hi))
            ]

            seed_shard = next(
                si for si, (lo, hi) in enumerate(zip(shard_lo, shard_hi))
                if lo <= seed_idx < hi
            )
            seed_local = seed_idx - shard_lo[seed_shard]
            cvec_cpu = X_shards[seed_shard][seed_local].cpu()
            c_sq = float((cvec_cpu * cvec_cpu).sum().item())

            for si, dev in enumerate(devs):
                cvec = cvec_cpu.to(dev)
                dot = X_shards[si] @ cvec
                new_sq = X_sq_shards[si] - 2.0 * dot + c_sq
                new_sq = torch.clamp(new_sq, min=0.0)
                torch.minimum(min_dist_sq_shards[si], new_sq, out=min_dist_sq_shards[si])
            min_dist_sq_shards[seed_shard][seed_local] = -float("inf")

            info(f"  - Device: {n_gpus} GPU(s)")
            selected = [seed_idx]
            shard_maxvals = [
                float(torch.max(mds).item()) if mds.numel() > 0 else -float("inf")
                for mds in min_dist_sq_shards
            ]
            radius_hist.append(float(np.sqrt(max(0.0, max(shard_maxvals)))))

            last_bin = -1
            for step in range(1, K_select):
                shard_maxv = []
                shard_maxi = []
                for mds in min_dist_sq_shards:
                    mxi = int(torch.argmax(mds).item())
                    mxv = float(mds[mxi].item())
                    shard_maxv.append(mxv)
                    shard_maxi.append(mxi)

                best_si = int(np.argmax(shard_maxv))
                next_local = shard_maxi[best_si]
                next_idx = shard_lo[best_si] + next_local
                radius = float(np.sqrt(max(0.0, shard_maxv[best_si])))
                radius_hist.append(radius)

                if radius_stop > 0.0 and radius <= radius_stop:
                    info(
                        f"  - Early stop at step {step}: radius={fmt_float(radius, width=8)} "
                        f"<= radius_stop={radius_stop}"
                    )
                    break

                selected.append(next_idx)
                min_dist_sq_shards[best_si][next_local] = -float("inf")

                cvec_cpu = X_shards[best_si][next_local].cpu()
                c_sq = float((cvec_cpu * cvec_cpu).sum().item())
                for si, dev in enumerate(devs):
                    cvec = cvec_cpu.to(dev)
                    dot = X_shards[si] @ cvec
                    new_sq = X_sq_shards[si] - 2.0 * dot + c_sq
                    new_sq = torch.clamp(new_sq, min=0.0)
                    torch.minimum(min_dist_sq_shards[si], new_sq, out=min_dist_sq_shards[si])

                pct = 100.0 * step / K_select
                bin_idx = _pct_bin(pct, log_step_pct)
                if bin_idx > last_bin or step == K_select - 1:
                    shard_pos = []
                    for mds in min_dist_sq_shards:
                        pos = mds[mds > 0]
                        if pos.numel() > 0:
                            shard_pos.append(pos.cpu())
                    if shard_pos:
                        pos_cat = torch.cat(shard_pos)
                        cur_min = float(torch.sqrt(torch.min(pos_cat)).item())
                        cur_max = float(torch.sqrt(torch.max(pos_cat)).item())
                    else:
                        cur_min = cur_max = 0.0
                    info(
                        f"  - Progress: {fmt_progress(len(selected), K_select, pct)} | "
                        f"picked={next_idx:>{idx_width},d} | radius={fmt_float(radius, width=8)} | "
                        f"min/max dist={fmt_float(cur_min, width=8)}/{fmt_float(cur_max, width=8)}"
                    )
                    last_bin = bin_idx

            info(f"  - Selection done: {len(selected):,} frame(s) selected.")
            return selected, radius_hist

        if multi_gpu:
            _, _device_ids_raw = _pick_devices(multi_gpu=True)
            _device_ids = (list(_device_ids_raw) if _device_ids_raw else [])[:n_frames]
            device = f"cuda:{_device_ids[0]}" if _device_ids else _pick_device()
        else:
            device = _pick_device()

        info(f"  - Device: {device}")

        # Prefer the fully device-resident path.  KME frame matrices are
        # typically modest (240k x 128 float32 is ~123 MB), and retaining the
        # matrix plus FPS state removes a host-to-device copy and a device-to-
        # host dot-product copy at every greedy iteration.
        if device != "cpu":
            try:
                return _euclidean_fps_torch_resident(
                    X,
                    K_select,
                    seed_idx,
                    device,
                    radius_stop,
                    log_step_pct,
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                info("  - GPU-resident FPS ran out of memory; falling back to streaming.")

        # Accelerator OOM fallback: keep X on CPU and stream chunks.
        if device != "cpu":
            X32 = np.ascontiguousarray(X, dtype=np.float32)
            stream_bs = int(max(1, block_size))
            # Squared norms in chunks: avoids materialising an (n_frames × D) temporary in RAM
            _sq_blk = min(stream_bs, 10000)
            X_sq = np.empty(n_frames, dtype=np.float32)
            for _lo in range(0, n_frames, _sq_blk):
                _hi = min(_lo + _sq_blk, n_frames)
                _c = X32[_lo:_hi]
                X_sq[_lo:_hi] = (_c * _c).sum(axis=1)
            min_dist_sq = np.full(n_frames, np.inf, dtype=np.float32)

            info(f"  - GPU stream : enabled (block_size={stream_bs:,})")

            def _update_min_dist_from_center(center_vec: np.ndarray, init: bool = False) -> None:
                c = np.ascontiguousarray(center_vec, dtype=np.float32)
                c_sq = float((c * c).sum())
                c_t = torch.from_numpy(c).to(device)
                for lo in range(0, n_frames, stream_bs):
                    hi = min(lo + stream_bs, n_frames)
                    x_t = torch.from_numpy(X32[lo:hi]).to(device)
                    dot = (x_t @ c_t).detach().cpu().numpy().astype(np.float32, copy=False)
                    new_sq = X_sq[lo:hi] - 2.0 * dot + c_sq
                    np.clip(new_sq, 0.0, None, out=new_sq)
                    if init:
                        min_dist_sq[lo:hi] = new_sq
                    else:
                        np.minimum(min_dist_sq[lo:hi], new_sq, out=min_dist_sq[lo:hi])

            _update_min_dist_from_center(X32[seed_idx], init=True)
            min_dist_sq[seed_idx] = -float("inf")

            last_bin = -1
            for step in range(1, K_select):
                next_idx = int(np.argmax(min_dist_sq))
                radius = float(np.sqrt(max(0.0, min_dist_sq[next_idx])))
                radius_hist.append(radius)

                if radius_stop > 0.0 and radius <= radius_stop:
                    info(
                        f"  - Early stop at step {step}: radius={fmt_float(radius, width=8)} "
                        f"<= radius_stop={radius_stop}"
                    )
                    break

                selected.append(next_idx)
                min_dist_sq[next_idx] = -float("inf")
                c = np.ascontiguousarray(X32[next_idx], dtype=np.float32)
                c_sq = float((c * c).sum())
                c_t = torch.from_numpy(c).to(device)
                for lo in range(0, n_frames, stream_bs):
                    hi = min(lo + stream_bs, n_frames)
                    x_t = torch.from_numpy(X32[lo:hi]).to(device)
                    dot = (x_t @ c_t).detach().cpu().numpy().astype(np.float32, copy=False)
                    new_sq = X_sq[lo:hi] - 2.0 * dot + c_sq
                    np.clip(new_sq, 0.0, None, out=new_sq)
                    np.minimum(min_dist_sq[lo:hi], new_sq, out=min_dist_sq[lo:hi])

                pct = 100.0 * step / K_select
                bin_idx = _pct_bin(pct, log_step_pct)
                if bin_idx > last_bin or step == K_select - 1:
                    positive_mask = min_dist_sq > 0
                    cur_min = float(np.sqrt(min_dist_sq[positive_mask].min())) if positive_mask.any() else 0.0
                    cur_max = float(np.sqrt(min_dist_sq[positive_mask].max())) if positive_mask.any() else 0.0
                    info(
                        f"  - Progress: {fmt_progress(len(selected), K_select, pct)} | "
                        f"picked={next_idx:>{idx_width},d} | radius={fmt_float(radius, width=8)} | "
                        f"min/max dist={fmt_float(cur_min, width=8)}/{fmt_float(cur_max, width=8)}"
                    )
                    last_bin = bin_idx

            info(f"  - Selection done: {len(selected):,} frame(s) selected.")
            return selected, radius_hist

        else:
            # float32 on device == cpu; torch.from_numpy is zero-copy for CPU tensors
            X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
            # Squared norms in chunks: avoids (n_frames × D) temporary
            _sq_blk = min(block_size, 10000)
            X_sq = torch.empty(n_frames, dtype=torch.float32)
            for _lo in range(0, n_frames, _sq_blk):
                _hi = min(_lo + _sq_blk, n_frames)
                _blk = X_t[_lo:_hi]
                X_sq[_lo:_hi] = (_blk * _blk).sum(dim=1)

            min_dist_sq = torch.full((n_frames,), float("inf"), device=device, dtype=torch.float32)

            c = X_t[seed_idx]
            c_sq = float((c * c).sum().item())
            dot = X_t @ c
            new_sq = X_sq - 2.0 * dot + c_sq
            new_sq.clamp_(min=0.0)
            min_dist_sq.copy_(new_sq)
            min_dist_sq[seed_idx] = -float("inf")

            last_bin = -1
            for step in range(1, K_select):
                next_idx = int(torch.argmax(min_dist_sq).item())
                radius = float(torch.sqrt(min_dist_sq[next_idx].clamp(min=0.0)).item())
                radius_hist.append(radius)

                if radius_stop > 0.0 and radius <= radius_stop:
                    info(
                        f"  - Early stop at step {step}: radius={fmt_float(radius, width=8)} "
                        f"<= radius_stop={radius_stop}"
                    )
                    break

                selected.append(next_idx)
                min_dist_sq[next_idx] = -float("inf")

                c = X_t[next_idx]
                c_sq = float((c * c).sum().item())
                for lo in range(0, n_frames, block_size):
                    hi = min(lo + block_size, n_frames)
                    dot = X_t[lo:hi] @ c
                    new_sq = (X_sq[lo:hi] - 2.0 * dot + c_sq).clamp_(min=0.0)
                    min_dist_sq[lo:hi] = torch.minimum(min_dist_sq[lo:hi], new_sq)

                pct = 100.0 * step / K_select
                bin_idx = _pct_bin(pct, log_step_pct)
                if bin_idx > last_bin or step == K_select - 1:
                    positive_mask = min_dist_sq > 0
                    if positive_mask.any():
                        pd = min_dist_sq[positive_mask]
                        cur_min = float(torch.sqrt(pd.min().clamp(min=0.0)).item())
                        cur_max = float(torch.sqrt(pd.max().clamp(min=0.0)).item())
                    else:
                        cur_min = cur_max = 0.0
                    info(
                        f"  - Progress: {fmt_progress(len(selected), K_select, pct)} | "
                        f"picked={next_idx:>{idx_width},d} | radius={fmt_float(radius, width=8)} | "
                        f"min/max dist={fmt_float(cur_min, width=8)}/{fmt_float(cur_max, width=8)}"
                    )
                    last_bin = bin_idx

    # ── NumPy fallback (no Torch) ─────────────────────────────────────────────
    else:
        info("  - Device: NumPy (CPU)")

        X32 = np.ascontiguousarray(X, dtype=np.float32)
        # Squared norms in chunks: avoids (n_frames × D) temporary in RAM
        _sq_blk = min(block_size, 10000)
        X_sq = np.empty(n_frames, dtype=np.float32)
        for _lo in range(0, n_frames, _sq_blk):
            _hi = min(_lo + _sq_blk, n_frames)
            _c = X32[_lo:_hi]
            X_sq[_lo:_hi] = (_c * _c).sum(axis=1)

        min_dist_sq = np.full(n_frames, np.inf, dtype=np.float32)

        # Seed distances using the norm identity (block-wise for memory safety)
        c = X32[seed_idx]
        c_sq = float((c * c).sum())
        for lo in range(0, n_frames, block_size):
            hi = min(lo + block_size, n_frames)
            dot = X32[lo:hi] @ c                  # (block,)  — BLAS dgemv
            new_sq = X_sq[lo:hi] - 2.0 * dot + c_sq
            np.clip(new_sq, 0.0, None, out=new_sq)
            min_dist_sq[lo:hi] = new_sq
        min_dist_sq[seed_idx] = -1.0              # exclude seed (0 distance; never argmax)

        last_bin = -1
        for step in range(1, K_select):
            next_idx = int(np.argmax(min_dist_sq))
            radius = float(np.sqrt(max(0.0, min_dist_sq[next_idx])))
            radius_hist.append(radius)

            if radius_stop > 0.0 and radius <= radius_stop:
                info(
                    f"  - Early stop at step {step}: radius={fmt_float(radius, width=8)} "
                    f"<= radius_stop={radius_stop}"
                )
                break

            selected.append(next_idx)
            min_dist_sq[next_idx] = -1.0          # exclude from future picks

            c = X32[next_idx]
            c_sq = float((c * c).sum())
            for lo in range(0, n_frames, block_size):
                hi = min(lo + block_size, n_frames)
                dot = X32[lo:hi] @ c
                new_sq = X_sq[lo:hi] - 2.0 * dot + c_sq
                np.clip(new_sq, 0.0, None, out=new_sq)
                min_dist_sq[lo:hi] = np.minimum(min_dist_sq[lo:hi], new_sq)

            pct = 100.0 * step / K_select
            bin_idx = _pct_bin(pct, log_step_pct)
            if bin_idx > last_bin or step == K_select - 1:
                positive_mask = min_dist_sq > 0
                cur_min = float(np.sqrt(min_dist_sq[positive_mask].min())) if positive_mask.any() else 0.0
                cur_max = float(np.sqrt(min_dist_sq[positive_mask].max())) if positive_mask.any() else 0.0
                info(
                    f"  - Progress: {fmt_progress(len(selected), K_select, pct)} | "
                    f"picked={next_idx:>{idx_width},d} | radius={fmt_float(radius, width=8)} | "
                    f"min/max dist={fmt_float(cur_min, width=8)}/{fmt_float(cur_max, width=8)}"
                )
                last_bin = bin_idx

    info(f"  - Selection done: {len(selected):,} frame(s) selected.")
    return selected, radius_hist


def streaming_euclidean_fps(
    Z_atoms: np.ndarray,
    kme_params: dict,
    K_select: int,
    block_size: int = 200_000,
    seed: int = 0,
    radius_stop: float = 0.001,
    log_step_pct: int = 10,
    multi_gpu: bool = False,
) -> Tuple[List[int], List[float]]:
    """Streaming greedy k-centre FPS in Euclidean (L2) space.

    This is a **memory-efficient, exact** alternative to combining
    :func:`build_frame_kme` + :func:`euclidean_fps`.  Instead of
    materialising the full ``(n_frames × feat_dim)`` feature matrix it streams
    ``Z_atoms`` through the RFF projection at **every FPS step** to compute
    per-frame dot products on-the-fly.

    Memory cost:
    - Constant: ``Z_atoms`` + ``frame_norm_sq`` + ``min_dist_sq`` (O(n_frames))
    - Per step: ``O(atom_block × embed_dim)`` projection buffer on GPU/CPU

    The result is **identical** to using the pre-built matrix (100% exact).

    Mathematical identity used at each step (center c, frame i):

    .. math::

        d^2(i,c) = \\|x^i_{\\text{norm}}\\|^2
                 - 2\\, \\langle x^i_{\\text{norm}},\\, c_{\\text{norm}} \\rangle
                 + \\|c_{\\text{norm}}\\|^2

    where ``frame_norm_sq`` stores the first term and the middle dot product
    is computed by streaming atoms:

    .. math::

        \\langle x^i_{\\text{norm}},\\, c_{\\text{norm}} \\rangle
        = \\frac{1}{N_i} \\sum_{a \\in i}
            \\phi(z_a) \\cdot t - \\mu \\cdot t

    with :math:`t = c_{\\text{norm}} / \\sigma` and
    :math:`\\phi(z) = \\sqrt{2/D}\\,\\cos(Wz + b)`.

    Args:
        Z_atoms: Atomic feature matrix, shape ``(N_atoms, embed_dim)``, float32.
        kme_params: Dict returned by :func:`~chess.chess_utils.build_kme_streaming_params`.
        K_select: Number of frames to select.
        block_size: Atom batch size for the projection inner loop.
        seed: Random seed for the initial frame.
        radius_stop: Stop early when the greedy radius drops below this value
            (set to 0 to always run to ``K_select``).
        log_step_pct: Progress logging interval as a percentage of ``K_select``.
        multi_gpu: Enable multi-GPU mode (shard frames across available GPUs).

    Returns:
        ``(selected, radius_hist)`` — list of selected frame indices and the
        greedy radius at each step.
    """
    W = kme_params["W"]                    # (D, embed_dim) float32
    b = kme_params["b"]                    # (D,) float32
    scale = kme_params["scale"]            # float32
    mu = kme_params["mu"]                  # (feat_dim,) float32
    sd = kme_params["sd"]                  # (feat_dim,) float32
    frame_norm_sq = kme_params["frame_norm_sq"]  # (n_frames,) float32
    fc_cumsum = kme_params["fc_cumsum"]    # (n_frames+1,) int64
    frame_ids = kme_params["frame_ids"]    # (N_atoms,) int32
    frame_sizes = kme_params["frame_sizes"]  # (n_frames,) float32
    D = kme_params["D"]
    n_frames = kme_params["n_frames"]

    if n_frames == 0 or K_select <= 0:
        return [], []
    K_select = min(K_select, n_frames)

    Z32 = np.ascontiguousarray(Z_atoms, dtype=np.float32)
    N_atoms = Z32.shape[0]
    atom_block = int(max(1, block_size))

    # Pin Z32 to page-locked memory when CUDA is available so that
    # non_blocking H2D transfers can overlap with GPU compute (used in
    # _all_dots for double-buffered prefetch).  Falls back silently if CUDA
    # is unavailable or pinning fails (e.g. not enough pinnable RAM).
    _Z32_pinned = None
    if _HAS_TORCH:
        try:
            import torch as _torch_pin
            _Z32_pinned = _torch_pin.from_numpy(Z32).pin_memory()
        except Exception:
            _Z32_pinned = None

    rng = np.random.RandomState(int(seed))
    seed_idx = int(rng.randint(0, n_frames))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _center_vec(fi: int) -> np.ndarray:
        """Normalised KME-RFF for a single frame (cheap: one frame's atoms)."""
        a_lo = int(fc_cumsum[fi])
        a_hi = int(fc_cumsum[fi + 1])
        N_f = max(a_hi - a_lo, 1)
        raw = np.zeros((D,), dtype=np.float32)
        for lo in range(a_lo, a_hi, atom_block):
            hi = min(lo + atom_block, a_hi)
            proj = Z32[lo:hi] @ W.T
            proj += b
            np.cos(proj, out=proj)
            proj *= scale
            raw += proj.sum(axis=0)
        raw /= N_f
        return (raw - mu) / sd  # (feat_dim,)

    def _eff_weights(c_norm: np.ndarray):
        """Return effective weight vector and mu-offset for dot computation."""
        t = c_norm / sd
        const_mu = float(np.dot(mu, t))
        return t, const_mu

    # ── NumPy path ────────────────────────────────────────────────────────────

    def _all_dots_numpy(c_norm: np.ndarray) -> np.ndarray:
        t, const_mu = _eff_weights(c_norm)
        dot = np.zeros(n_frames, dtype=np.float64)
        fids = frame_ids.astype(np.int64)           # promote once
        for lo in range(0, N_atoms, atom_block):
            hi = min(lo + atom_block, N_atoms)
            proj = Z32[lo:hi] @ W.T
            proj += b
            np.cos(proj, out=proj)
            proj *= scale
            contrib = (proj * t).sum(axis=1)
            np.add.at(dot, fids[lo:hi], contrib)
        dot /= frame_sizes.astype(np.float64)
        dot -= const_mu
        return dot.astype(np.float32)

    # ── Torch paths ───────────────────────────────────────────────────────────

    _use_multi = False
    _device_ids: list = []
    device_str = "NumPy (CPU)"

    if _HAS_TORCH:
        import torch
        from ..core import _pick_devices

        if multi_gpu:
            _, _device_ids_raw = _pick_devices(multi_gpu=True)
            _device_ids = (list(_device_ids_raw) if _device_ids_raw else [])[:n_frames]
            _use_multi = len(_device_ids) > 1

        if _use_multi:
            n_gpus = len(_device_ids)
            shard_size = (n_frames + n_gpus - 1) // n_gpus
            shard_lo = [i * shard_size for i in range(n_gpus)]
            shard_hi = [min((i + 1) * shard_size, n_frames) for i in range(n_gpus)]
            devs = [f"cuda:{d}" for d in _device_ids]
            # Pre-load W, b, frame_ids on each GPU once.
            W_devs = [torch.from_numpy(W).to(dev) for dev in devs]
            b_devs = [torch.from_numpy(b).to(dev) for dev in devs]
            # Build per-shard atom slices and pre-transfer index arrays
            shard_a_lo = [int(fc_cumsum[shard_lo[si]]) for si in range(n_gpus)]
            shard_a_hi = [int(fc_cumsum[shard_hi[si]]) for si in range(n_gpus)]
            fi_devs = [
                torch.from_numpy((frame_ids[shard_a_lo[si]:shard_a_hi[si]].astype(np.int64) - shard_lo[si])).to(devs[si])
                for si in range(n_gpus)
            ]
            device_str = f"{n_gpus}× GPU (multi-shard)"

            def _all_dots(c_norm: np.ndarray) -> np.ndarray:
                t, const_mu = _eff_weights(c_norm)
                t_arr = t.astype(np.float32)
                dot_full = np.zeros(n_frames, dtype=np.float64)
                for si in range(n_gpus):
                    dev = devs[si]
                    f_lo, f_hi = shard_lo[si], shard_hi[si]
                    a_lo, a_hi = shard_a_lo[si], shard_a_hi[si]
                    fs_shard = frame_sizes[f_lo:f_hi].astype(np.float64)
                    W_dev, b_dev = W_devs[si], b_devs[si]
                    fi_dev = fi_devs[si]    # pre-transferred local frame index
                    t_dev = torch.from_numpy(t_arr).to(dev)
                    # dot accumulator stays on GPU — no per-block PCIe transfer
                    dot_shard = torch.zeros(f_hi - f_lo, dtype=torch.float32, device=dev)
                    chunk_atoms = a_hi - a_lo
                    for lo in range(0, chunk_atoms, atom_block):
                        hi2 = min(lo + atom_block, chunk_atoms)
                        z_t = torch.from_numpy(Z32[a_lo + lo: a_lo + hi2]).to(dev)
                        proj = z_t @ W_dev.T
                        proj += b_dev
                        proj.cos_()
                        proj *= float(scale)
                        contrib = (proj * t_dev).sum(dim=1)
                        dot_shard.scatter_add_(0, fi_dev[lo:hi2], contrib)
                    dot_full[f_lo:f_hi] = (
                        dot_shard.cpu().numpy().astype(np.float64) / fs_shard  # 1 transfer per shard
                    )
                dot_full -= const_mu
                return dot_full.astype(np.float32)

        else:
            # Single GPU or CPU via torch
            if _device_ids:
                device = f"cuda:{_device_ids[0]}"
            else:
                device = _pick_device()
            device_str = device

            if device != "cpu":
                W_t = torch.from_numpy(W).to(device)
                b_t = torch.from_numpy(b).to(device)
                # Pre-transfer index arrays once — avoids per-block CPU conversion + H2D
                fi_dev_t = torch.from_numpy(frame_ids.astype(np.int64)).to(device)
                fs_dev_t = torch.from_numpy(frame_sizes.astype(np.float32)).to(device)
                # Use pinned source tensor for non-blocking H2D if available
                # (CUDA only — MPS / CPU do not support CUDA streams or pinning)
                _is_cuda = device.startswith("cuda")
                _Z_src = _Z32_pinned if (_is_cuda and _Z32_pinned is not None) else None
                _stream_cp = torch.cuda.Stream(device=device) if _is_cuda else None
                _stream_cm = torch.cuda.Stream(device=device) if _is_cuda else None

                def _all_dots(c_norm: np.ndarray) -> np.ndarray:  # type: ignore[misc]
                    t, const_mu = _eff_weights(c_norm)
                    t_dev = torch.from_numpy(
                        t.astype(np.float32)
                    ).to(device)
                    # dot accumulator stays on GPU — single CPU transfer at the end
                    dot_dev = torch.zeros(n_frames, dtype=torch.float32, device=device)

                    if _Z_src is not None:
                        # ── Double-buffered prefetch (pinned ↔ CUDA streams) ──────
                        # While GPU computes block k, copy block k+1 asynchronously.
                        def _prefetch(lo: int):
                            hi = min(lo + atom_block, N_atoms)
                            with torch.cuda.stream(_stream_cp):
                                return _Z_src[lo:hi].to(device, non_blocking=True)

                        z_next = _prefetch(0)
                        for lo in range(0, N_atoms, atom_block):
                            hi = min(lo + atom_block, N_atoms)
                            next_lo = lo + atom_block
                            # Start prefetch of next block before current compute
                            if next_lo < N_atoms:
                                z_prefetch = _prefetch(next_lo)
                            # Wait for current block to be ready, then compute
                            torch.cuda.current_stream(device).wait_stream(_stream_cp)
                            z_t = z_next
                            with torch.cuda.stream(_stream_cm):
                                proj = z_t @ W_t.T
                                proj += b_t
                                proj.cos_()
                                proj *= float(scale)
                                contrib = (proj * t_dev).sum(dim=1)
                                dot_dev.scatter_add_(0, fi_dev_t[lo:hi], contrib)
                            torch.cuda.current_stream(device).wait_stream(_stream_cm)
                            if next_lo < N_atoms:
                                z_next = z_prefetch
                    else:
                        # ── Fallback: simple loop (pageable memory) ───────────────
                        for lo in range(0, N_atoms, atom_block):
                            hi = min(lo + atom_block, N_atoms)
                            z_t = torch.from_numpy(Z32[lo:hi]).to(device)
                            proj = z_t @ W_t.T
                            proj += b_t
                            proj.cos_()
                            proj *= float(scale)
                            contrib = (proj * t_dev).sum(dim=1)
                            dot_dev.scatter_add_(0, fi_dev_t[lo:hi], contrib)

                    # Normalise on GPU, then single D2H transfer
                    dot_dev /= fs_dev_t
                    dot_np = dot_dev.cpu().numpy().astype(np.float64)
                    dot_np -= const_mu
                    return dot_np.astype(np.float32)

            else:
                _all_dots = _all_dots_numpy  # type: ignore[assignment]
    else:
        _all_dots = _all_dots_numpy  # type: ignore[assignment]

    # ── Logging ───────────────────────────────────────────────────────────────

    info("")
    info("Streaming Euclidean FPS (k-centre, X_frame-free):")
    info(f"  - n_frames    : {n_frames:,}")
    info(f"  - K_select    : {K_select:,}")
    info(f"  - seed_idx    : {seed_idx:,}")
    info(f"  - radius_stop : {radius_stop}")
    info(f"  - Device      : {device_str}")

    idx_width = len(f"{max(0, n_frames - 1):,}")
    selected: List[int] = [seed_idx]
    radius_hist: List[float] = []

    # ── Initialise from seed ──────────────────────────────────────────────────

    c_vec = _center_vec(seed_idx)
    c_sq = float(frame_norm_sq[seed_idx])
    dot = _all_dots(c_vec)
    min_dist_sq = frame_norm_sq - 2.0 * dot + c_sq
    np.clip(min_dist_sq, 0.0, None, out=min_dist_sq)
    min_dist_sq[seed_idx] = -np.inf
    pos = min_dist_sq[min_dist_sq > 0.0]
    radius_hist.append(float(np.sqrt(pos.max())) if pos.size else 0.0)

    # ── Main FPS loop ─────────────────────────────────────────────────────────

    last_bin = -1
    for step in range(1, K_select):
        next_idx = int(np.argmax(min_dist_sq))
        radius = float(np.sqrt(max(0.0, min_dist_sq[next_idx])))
        radius_hist.append(radius)

        if radius_stop > 0.0 and radius <= radius_stop:
            info(
                f"  - Early stop at step {step}: "
                f"radius={fmt_float(radius, width=8)} <= radius_stop={radius_stop}"
            )
            break

        selected.append(next_idx)
        min_dist_sq[next_idx] = -np.inf

        c_vec = _center_vec(next_idx)
        c_sq = float(frame_norm_sq[next_idx])
        dot = _all_dots(c_vec)
        new_sq = frame_norm_sq - 2.0 * dot + c_sq
        np.clip(new_sq, 0.0, None, out=new_sq)
        np.minimum(min_dist_sq, new_sq, out=min_dist_sq)

        pct = 100.0 * step / K_select
        bin_idx = _pct_bin(pct, log_step_pct)
        if bin_idx > last_bin or step == K_select - 1:
            pm = min_dist_sq[min_dist_sq > 0.0]
            cur_min = float(np.sqrt(pm.min())) if pm.size else 0.0
            cur_max = float(np.sqrt(pm.max())) if pm.size else 0.0
            info(
                f"  - Progress: {fmt_progress(len(selected), K_select, pct)} | "
                f"picked={next_idx:>{idx_width},d} | radius={fmt_float(radius, width=8)} | "
                f"min/max dist={fmt_float(cur_min, width=8)}/{fmt_float(cur_max, width=8)}"
            )
            last_bin = bin_idx

    info(f"  - Streaming Euclidean FPS done: {len(selected):,} frame(s) selected.")
    return selected, radius_hist


def chess_kcenter_hellinger(
    H_boe_all: np.ndarray,
    K_select: int,
    block_size: int = 200_000,
    fr_eps: float = 1e-12,
    seed: int = 0,
    radius_stop: float = 0.1,
    log_step_pct: int = 10,
    multi_gpu: bool = False,
):
    """k-centre selection on BoE histograms with the Hellinger chord distance.

    Frames are mapped onto the unit sphere positive orthant by

        U_i = sqrt( (H_i + fr_eps) / sum(H_i) + K * fr_eps )

    so the Hellinger distance reduces to the Euclidean chord
    ``sqrt(1 - U_i . U_j)`` between two square-root vectors. ``radius_stop``
    is therefore expressed in that chord unit (range ``[0, sqrt(2)]``).

    Mirrors :func:`chess_kcenter_fisherrao` in structure (multi-GPU /
    single-GPU / NumPy tiers).
    """
    n_frames = H_boe_all.shape[0]
    if n_frames == 0 or K_select <= 0:
        return [], []

    row_sums = H_boe_all.sum(axis=1)
    zero_rows = np.flatnonzero(row_sums <= 0.0)
    if zero_rows.size == n_frames:
        info("Error: all frame histograms are zero. Hellinger distances cannot be computed.")
        return [], []
    elif zero_rows.size > 0:
        info(f"Warning: {zero_rows.size:,} of {n_frames:,} frame histogram(s) are zero.")
    valid_frames = np.flatnonzero(row_sums > 0.0)
    if K_select > valid_frames.size:
        info(
            f"Requested K={K_select:,} exceeds the number of nonzero histograms. "
            f"Clamping to {valid_frames.size:,}."
        )
        K_select = max(1, valid_frames.size)

    rng = np.random.RandomState(int(seed))
    seed_idx = int(valid_frames[rng.randint(0, valid_frames.size)])

    # Hellinger chord distance is also a monotone transform of the same
    # square-root-space affinity used by Fisher--Rao.  Reuse the exact
    # affinity-domain backend and convert only scalar radii.
    if _HAS_TORCH:
        from ..core import _pick_devices

        _, device_ids = _pick_devices(multi_gpu=True) if multi_gpu else (_pick_device(), None)
        if device_ids and len(device_ids) > 1:
            return _spherical_affinity_fps_multi_gpu(
                H_boe_all,
                K_select,
                seed_idx,
                radius_stop,
                "hellinger",
                list(device_ids),
                fr_eps,
                block_size,
            )
        device = f"cuda:{device_ids[0]}" if device_ids else _pick_device()
        return _spherical_affinity_fps_torch(
            H_boe_all,
            K_select,
            seed_idx,
            radius_stop,
            "hellinger",
            device,
            log_step_pct,
            fr_eps,
            block_size,
        )

    U = prepare_hellinger_u_np(H_boe_all, fr_eps)
    return _spherical_affinity_fps_numpy(
        U, K_select, seed_idx, radius_stop, "hellinger", block_size
    )
