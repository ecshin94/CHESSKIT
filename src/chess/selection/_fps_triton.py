"""Optional Triton kernels for GPU-resident farthest-point sampling.

The public selection API must not depend on Triton: PyTorch-only and NumPy
paths remain the portable fallbacks.  When Triton is available on CUDA these
kernels fuse the per-centre distance/similarity update with a block-local
arg-reduction, avoiding full-size temporary distance vectors.
"""

from __future__ import annotations

from typing import Optional, Tuple


try:  # Triton is optional and is not available on MPS/CPU installations.
    import torch
    import triton
    import triton.language as tl

    _TRITON_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:  # pragma: no cover - depends on optional runtime
    torch = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORT_ERROR = exc


TRITON_FPS_AVAILABLE = _TRITON_IMPORT_ERROR is None


if TRITON_FPS_AVAILABLE:

    @triton.jit
    def _euclidean_update_reduce_kernel(
        x_ptr,
        norm_ptr,
        center_idx_ptr,
        min_dist_ptr,
        block_score_ptr,
        block_index_ptr,
        n_rows: tl.constexpr,
        n_dim: tl.constexpr,
        block_n: tl.constexpr,
        block_d: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * block_n + tl.arange(0, block_n)
        dims = tl.arange(0, block_d)
        row_mask = rows < n_rows
        dim_mask = dims < n_dim

        center_idx = tl.load(center_idx_ptr)
        center = tl.load(
            x_ptr + center_idx * n_dim + dims,
            mask=dim_mask,
            other=0.0,
        )
        values = tl.load(
            x_ptr + rows[:, None] * n_dim + dims[None, :],
            mask=row_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        dot = tl.sum(values * center[None, :], axis=1)
        row_norm = tl.load(norm_ptr + rows, mask=row_mask, other=0.0)
        center_norm = tl.load(norm_ptr + center_idx)
        new_dist = tl.maximum(row_norm - 2.0 * dot + center_norm, 0.0)
        old_dist = tl.load(min_dist_ptr + rows, mask=row_mask, other=float("inf"))
        updated = tl.minimum(old_dist, new_dist)
        updated = tl.where(rows == center_idx, -float("inf"), updated)
        tl.store(min_dist_ptr + rows, updated, mask=row_mask)

        score = tl.where(row_mask, updated, -float("inf"))
        max_score = tl.max(score, axis=0)
        # Deterministic lowest-index tie break inside each program.
        candidate = tl.where(score == max_score, rows, n_rows)
        max_index = tl.min(candidate, axis=0)
        tl.store(block_score_ptr + pid, max_score)
        tl.store(block_index_ptr + pid, max_index)


    @triton.jit
    def _affinity_update_reduce_kernel(
        x_ptr,
        center_idx_ptr,
        nearest_aff_ptr,
        block_score_ptr,
        block_index_ptr,
        n_rows: tl.constexpr,
        n_dim: tl.constexpr,
        block_n: tl.constexpr,
        block_d: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * block_n + tl.arange(0, block_n)
        dims = tl.arange(0, block_d)
        row_mask = rows < n_rows
        dim_mask = dims < n_dim

        center_idx = tl.load(center_idx_ptr)
        center = tl.load(
            x_ptr + center_idx * n_dim + dims,
            mask=dim_mask,
            other=0.0,
        )
        values = tl.load(
            x_ptr + rows[:, None] * n_dim + dims[None, :],
            mask=row_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        similarity = tl.sum(values * center[None, :], axis=1)
        similarity = tl.maximum(0.0, tl.minimum(1.0, similarity))
        old_aff = tl.load(nearest_aff_ptr + rows, mask=row_mask, other=float("inf"))
        updated = tl.maximum(old_aff, similarity)
        updated = tl.where(rows == center_idx, float("inf"), updated)
        tl.store(nearest_aff_ptr + rows, updated, mask=row_mask)

        # Farthest spherical point == smallest maximum affinity.
        score = tl.where(row_mask, -updated, -float("inf"))
        max_score = tl.max(score, axis=0)
        candidate = tl.where(score == max_score, rows, n_rows)
        min_aff_index = tl.min(candidate, axis=0)
        tl.store(block_score_ptr + pid, max_score)
        tl.store(block_index_ptr + pid, min_aff_index)


def _launch_shape(n_dim: int) -> Tuple[int, int, int]:
    """Return (rows/program, padded dimension, warps) for modest FPS dims."""
    if n_dim <= 32:
        block_n = 128
    elif n_dim <= 64:
        block_n = 64
    elif n_dim <= 128:
        block_n = 32
    elif n_dim <= 256:
        block_n = 16
    else:
        # Very wide descriptors create excessive register pressure; the caller
        # should use the PyTorch GEMV fallback instead.
        raise ValueError("Triton FPS supports feature dimensions up to 256")
    block_d = triton.next_power_of_2(n_dim)
    num_warps = 8 if block_n * block_d >= 4096 else 4
    return block_n, block_d, num_warps


def can_use_triton_fps(x) -> bool:
    """Whether *x* can use the optional fused CUDA FPS kernels."""
    return bool(
        TRITON_FPS_AVAILABLE
        and getattr(x, "is_cuda", False)
        and getattr(x, "dtype", None) == torch.float32
        and x.ndim == 2
        and x.is_contiguous()
        and 0 < int(x.shape[1]) <= 256
    )


def allocate_reduction_buffers(x):
    """Allocate reusable block-level arg-reduction buffers."""
    block_n, _, _ = _launch_shape(int(x.shape[1]))
    n_blocks = triton.cdiv(int(x.shape[0]), block_n)
    return (
        torch.empty(n_blocks, dtype=torch.float32, device=x.device),
        torch.empty(n_blocks, dtype=torch.int64, device=x.device),
    )


def euclidean_update_reduce(
    x,
    norm_sq,
    center_idx,
    min_dist_sq,
    block_score,
    block_index,
):
    """Fused L2 update plus device-resident farthest-point reduction."""
    block_n, block_d, num_warps = _launch_shape(int(x.shape[1]))
    grid = (triton.cdiv(int(x.shape[0]), block_n),)
    _euclidean_update_reduce_kernel[grid](
        x,
        norm_sq,
        center_idx,
        min_dist_sq,
        block_score,
        block_index,
        n_rows=int(x.shape[0]),
        n_dim=int(x.shape[1]),
        block_n=block_n,
        block_d=block_d,
        num_warps=num_warps,
    )
    winner_block = torch.argmax(block_score)
    next_idx = block_index[winner_block]
    return next_idx, block_score[winner_block]


def affinity_update_reduce(
    x,
    center_idx,
    nearest_affinity,
    block_score,
    block_index,
):
    """Fused spherical-affinity update plus farthest-point reduction."""
    block_n, block_d, num_warps = _launch_shape(int(x.shape[1]))
    grid = (triton.cdiv(int(x.shape[0]), block_n),)
    _affinity_update_reduce_kernel[grid](
        x,
        center_idx,
        nearest_affinity,
        block_score,
        block_index,
        n_rows=int(x.shape[0]),
        n_dim=int(x.shape[1]),
        block_n=block_n,
        block_d=block_d,
        num_warps=num_warps,
    )
    winner_block = torch.argmax(block_score)
    next_idx = block_index[winner_block]
    # block_score is -affinity in this kernel.
    return next_idx, -block_score[winner_block]


__all__ = [
    "TRITON_FPS_AVAILABLE",
    "can_use_triton_fps",
    "allocate_reduction_buffers",
    "euclidean_update_reduce",
    "affinity_update_reduce",
]
