"""Metrics layer: distance metrics for frame selection."""

from .chess_metrics import (
    fisherrao_distance_block,
    prepare_fisherrao_phi_np,
    prepare_fisherrao_phi_torch,
    fisherrao_knn_from_phi,
    pairwise_angles_degrees_from_phi,
)
from .hellinger import (
    prepare_hellinger_u_np,
    prepare_hellinger_u_torch,
    hellinger_distance_block,
    hellinger_pairwise_distance_matrix_block,
)
from .fiber_refinement import (
    FiberRefinement,
    first_residual_moment,
    refine_hard_chess_fibers,
)

__all__ = [
    "fisherrao_distance_block",
    "prepare_fisherrao_phi_np",
    "prepare_fisherrao_phi_torch",
    "fisherrao_knn_from_phi",
    "pairwise_angles_degrees_from_phi",
    "prepare_hellinger_u_np",
    "prepare_hellinger_u_torch",
    "hellinger_distance_block",
    "hellinger_pairwise_distance_matrix_block",
    "FiberRefinement",
    "first_residual_moment",
    "refine_hard_chess_fibers",
]
