"""Tests for sampling-stage first-moment Hard-CHESS refinement."""

import numpy as np

from chess.metrics import first_residual_moment, refine_hard_chess_fibers


def test_first_residual_moment_is_frame_normalized():
    embedding = np.asarray([[0.1, 0.0], [0.3, 0.0], [1.2, 0.0]], dtype=np.float32)
    centers = np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    result = first_residual_moment(embedding, centers, assign_batch=2)
    np.testing.assert_allclose(result, [[0.4 / 3.0, 0.0], [0.2 / 3.0, 0.0]], atol=1.0e-7)


def test_refinement_keeps_hard_centers_and_adds_non_singleton_medoid():
    # Frames 0,1,2 form one fiber; frame 3 is a singleton fiber.
    Z_atoms = np.asarray([[0.0], [0.1], [2.0], [5.0]], dtype=np.float32)
    selected, details = refine_hard_chess_fibers(
        Z_atoms,
        frame_counts=[1, 1, 1, 1],
        fiber_labels=[0, 0, 0, 1],
        centers=np.asarray([[0.0]], dtype=np.float32),
        hard_center_frame_ids=[0, 3],
        epsilon_R=0.2,
        assign_batch=2,
    )
    assert selected == [0, 2, 3]
    assert details[0].medoid_frame_ids.tolist() == [0, 2]
    assert 1 not in details


def test_refinement_repairs_tied_center_labels_and_keeps_every_hard_center():
    # Generic argmin tie-breaking can assign frame 1 (also a hard center) to
    # fiber 0 when both hard-center representations are identical.
    selected, details = refine_hard_chess_fibers(
        Z_atoms=np.asarray([[0.0], [0.0], [0.1]], dtype=np.float32),
        frame_counts=[1, 1, 1],
        fiber_labels=[0, 0, 0],
        centers=np.asarray([[0.0]], dtype=np.float32),
        hard_center_frame_ids=[0, 1],
        epsilon_R=1.0,
    )

    assert set(selected).issuperset({0, 1})
    assert len(selected) >= 2
    assert 1 not in details  # repaired fiber 1 is a singleton


def test_refinement_rejects_second_moment_value_at_config_boundary():
    from chess.config import validate_mode_config

    cfg = {
        "mode": "sample",
        "paths": {"cache": "cache.h5"},
        "sample": {"metric": "fisherrao", "moment": 2},
    }
    try:
        validate_mode_config(cfg)
    except ValueError as exc:
        assert "sample.moment must be 0 or 1" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("moment=2 must be rejected")
