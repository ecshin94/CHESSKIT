import numpy as np
import pytest

from sklearn.cluster import MiniBatchKMeans

from chess.chess_utils import (
    _estimate_soft_sigma,
    _resolve_torch_accelerator,
    build_frame_boe_hist,
    fit_soft_boe_bandwidth,
)


def test_soft_chess_accepts_soft_keep_mass():
    rng = np.random.default_rng(0)
    Z_atoms = rng.normal(size=(200, 8)).astype(np.float32)

    kmeans = MiniBatchKMeans(
        n_clusters=16,
        random_state=0,
        batch_size=64,
        n_init="auto",
    )
    kmeans.fit(Z_atoms)

    H = build_frame_boe_hist(
        Z_atoms,
        frame_counts=[200],
        kmeans=kmeans,
        assign_batch=100,
        soft_chess=True,
        soft_keep_mass=0.99,
    )

    assert H.shape == (1, 16)
    assert np.isfinite(H).all()
    np.testing.assert_allclose(H.sum(), 200.0, rtol=1e-6)


def test_soft_chess_sigma_is_not_stuck_at_lower_bound(capsys):
    rng = np.random.default_rng(0)
    Z_atoms = rng.normal(size=(200, 8)).astype(np.float32)

    kmeans = MiniBatchKMeans(
        n_clusters=16,
        random_state=0,
        batch_size=64,
        n_init="auto",
    )
    kmeans.fit(Z_atoms)

    build_frame_boe_hist(
        Z_atoms,
        frame_counts=[200],
        kmeans=kmeans,
        assign_batch=100,
        soft_chess=True,
        soft_target_leakage=0.5,
        soft_top_m=16,
        soft_subsample_atoms=100,
    )

    captured = capsys.readouterr()
    assert "Soft CHESS: sigma=1e-08" not in captured.out
    assert "Soft CHESS: sigma=1e-08" not in captured.err


def test_soft_sigma_matches_requested_pre_truncation_leakage():
    rng = np.random.default_rng(4)
    embeddings = rng.normal(size=(300, 6)).astype(np.float32)
    kmeans = MiniBatchKMeans(n_clusters=12, random_state=1, batch_size=64, n_init="auto")
    kmeans.fit(embeddings)

    sigma, achieved = _estimate_soft_sigma(
        embeddings,
        np.asarray(kmeans.cluster_centers_, dtype=np.float32),
        target_leakage=0.2,
        top_m=8,
        subsample_atoms=200,
        bisect_tol=1e-4,
    )

    assert sigma > 1e-8
    assert abs(achieved - 0.2) <= 1e-4


def test_soft_top_m_one_reduces_to_hard_assignment():
    rng = np.random.default_rng(8)
    embeddings = rng.normal(size=(30, 5)).astype(np.float32)
    frame_counts = [9, 11, 10]
    kmeans = MiniBatchKMeans(n_clusters=6, random_state=2, batch_size=16, n_init="auto")
    kmeans.fit(embeddings)

    hard = build_frame_boe_hist(
        embeddings, frame_counts, kmeans, assign_batch=7, compute_device="cpu"
    )
    soft = build_frame_boe_hist(
        embeddings,
        frame_counts,
        kmeans,
        assign_batch=7,
        soft_chess=True,
        soft_target_leakage=0.0,
        soft_top_m=1,
        compute_device="cpu",
    )

    np.testing.assert_array_equal(soft, hard)


@pytest.mark.skipif(
    _resolve_torch_accelerator("auto") is None,
    reason="CUDA/MPS accelerator is not available",
)
def test_soft_chess_accelerator_matches_cpu():
    rng = np.random.default_rng(11)
    embeddings = rng.normal(size=(80, 5)).astype(np.float32)
    frame_counts = [17, 23, 19, 21]
    kmeans = MiniBatchKMeans(n_clusters=8, random_state=3, batch_size=32, n_init="auto")
    kmeans.fit(embeddings)
    kwargs = dict(
        assign_batch=19,
        soft_chess=True,
        soft_keep_mass=0.95,
        soft_target_leakage=0.15,
        soft_top_m=6,
        soft_subsample_atoms=80,
        soft_bisect_tol=1e-5,
    )

    cpu = build_frame_boe_hist(
        embeddings, frame_counts, kmeans, compute_device="cpu", **kwargs
    )
    accelerated = build_frame_boe_hist(
        embeddings, frame_counts, kmeans, compute_device="auto", **kwargs
    )

    np.testing.assert_allclose(accelerated, cpu, rtol=2e-4, atol=2e-4)


def test_fixed_soft_sigma_matches_joint_assignment():
    rng = np.random.default_rng(31)
    training = rng.normal(size=(120, 7)).astype(np.float32)
    inference = rng.normal(size=(27, 7)).astype(np.float32)
    codebook = MiniBatchKMeans(
        n_clusters=9,
        random_state=4,
        batch_size=32,
        n_init="auto",
    ).fit(training)
    sigma, _ = fit_soft_boe_bandwidth(
        training,
        codebook,
        target_leakage=0.1,
        top_m=7,
        subsample_atoms=120,
    )

    joint = build_frame_boe_hist(
        inference,
        [8, 9, 10],
        codebook,
        soft_chess=True,
        soft_sigma=sigma,
        soft_top_m=7,
        compute_device="cpu",
    )
    separate = np.concatenate(
        [
            build_frame_boe_hist(
                inference[lo:hi],
                [hi - lo],
                codebook,
                soft_chess=True,
                soft_sigma=sigma,
                soft_top_m=7,
                compute_device="cpu",
            )
            for lo, hi in ((0, 8), (8, 17), (17, 27))
        ],
        axis=0,
    )
    np.testing.assert_allclose(separate, joint, rtol=1e-6, atol=1e-6)

