"""Regression coverage for optional Torch compute backends.

The production cache stays HDF5/NumPy.  These tests pin the CPU fallback
semantics, which are also the reference result for CUDA and MPS execution.
"""

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from chess.chess_utils import (
    build_frame_boe_hist,
    build_frame_kme,
    fit_kme_rff_basis,
    project_frame_kme,
)


def test_hard_boe_cpu_compute_device_matches_sklearn_assignment():
    rng = np.random.default_rng(123)
    embeddings = rng.normal(size=(12, 3)).astype(np.float32)
    frame_counts = [3, 4, 5]
    kmeans = MiniBatchKMeans(n_clusters=3, random_state=0, batch_size=6, n_init="auto")
    kmeans.fit(embeddings)

    observed = build_frame_boe_hist(
        embeddings,
        frame_counts,
        kmeans,
        assign_batch=4,
        compute_device="cpu",
    )
    labels = kmeans.predict(embeddings)
    expected = np.zeros((3, 3), dtype=np.float32)
    frame_ids = np.repeat(np.arange(3), frame_counts)
    np.add.at(expected, (frame_ids, labels), 1.0)

    np.testing.assert_array_equal(observed, expected)


def test_kme_cpu_compute_device_is_deterministic():
    rng = np.random.default_rng(321)
    embeddings = rng.normal(size=(10, 4)).astype(np.float32)
    frame_counts = [2, 3, 5]
    kwargs = dict(
        rff_dim=7,
        sigma_scale=1.0,
        subsample_atoms=10,
        block_size=3,
        frame_chunk_size=2,
        seed=9,
    )

    default = build_frame_kme(embeddings, frame_counts, compute_device="cpu", **kwargs)
    explicit = build_frame_kme(embeddings, frame_counts, compute_device="cpu", **kwargs)

    np.testing.assert_allclose(default, explicit, rtol=0.0, atol=0.0)


def test_frame_shards_are_contiguous_complete_and_atom_balanced():
    from chess.chess_utils import _balanced_frame_shards

    shards = _balanced_frame_shards([2, 8, 1, 7, 2], 2)

    assert shards == [(0, 2, 0, 10), (2, 5, 10, 20)]


def test_frame_sharded_histograms_merge_in_original_frame_and_atom_order(monkeypatch):
    import chess.chess_utils as utils

    frame_counts = [2, 8, 1, 7, 2]
    embeddings = np.arange(40, dtype=np.float32).reshape(20, 2)
    centers = np.zeros((2, 2), dtype=np.float32)

    def _fake_hard(local_atoms, local_frame_ids, _centers, **kwargs):
        labels = (local_atoms[:, 0].astype(np.int64) // 2 % 2).astype(np.int32)
        hist = np.zeros((kwargs["n_frames"], 2), dtype=np.float32)
        np.add.at(hist, (local_frame_ids, labels), 1.0)
        return hist, labels if kwargs["return_labels"] else None

    monkeypatch.setattr(utils, "_build_hard_boe_torch", _fake_hard)
    observed_hist, observed_labels = utils._run_frame_sharded_boe_torch(
        embeddings,
        frame_counts,
        centers,
        devices=["fake:0", "fake:1"],
        assign_batch=4,
        log_step_pct=10,
        return_labels=True,
        soft_chess=False,
    )

    expected_labels = (embeddings[:, 0].astype(np.int64) // 2 % 2).astype(np.int32)
    expected_hist = np.zeros((len(frame_counts), 2), dtype=np.float32)
    np.add.at(
        expected_hist,
        (np.repeat(np.arange(len(frame_counts)), frame_counts), expected_labels),
        1.0,
    )
    np.testing.assert_array_equal(observed_hist, expected_hist)
    np.testing.assert_array_equal(observed_labels, expected_labels)


def test_hard_boe_multi_gpu_dispatches_to_frame_sharded_backend(monkeypatch):
    import chess.chess_utils as utils

    embeddings = np.arange(20, dtype=np.float32).reshape(10, 2)
    frame_counts = [2, 3, 5]
    kmeans = MiniBatchKMeans(n_clusters=2, random_state=0, n_init="auto").fit(embeddings)
    expected = np.asarray([[2, 0], [1, 2], [0, 5]], dtype=np.float32)
    captured = {}

    monkeypatch.setattr(
        utils, "_resolve_boe_multi_gpu_devices", lambda *args: ["cuda:0", "cuda:1"]
    )

    def _fake_sharded(*args, **kwargs):
        captured.update(kwargs)
        return expected, None

    monkeypatch.setattr(utils, "_run_frame_sharded_boe_torch", _fake_sharded)
    observed = utils.build_frame_boe_hist(
        embeddings,
        frame_counts,
        kmeans,
        compute_device="auto",
        multi_gpu=True,
    )

    np.testing.assert_array_equal(observed, expected)
    assert captured["devices"] == ["cuda:0", "cuda:1"]
    assert captured["soft_chess"] is False


def test_soft_boe_multi_gpu_dispatches_to_frame_sharded_backend(monkeypatch):
    import chess.chess_utils as utils

    embeddings = np.arange(20, dtype=np.float32).reshape(10, 2)
    frame_counts = [2, 3, 5]
    kmeans = MiniBatchKMeans(n_clusters=2, random_state=0, n_init="auto").fit(embeddings)
    expected = np.asarray([[1.5, 0.5], [1.0, 2.0], [0.5, 4.5]], dtype=np.float32)
    captured = {}

    monkeypatch.setattr(
        utils, "_resolve_boe_multi_gpu_devices", lambda *args: ["cuda:0", "cuda:1"]
    )
    monkeypatch.setattr(utils, "_estimate_soft_sigma", lambda *args, **kwargs: (1.0, 0.1))

    def _fake_sharded(*args, **kwargs):
        captured.update(kwargs)
        return expected, None

    monkeypatch.setattr(utils, "_run_frame_sharded_boe_torch", _fake_sharded)
    observed = utils.build_frame_boe_hist(
        embeddings,
        frame_counts,
        kmeans,
        soft_chess=True,
        soft_target_leakage=0.1,
        compute_device="auto",
        multi_gpu=True,
    )

    np.testing.assert_array_equal(observed, expected)
    assert captured["devices"] == ["cuda:0", "cuda:1"]
    assert captured["soft_chess"] is True
    assert captured["sigma"] == 1.0


def test_fixed_kme_basis_matches_original_builder():
    rng = np.random.default_rng(5)
    embeddings = rng.normal(size=(17, 6)).astype(np.float32)
    counts = [4, 7, 6]
    basis = fit_kme_rff_basis(
        embeddings,
        rff_dim=23,
        sigma_scale=0.8,
        subsample_atoms=11,
        seed=9,
    )
    projected = project_frame_kme(embeddings, counts, basis, block_size=5)
    expected = build_frame_kme(
        embeddings,
        counts,
        rff_dim=23,
        sigma_scale=0.8,
        subsample_atoms=11,
        block_size=5,
        seed=9,
        compute_device="cpu",
    )
    np.testing.assert_allclose(projected, expected, rtol=2e-5, atol=2e-6)

