"""
Tests for multi-GPU functionality.

These tests verify that multi-GPU features work correctly when
multiple GPUs are available.
"""

import pytest
import numpy as np

pytest.importorskip("torch")
import torch


def test_get_available_gpus():
    """Test GPU detection."""
    from chess.core import get_available_gpus

    gpus = get_available_gpus()
    assert isinstance(gpus, list)
    assert all(isinstance(g, int) for g in gpus)


def test_pick_devices_single():
    """Test single-device selection."""
    from chess.core import _pick_devices

    device, ids = _pick_devices(multi_gpu=False)
    assert device in ["cuda", "mps", "cpu"]
    assert ids is None


def test_pick_devices_multi_automatically_uses_all_visible_gpus(monkeypatch):
    """Automatic multi-device selection uses every visible CUDA GPU."""
    import chess.core as core

    monkeypatch.setattr(core, "get_available_gpus", lambda: [0, 1, 2])
    device, ids = core._pick_devices(multi_gpu=True)
    assert device == "cuda"
    assert ids == [0, 1, 2]


def test_split_data_across_gpus():
    """Test data splitting for multi-GPU."""
    from chess.distributed import split_data_across_gpus

    data = np.arange(1000)
    chunks = split_data_across_gpus(data, n_gpus=4)

    assert len(chunks) == 4
    assert all(isinstance(c, np.ndarray) for c in chunks)

    # Verify chunks reconstruct original
    reconstructed = np.concatenate(chunks)
    np.testing.assert_array_equal(reconstructed, data)


def test_split_data_single_gpu():
    """Test data splitting with single GPU."""
    from chess.distributed import split_data_across_gpus

    data = np.arange(100)
    chunks = split_data_across_gpus(data, n_gpus=1)

    assert len(chunks) == 1
    np.testing.assert_array_equal(chunks[0], data)


def test_validate_gpu_config_uses_current_path(monkeypatch):
    """Validate the canonical featurizer.config multi-GPU setting."""
    import chess.core as core
    from chess.config import validate_gpu_config

    monkeypatch.setattr(core, "get_available_gpus", lambda: [0, 1])
    cfg = {
        "featurizer": {"config": {"multi_gpu": True}}
    }

    # Should not raise
    validate_gpu_config(cfg)


def test_validate_gpu_config_no_gpus_warning(monkeypatch):
    """Test GPU config validation when no GPUs and multi_gpu=true."""
    from chess.config import validate_gpu_config

    import chess.core as core

    monkeypatch.setattr(core, "get_available_gpus", lambda: [])
    cfg = {"featurizer": {"config": {"multi_gpu": True}}}

    # Should not raise
    validate_gpu_config(cfg)


def test_merge_results():
    """Test result merging after multi-GPU processing."""
    from chess.distributed import merge_results

    results = [
        np.array([[1, 2], [3, 4]]),
        np.array([[5, 6], [7, 8]]),
        np.array([[9, 10]])
    ]

    merged = merge_results(results)
    expected = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])

    np.testing.assert_array_equal(merged, expected)


def test_auto_radius_from_nn_fisherrao_is_removed():
    """Sample mode requires an explicit radius and exposes no auto-radius stub."""
    import chess.metrics.chess_metrics as chess_metrics

    assert not hasattr(chess_metrics, "auto_radius_from_nn_fisherrao")


@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires 2+ CUDA GPUs",
)
def test_dataparallel_wrapper():
    """Test DataParallel wrapper."""
    from chess.distributed import DataParallelWrapper
    import torch.nn as nn

    # Simple test model
    model = nn.Linear(10, 5)

    # Wrap with DataParallel
    wrapper = DataParallelWrapper(model, device_ids=[0, 1])

    assert wrapper.device_ids == [0, 1]
    assert wrapper.primary_device == "cuda:0"

    # Test forward pass
    x = torch.randn(4, 10).to("cuda:0")
    out = wrapper(x)

    assert out.shape == (4, 5)
    assert out.device.type == "cuda"


@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires 2+ CUDA GPUs",
)
@pytest.mark.parametrize("soft_chess", [False, True])
def test_frame_sharded_boe_multi_gpu_matches_single_gpu(soft_chess):
    from sklearn.cluster import MiniBatchKMeans
    from chess.chess_utils import build_frame_boe_hist

    rng = np.random.default_rng(2026)
    embeddings = rng.normal(size=(96, 6)).astype(np.float32)
    frame_counts = [11, 17, 13, 19, 16, 20]
    kmeans = MiniBatchKMeans(
        n_clusters=8, random_state=4, batch_size=32, n_init="auto"
    ).fit(embeddings)
    kwargs = dict(
        assign_batch=17,
        soft_chess=soft_chess,
        soft_keep_mass=0.95,
        soft_target_leakage=0.1,
        soft_top_m=6,
        soft_subsample_atoms=96,
        soft_bisect_tol=1e-5,
    )

    single = build_frame_boe_hist(
        embeddings, frame_counts, kmeans, compute_device="cuda:0", multi_gpu=False, **kwargs
    )
    distributed = build_frame_boe_hist(
        embeddings, frame_counts, kmeans, compute_device="auto", multi_gpu=True, **kwargs
    )

    np.testing.assert_allclose(distributed, single, rtol=2e-4, atol=2e-4)
