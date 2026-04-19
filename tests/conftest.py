"""Test configuration and shared fixtures."""

import pytest


@pytest.fixture
def sample_config():
    """Sample configuration dictionary."""
    return {
        "mode": "sample",
        "paths": {
            "input": "data.extxyz",
            "cache": "embeddings.h5",
            "report_dir": "report",
        },
        "pca": {
            "mode": "auto",
            "batch_size": 100,
        },
        "chess": {
            "k_boe": 32,
        },
    }


@pytest.fixture
def sample_embeddings():
    """Generate sample embedding matrix."""
    import numpy as np
    np.random.seed(42)
    N = 1000
    d = 64
    return np.random.randn(N, d).astype(np.float32)


__all__ = ["sample_config", "sample_embeddings"]
