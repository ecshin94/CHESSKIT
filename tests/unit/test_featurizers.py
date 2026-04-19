"""Unit tests for featurizer system (registry, mock, WaCSF)."""

import os
import tempfile
import inspect

import numpy as np
import pytest

from chess.featurizers import Featurizer, FeaturizerRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_atoms(n: int = 8, periodic: bool = True):
    """Create a small NaCl-like structure for testing."""
    pytest.importorskip("ase")
    from ase import Atoms

    if periodic:
        # Simple cubic lattice, alternating Na/Cl
        a = 4.0
        positions = [
            [0, 0, 0], [a / 2, 0, 0],
            [0, a / 2, 0], [0, 0, a / 2],
            [a / 2, a / 2, 0], [a / 2, 0, a / 2],
            [0, a / 2, a / 2], [a / 2, a / 2, a / 2],
        ][:n]
        numbers = ([11, 17] * 4)[:n]  # Na, Cl alternating
        return Atoms(numbers=numbers, positions=positions, cell=[a, a, a], pbc=True)
    else:
        from ase.build import molecule
        return molecule("H2O")


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

def test_registry_lists_featurizers():
    """Registry should contain at least 'wacsf' after package import."""
    available = FeaturizerRegistry.list_available()
    assert isinstance(available, dict)
    assert "wacsf" in available, (
        f"'wacsf' not found in registry. Available: {list(available.keys())}"
    )


def test_registry_create_wacsf():
    """FeaturizerRegistry.create('wacsf') should return a WaCSFFeaturizer."""
    pytest.importorskip("torch")
    pytest.importorskip("h5py")
    pytest.importorskip("ase")

    feat = FeaturizerRegistry.create("wacsf", rcut=4.0)
    assert feat.name == "wacsf"
    assert feat.embedding_dim > 0


# ---------------------------------------------------------------------------
# Mock featurizer (regression baseline)
# ---------------------------------------------------------------------------

class MockFeaturizer(Featurizer):
    """Minimal mock for base-class contract tests."""

    @property
    def name(self) -> str:
        return "mock"

    @property
    def embedding_dim(self) -> int:
        return 32

    def featurize(self, frames, h5_path: str):
        N = 100
        E = np.random.randn(N, 32).astype(np.float32)
        frame_counts = [10, 20, 30, 40]
        F = np.random.randn(N, 3).astype(np.float32)
        return frame_counts, {"source": "mock"}

    def supports_batch(self) -> bool:
        return True

    def supports_forces(self) -> bool:
        return True


def test_mock_featurizer_contract():
    """Mock featurizer satisfies base-class contract."""
    feat = MockFeaturizer()
    assert feat.name == "mock"
    assert feat.embedding_dim == 32
    assert feat.supports_batch()
    assert feat.supports_forces()


def test_sevennet_mp_worker_args_parser_accepts_current_layout():
    """SevenNet multi-GPU worker arg parsing should accept current 11-arg spawn layout."""
    from chess.featurizers import _sevennet_impl

    parsed_current = _sevennet_impl._parse_mp_inference_worker_args(
        [0, 1],
        [(0, 4), (4, 8)],
        "/tmp/frames.extxyz",
        ["/tmp/shard0.h5", "/tmp/shard1.h5"],
        "7net-0",
        6.0,
        None,
        False,
        True,
        False,
        32,
    )
    assert parsed_current[4] == "7net-0"
    assert parsed_current[7] is False
    assert parsed_current[8] is True
    assert parsed_current[9] is False
    assert parsed_current[10] == 32

    # Legacy layouts (12-arg, 8-arg) are no longer supported; passing the wrong
    # number of arguments should raise TypeError.
    with pytest.raises(TypeError, match="unsupported argument layout"):
        _sevennet_impl._parse_mp_inference_worker_args(
            [0, 1],
            [(0, 4), (4, 8)],
            "/tmp/frames.extxyz",
            ["/tmp/shard0.h5", "/tmp/shard1.h5"],
            "/tmp/graph-cache",  # extra legacy arg → 12 total
            "7net-0",
            6.0,
            None,
            False,
            True,
            False,
            16,
        )


def test_sevennet_normalize_cuda_device_adds_default_index():
    """A bare torch.device('cuda') should be normalized to an explicit device index."""
    pytest.importorskip("torch")
    from chess.featurizers import _sevennet_impl
    import torch

    dev = _sevennet_impl._normalize_cuda_device(torch.device("cuda"))
    assert dev.type == "cuda"
    assert dev.index == 0


def test_sevennet_multi_gpu_keeps_flash_backend_enabled():
    """Flash backend request should be preserved for spawned multi-GPU workers."""
    from chess.featurizers import _sevennet_impl

    cueq, flash, oeq = _sevennet_impl._sanitize_worker_backend_flags(
        False,
        True,
        False,
        multi_gpu=True,
        n_gpu_workers=2,
    )

    assert cueq is False
    assert flash is True
    assert oeq is False


# ---------------------------------------------------------------------------
# WaCSFFeaturizer unit tests
# ---------------------------------------------------------------------------

wacsf_deps = pytest.mark.skipif(
    not all(
        __import__("importlib").util.find_spec(p)
        for p in ("torch", "h5py", "ase")
    ),
    reason="torch, h5py, and ase are required for wACSF tests",
)


@wacsf_deps
def test_wacsf_init_defaults():
    """WaCSFFeaturizer default construction."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    feat = WaCSFFeaturizer()
    assert feat.name == "wacsf"
    assert feat.rcut == 6.0
    assert feat.embedding_dim == len(feat.g2_params) + len(feat.g4_params)
    assert feat.embedding_dim > 0
    assert feat.supports_batch() is True
    assert feat.supports_forces() is False


@wacsf_deps
def test_wacsf_custom_params():
    """Custom G2/G4 params are accepted and set embedding_dim correctly."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    g2 = [[0.1, 0.0], [1.0, 0.0]]
    g4 = [[0.01, 1.0, 1.0]]
    feat = WaCSFFeaturizer(rcut=5.0, g2_params=g2, g4_params=g4)
    assert feat.embedding_dim == 3    # 2 G2 + 1 G4


@wacsf_deps
def test_wacsf_g2_only():
    """WaCSFFeaturizer with G4 disabled (empty g4_params)."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    feat = WaCSFFeaturizer(g2_params=[[0.5, 0.0], [1.0, 0.0]], g4_params=[])
    assert feat.embedding_dim == 2


@wacsf_deps
def test_wacsf_no_params_raises():
    """Empty G2 and G4 params should raise ValueError."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    with pytest.raises(ValueError, match="at least one"):
        WaCSFFeaturizer(g2_params=[], g4_params=[])


@wacsf_deps
def test_wacsf_featurize_periodic(tmp_path):
    """End-to-end featurize on a small periodic structure (CPU)."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    atoms = _make_atoms(n=8, periodic=True)
    frames = [atoms, atoms]  # 2 identical frames

    h5_file = str(tmp_path / "test_wacsf.h5")
    feat = WaCSFFeaturizer(
        rcut=4.0,
        g2_params=[[0.5, 0.0], [1.0, 0.0]],
        g4_params=[[0.001, 1.0, 1.0]],
        device="cpu",
    )
    frame_counts, metadata = feat.featurize(frames, h5_file)

    # frame_counts
    assert frame_counts == [8, 8]

    # HDF5 datasets
    import h5py
    with h5py.File(h5_file, "r") as h5:
        E = h5["E"][:]
        F = h5["F"][:]
        fc = h5["frame_counts"][:]

    total_atoms = sum(frame_counts)
    assert E.shape == (total_atoms, feat.embedding_dim)
    assert F.shape == (total_atoms, 3)
    assert fc.tolist() == frame_counts
    assert E.dtype == np.float32
    assert not np.isnan(E).any(), "NaN values found in embeddings"

    # Metadata
    assert metadata["source"] == "wacsf"
    assert metadata["embedding_dim"] == feat.embedding_dim
    assert metadata["rcut"] == 4.0


@wacsf_deps
def test_wacsf_featurize_molecule(tmp_path):
    """End-to-end featurize on a non-periodic molecule (CPU)."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    atoms = _make_atoms(periodic=False)  # H2O
    h5_file = str(tmp_path / "mol_wacsf.h5")
    feat = WaCSFFeaturizer(rcut=3.0, g2_params=[[0.5, 0.0]], g4_params=[], device="cpu")
    frame_counts, _ = feat.featurize([atoms], h5_file)

    assert len(frame_counts) == 1
    assert frame_counts[0] == len(atoms)

    import h5py
    with h5py.File(h5_file, "r") as h5:
        E = h5["E"][:]
    assert E.shape[0] == len(atoms)
    assert E.shape[1] == 1  # one G2 param


@wacsf_deps
def test_wacsf_featurize_no_forces_uses_zeros(tmp_path):
    """Frames without forces should store zero force arrays (not raise)."""
    from chess.featurizers.wacsf import WaCSFFeaturizer
    from ase import Atoms

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])  # no forces
    h5_file = str(tmp_path / "noforce_wacsf.h5")
    feat = WaCSFFeaturizer(rcut=2.0, g2_params=[[0.5, 0.0]], g4_params=[], device="cpu")
    feat.featurize([atoms], h5_file)

    import h5py
    with h5py.File(h5_file, "r") as h5:
        F = h5["F"][:]
    assert np.allclose(F, 0.0)


@wacsf_deps
@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("torch") or
    not __import__("torch").cuda.is_available(),
    reason="CUDA not available",
)
def test_wacsf_featurize_gpu(tmp_path):
    """wACSF featurize runs on GPU when CUDA is available."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    atoms = _make_atoms(n=8, periodic=True)
    h5_file = str(tmp_path / "gpu_wacsf.h5")
    feat = WaCSFFeaturizer(rcut=4.0, g2_params=[[0.5, 0.0]], g4_params=[], device="cuda")
    frame_counts, metadata = feat.featurize([atoms], h5_file)

    assert metadata["device"].startswith("cuda")
    assert frame_counts == [8]


@wacsf_deps
def test_wacsf_get_config_dict():
    """get_config_dict should contain all constructor parameters."""
    from chess.featurizers.wacsf import WaCSFFeaturizer

    g2 = [[0.1, 0.0]]
    g4 = [[0.001, 1.0, 1.0]]
    feat = WaCSFFeaturizer(rcut=5.0, g2_params=g2, g4_params=g4, device="cpu")
    cfg = feat.get_config_dict()

    assert cfg["name"] == "wacsf"
    assert cfg["rcut"] == 5.0
    assert cfg["g2_params"] == g2
    assert cfg["g4_params"] == g4
    assert cfg["device"] == "cpu"
    assert cfg["embedding_dim"] == 2


# ---------------------------------------------------------------------------
# wACSF torch implementation unit tests
# ---------------------------------------------------------------------------

@wacsf_deps
def test_cosine_cutoff_boundary():
    """Cosine cutoff should be 1.0 at r=0, 0.0 at r>=rcut."""
    import torch
    from chess.featurizers._wacsf_torch_impl import _cosine_cutoff

    rcut = 6.0
    r = torch.tensor([0.0, 3.0, 6.0, 7.0])
    fc = _cosine_cutoff(r, rcut)

    assert abs(fc[0].item() - 1.0) < 1e-5, "fc(0) should be 1"
    assert 0.0 < fc[1].item() < 1.0, "fc(3.0) should be in (0,1)"
    assert fc[2].item() == 0.0, "fc(rcut) should be 0"
    assert fc[3].item() == 0.0, "fc(>rcut) should be 0"


@wacsf_deps
def test_wacsf_embedding_is_element_agnostic(tmp_path):
    """Embedding dim must be independent of the chemical species present."""
    from chess.featurizers.wacsf import WaCSFFeaturizer
    from ase import Atoms

    g2 = [[0.5, 0.0]]
    g4 = [[0.001, 1.0, 1.0]]

    # Two structures with different elements
    h2o = Atoms("H2O", positions=[[0, 0, 0], [0, 0, 0.96], [0, 0.76, 0.59]])
    nacl = Atoms(
        numbers=[11, 17], positions=[[0, 0, 0], [2.82, 0, 0]]
    )

    feat = WaCSFFeaturizer(rcut=3.5, g2_params=g2, g4_params=g4, device="cpu")

    for at, name in [(h2o, "H2O"), (nacl, "NaCl")]:
        h5 = str(tmp_path / f"{name}.h5")
        feat.featurize([at], h5)
        import h5py
        with h5py.File(h5, "r") as f:
            E = f["E"][:]
        assert E.shape[1] == feat.embedding_dim, (
            f"{name}: expected dim={feat.embedding_dim}, got {E.shape[1]}"
        )


@pytest.mark.skipif(
    not all(
        __import__("importlib").util.find_spec(p)
        for p in ("torch", "sevenn", "h5py")
    ),
    reason="torch, sevenn, and h5py are required for SevenNet tests",
)
def test_sevennet_embedding_dim_auto_detect(monkeypatch, tmp_path):
    """SevenNetFeaturizer should infer embedding_dim from written HDF5 E shape."""
    import h5py
    from chess.featurizers.sevennet import SevenNetFeaturizer
    from chess.featurizers import _sevennet_impl

    feat = SevenNetFeaturizer(model="7net-0", device="cpu")
    assert feat.embedding_dim == 0

    def _mock_impl(
        ext_frames,
        model_name="7net-0",
        device_pref="auto",
        h5_path="./embeddings.h5",
        cutoff=6.0,
        modality=None,
        enable_cueq=False,
        enable_flash=False,
        enable_oeq=False,
        multi_gpu=False,
        gpu_ids=None,
        batch_size=32,
    ):
        with h5py.File(h5_path, "w") as h5:
            h5.create_dataset("E", data=np.zeros((5, 37), dtype=np.float32))
            h5.create_dataset("F", data=np.zeros((5, 3), dtype=np.float32))
            h5.create_dataset("frame_counts", data=np.array([2, 3], dtype=np.int64))
        return [2, 3], "cpu"

    monkeypatch.setattr(_sevennet_impl, "sevennet_node_embeddings_impl", _mock_impl)

    out_h5 = str(tmp_path / "sevennet_mock.h5")
    frame_counts, metadata = feat.featurize([[0, 1], [0, 1, 2]], out_h5)

    assert frame_counts == [2, 3]
    assert metadata["embedding_dim"] == 37
    assert feat.embedding_dim == 37


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
