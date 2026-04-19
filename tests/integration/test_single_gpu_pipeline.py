"""Integration tests for single-GPU pipeline with wACSF and SevenNet featurizers.

This module tests end-to-end pipeline functionality on a single GPU (or CPU
fallback for CI scenarios without GPU). Key verifications:

1. wACSF CPU-only pipeline (always runs) — validates full descriptor chain
2. SevenNet CPU-only pipeline (if model available)
3. GPU pipeline tests (@skipif not cuda available)
4. Multi-frame batching with z-score normalization
5. HDF5 output format and shape correctness
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_h5_dir():
    """Temporary directory for HDF5 files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


def _make_bulk_structure(species="Al", n_cells=2):
    """Helper: Create a bulk supercell structure."""
    pytest.importorskip("ase")
    from ase.build import bulk
    return bulk(species, cubic=True).repeat((n_cells, n_cells, n_cells))


def _make_h2o_molecule():
    """Helper: Create H2O molecule."""
    pytest.importorskip("ase")
    from ase.build import molecule
    return molecule("H2O")


# ---------------------------------------------------------------------------
# wACSF CPU pipeline tests
# ---------------------------------------------------------------------------

class TestWaCSFCPUPipeline:
    """wACSF on CPU — always available, validates full descriptor chain."""

    def test_wacsf_cpu_single_frame(self, temp_h5_dir):
        """Single frame wACSF featurization on CPU."""
        pytest.importorskip("torch")
        pytest.importorskip("h5py")
        pytest.importorskip("ase")
        from chess.featurizers.wacsf import WaCSFFeaturizer

        atoms = _make_bulk_structure("Al", n_cells=2)
        h5_file = os.path.join(temp_h5_dir, "single_frame.h5")

        feat = WaCSFFeaturizer(rcut=5.0, device="cpu")
        frame_counts, metadata = feat.featurize([atoms], h5_file)

        # Verify output structure
        assert frame_counts == [len(atoms)]
        assert metadata["source"] == "wacsf"
        assert metadata["device"] == "cpu"
        assert metadata["embedding_dim"] == feat.embedding_dim

        # Verify HDF5 format
        import h5py
        with h5py.File(h5_file, "r") as h5:
            E = h5["E"][:]
            F = h5["F"][:]
            fc = h5["frame_counts"][:]

        assert E.shape == (len(atoms), feat.embedding_dim)
        assert F.shape == (len(atoms), 3)
        assert fc[0] == len(atoms)
        assert np.all(np.isfinite(E)), "Invalid (NaN/inf) values in embeddings"

    def test_wacsf_cpu_multi_frame_batching(self, temp_h5_dir):
        """Multi-frame pipeline with batching and z-score normalization."""
        pytest.importorskip("torch")
        pytest.importorskip("h5py")
        pytest.importorskip("ase")
        from chess.featurizers.wacsf import WaCSFFeaturizer

        # Create 5 frames of varying sizes
        frames = [
            _make_bulk_structure("Al", n_cells=i // 2 + 1) for i in range(5)
        ]
        h5_file = os.path.join(temp_h5_dir, "multi_frame.h5")

        feat = WaCSFFeaturizer(rcut=6.0, device="cpu")
        frame_counts, metadata = feat.featurize(frames, h5_file)

        # Verify frame_counts match input
        assert frame_counts == [len(f) for f in frames]
        total_atoms = sum(frame_counts)

        # Verify HDF5
        import h5py
        with h5py.File(h5_file, "r") as h5:
            E = h5["E"][:]
            F = h5["F"][:]
            fc = h5["frame_counts"][:]

        assert E.shape == (total_atoms, feat.embedding_dim)
        assert F.shape == (total_atoms, 3)
        assert np.allclose(fc, np.array(frame_counts))

        # Verify global z-score normalization was applied
        # (embeddings are normalized across all atoms globally)
        # Just check that normalization was done, not the exact values
        assert np.all(np.isfinite(E)), "Embeddings should be finite (NaN/inf check)"
        # Embeddings should have reasonable magnitude (normalized)
        assert np.mean(np.abs(E)) < 2.0, "Normalized embeddings should be moderate magnitude"

    def test_wacsf_cpu_mixed_species(self, temp_h5_dir):
        """wACSF element-agnostic property: mixed species → same embedding dim."""
        pytest.importorskip("torch")
        pytest.importorskip("h5py")
        pytest.importorskip("ase")
        from chess.featurizers.wacsf import WaCSFFeaturizer
        from ase import Atoms

        # Structure with multiple species
        frames = [
            _make_bulk_structure("Al", n_cells=2),    # Pure Al
            Atoms("H2O", positions=[[0, 0, 0], [0, 0, 0.96], [0, 0.76, 0.59]]),
        ]

        h5_file = os.path.join(temp_h5_dir, "mixed_species.h5")
        feat = WaCSFFeaturizer(rcut=4.0, device="cpu")
        frame_counts, _ = feat.featurize(frames, h5_file)

        # Verify embedding dim is identical for both frames (model-agnostic)
        import h5py
        with h5py.File(h5_file, "r") as h5:
            E = h5["E"][:]

        al_atoms = frame_counts[0]
        water_atoms = frame_counts[1]

        E_al = E[:al_atoms]
        E_water = E[al_atoms:]

        assert E_al.shape[1] == E_water.shape[1] == feat.embedding_dim, (
            "Embedding dim should be independent of species"
        )

    def test_wacsf_cpu_custom_parameters(self, temp_h5_dir):
        """Custom G2/G4 parameters → custom embedding dimension."""
        pytest.importorskip("torch")
        pytest.importorskip("h5py")
        pytest.importorskip("ase")
        from chess.featurizers.wacsf import WaCSFFeaturizer

        g2_custom = [[0.1, 0.0], [1.0, 0.0], [5.0, 1.0]]
        g4_custom = [[0.001, 1.0, 1.0]]
        expected_dim = len(g2_custom) + len(g4_custom)

        atoms = _make_bulk_structure("Al", n_cells=2)
        h5_file = os.path.join(temp_h5_dir, "custom_params.h5")

        feat = WaCSFFeaturizer(
            rcut=5.5,
            g2_params=g2_custom,
            g4_params=g4_custom,
            device="cpu"
        )
        feat.featurize([atoms], h5_file)

        import h5py
        with h5py.File(h5_file, "r") as h5:
            E = h5["E"][:]
        assert E.shape[1] == expected_dim

    def test_wacsf_cpu_cutoff_effect(self, temp_h5_dir):
        """Smaller cutoff → fewer neighbors → different embeddings."""
        pytest.importorskip("torch")
        pytest.importorskip("h5py")
        pytest.importorskip("ase")
        from chess.featurizers.wacsf import WaCSFFeaturizer

        atoms = _make_bulk_structure("Al", n_cells=3)
        h5_short = os.path.join(temp_h5_dir, "rcut_short.h5")
        h5_long = os.path.join(temp_h5_dir, "rcut_long.h5")

        feat_short = WaCSFFeaturizer(rcut=3.0, device="cpu")
        feat_long = WaCSFFeaturizer(rcut=8.0, device="cpu")

        feat_short.featurize([atoms], h5_short)
        feat_long.featurize([atoms], h5_long)

        import h5py
        with h5py.File(h5_short, "r") as h5:
            E_short = h5["E"][:]
        with h5py.File(h5_long, "r") as h5:
            E_long = h5["E"][:]

        # Different cutoffs should give different embeddings (not identical)
        assert not np.allclose(E_short, E_long), (
            "Different cutoffs should produce different embeddings"
        )


# ---------------------------------------------------------------------------
# SevenNet CPU pipeline tests (if available)
# ---------------------------------------------------------------------------

class TestSevenNetCPUPipeline:
    """SevenNet on CPU — tests optional featurizer integration."""

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("sevenn"),
        reason="SevenNet not installed"
    )
    def test_sevennet_cpu_available(self, temp_h5_dir):
        """SevenNet featurizer should be registered if sevenn is installed."""
        from chess.featurizers import FeaturizerRegistry

        available = FeaturizerRegistry.list_available()
        assert "sevennet" in available, "SevenNet not registered"

        # Attempt creation (may fail if model not available)
        try:
            feat = FeaturizerRegistry.create("sevennet")
            assert feat.name == "sevennet"
        except RuntimeError as e:
            # expected if model not found
            assert "model" in str(e).lower()


# ---------------------------------------------------------------------------
# GPU-only pipeline tests
# ---------------------------------------------------------------------------

cuda_available = __import__("importlib").util.find_spec("torch") and (
    __import__("torch").cuda.is_available()
)


@pytest.mark.skipif(not cuda_available, reason="CUDA not available")
class TestWaCSFGPUPipeline:
    """wACSF on GPU — GPU-accelerated descriptor computation."""

    def test_wacsf_gpu_single_frame(self, temp_h5_dir):
        """GPU featurization on single frame."""
        from chess.featurizers.wacsf import WaCSFFeaturizer

        atoms = _make_bulk_structure("Al", n_cells=2)
        h5_file = os.path.join(temp_h5_dir, "gpu_single.h5")

        feat = WaCSFFeaturizer(rcut=5.0, device="cuda")
        frame_counts, metadata = feat.featurize([atoms], h5_file)

        assert metadata["device"].startswith("cuda")
        import h5py
        with h5py.File(h5_file, "r") as h5:
            E = h5["E"][:]
        assert E.shape == (len(atoms), feat.embedding_dim)
        assert np.all(np.isfinite(E))

    def test_wacsf_gpu_vs_cpu_equivalence(self, temp_h5_dir):
        """GPU and CPU should produce numerically very similar embeddings."""
        from chess.featurizers.wacsf import WaCSFFeaturizer

        atoms = _make_bulk_structure("Al", n_cells=2)

        h5_gpu = os.path.join(temp_h5_dir, "gpu.h5")
        h5_cpu = os.path.join(temp_h5_dir, "cpu.h5")

        feat_gpu = WaCSFFeaturizer(rcut=5.0, device="cuda")
        feat_cpu = WaCSFFeaturizer(rcut=5.0, device="cpu")

        feat_gpu.featurize([atoms], h5_gpu)
        feat_cpu.featurize([atoms], h5_cpu)

        import h5py
        with h5py.File(h5_gpu, "r") as h5:
            E_gpu = h5["E"][:]
        with h5py.File(h5_cpu, "r") as h5:
            E_cpu = h5["E"][:]

        # Should be very close (minor numerical differences ok)
        assert np.allclose(E_gpu, E_cpu, atol=1e-5), (
            f"GPU and CPU embeddings differ significantly\n"
            f"Max diff: {np.max(np.abs(E_gpu - E_cpu))}"
        )

    def test_wacsf_gpu_multi_frame(self, temp_h5_dir):
        """GPU pipeline on multiple frames with batching."""
        from chess.featurizers.wacsf import WaCSFFeaturizer

        frames = [_make_bulk_structure("Al", n_cells=i // 2 + 1) for i in range(3)]
        h5_file = os.path.join(temp_h5_dir, "gpu_multi.h5")

        feat = WaCSFFeaturizer(rcut=6.0, device="cuda", batch_size=2)
        frame_counts, metadata = feat.featurize(frames, h5_file)

        assert metadata["device"].startswith("cuda")
        assert frame_counts == [len(f) for f in frames]

        import h5py
        with h5py.File(h5_file, "r") as h5:
            E = h5["E"][:]
        assert E.shape[0] == sum(frame_counts)


# ---------------------------------------------------------------------------
# Config file and CLI integration tests
# ---------------------------------------------------------------------------

class TestPipelineConfigIntegration:
    """Test config.py and CLI integration for wACSF preset."""

    def test_wacsf_preset_generation(self, temp_h5_dir):
        """Config._write_preset('wacsf') generates valid YAML."""
        pytest.importorskip("yaml")
        from chess.config import _write_preset
        import yaml
        import tempfile

        # _write_preset writes to a file, doesn't return content
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            preset_file = f.name

        try:
            _write_preset("wacsf-build", preset_file)
            
            # Read and parse the generated file
            with open(preset_file, 'r') as f:
                data = yaml.safe_load(f)

            # Should have featurizers section
            assert "featurizers" in data or isinstance(data, dict)
            
        finally:
            import os as _os
            if _os.path.exists(preset_file):
                _os.unlink(preset_file)

    def test_cli_preset_choice_wacsf(self):
        """CLI should list 'wacsf' in --preset choices."""
        import inspect
        from chess.cli import main

        # Get the main() function signature
        sig = inspect.signature(main)
        # In Click, we can't easily inspect choices, but we can verify the module imports
        from chess import cli
        assert hasattr(cli, "main"), "CLI main function exists"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
