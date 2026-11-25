"""KME-RFF featurizer.

This is a build-time wrapper that first runs a base atomic featurizer
(SevenNet or wACSF) and then converts the cached atomic embeddings into
frame-level KME-RFF vectors stored in the same HDF5 cache.
"""

from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

from .base import Featurizer
from .registry import FeaturizerRegistry
from ..chess_utils import build_frame_kme


@FeaturizerRegistry.register("kme")
class KMEFeaturizer(Featurizer):
    """Frame-level KME-RFF featurizer built on top of an atomic featurizer."""

    def __init__(
        self,
        base_name: str = "sevennet",
        base_config: Optional[Dict[str, Any]] = None,
        rff_dim: int = 128,
        sigma_scale: float = 1.0,
        subsample_atoms: int = 100000,
        block_size: int = 20000,
        frame_chunk_size: int = 50000,
        seed: int = 0,
        compute_device: str = "auto",
    ) -> None:
        self.base_name = str(base_name).strip().lower()
        self.base_config = dict(base_config or {})
        self.rff_dim = int(rff_dim)
        self.sigma_scale = float(sigma_scale)
        self.subsample_atoms = int(subsample_atoms)
        self.block_size = int(block_size)
        self.frame_chunk_size = int(frame_chunk_size)
        self.seed = int(seed)
        self.compute_device = str(compute_device)

        if self.rff_dim <= 0:
            raise ValueError(f"rff_dim must be positive, got {rff_dim!r}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size!r}")
        if self.frame_chunk_size <= 0:
            raise ValueError(f"frame_chunk_size must be positive, got {frame_chunk_size!r}")
        if self.subsample_atoms <= 0:
            raise ValueError(f"subsample_atoms must be positive, got {subsample_atoms!r}")

        self._embedding_dim = self.rff_dim
        # Cached base featurizer populated by preload() and reused by
        # featurize_batch(). Holding this across chunks avoids reloading the
        # underlying SevenNet model on every KME chunk.
        self._base_featurizer: Optional[Featurizer] = None

        self._validate_dependencies()

    def _validate_dependencies(self) -> None:
        try:
            import h5py  # noqa: F401
            import numpy  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("KME requires numpy and h5py") from exc

    @property
    def name(self) -> str:
        return "kme"

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def supports_batch(self) -> bool:
        return True

    def supports_forces(self) -> bool:
        return True

    def _create_base_featurizer(self) -> Featurizer:
        return FeaturizerRegistry.create(self.base_name, **self.base_config)

    def featurize(
        self,
        frames: Any,
        h5_path: str,
    ) -> Tuple[List[int], Optional[Dict[str, Any]]]:
        """Run the base atomic featurizer and then build KME frame vectors."""
        base_featurizer = self._create_base_featurizer()
        frame_counts, metadata = base_featurizer.featurize(frames, h5_path=h5_path)

        with h5py.File(h5_path, "r") as h5:
            if "E" not in h5:
                raise RuntimeError(f"Missing atomic embedding dataset 'E' in {h5_path}")
            Z_atoms = np.asarray(h5["E"][:], dtype=np.float32)
            frame_counts_arr = np.asarray(h5["frame_counts"][:], dtype=np.int64)

        X_frame = build_frame_kme(
            Z_atoms,
            frame_counts_arr.tolist(),
            rff_dim=self.rff_dim,
            sigma_scale=self.sigma_scale,
            subsample_atoms=self.subsample_atoms,
            block_size=self.block_size,
            frame_chunk_size=self.frame_chunk_size,
            seed=self.seed,
            compute_device=self.compute_device,
        )

        with h5py.File(h5_path, "a") as h5:
            if "X_frame" in h5:
                del h5["X_frame"]
            h5.create_dataset("X_frame", data=np.asarray(X_frame, dtype=np.float32))
            h5.attrs["kme_rff_dim"] = int(self.rff_dim)
            h5.attrs["kme_sigma_scale"] = float(self.sigma_scale)
            h5.attrs["kme_subsample_atoms"] = int(self.subsample_atoms)
            h5.attrs["kme_block_size"] = int(self.block_size)
            h5.attrs["kme_frame_chunk_size"] = int(self.frame_chunk_size)
            h5.attrs["kme_seed"] = int(self.seed)
            h5.attrs["kme_base_featurizer"] = self.base_name
            h5.attrs["kme_compute_device"] = self.compute_device

        out_meta: Dict[str, Any] = {
            "source": "kme",
            "base_featurizer": base_featurizer.name,
            "embedding_dim": self.embedding_dim,
            "rff_dim": self.rff_dim,
            "sigma_scale": self.sigma_scale,
            "subsample_atoms": self.subsample_atoms,
            "block_size": self.block_size,
            "frame_chunk_size": self.frame_chunk_size,
            "seed": self.seed,
            "compute_device": self.compute_device,
            "frame_vector_dataset": "X_frame",
        }
        if isinstance(metadata, dict):
            out_meta["base_metadata"] = metadata
        return frame_counts, out_meta

    def preload(self) -> None:
        """Create and pre-load the underlying base featurizer once.

        For KME on top of SevenNet this avoids re-downloading / re-initializing
        the SevenNet model (~30s) on every ``featurize`` call -- critical for
        repeated inference workflows.
        """
        if self._base_featurizer is None:
            self._base_featurizer = self._create_base_featurizer()
        self._base_featurizer.preload()

    def featurize_batch(
        self,
        frames: Any,
        h5_path: str,
    ) -> Tuple[List[int], Optional[Dict[str, Any]]]:
        """Featurize a batch reusing the cached base featurizer.

        Mirrors :meth:`featurize` but calls the cached base featurizer's
        ``featurize_batch`` so its preloaded model is reused instead of
        reloaded.  Auto-preloads if not yet loaded.
        """
        if self._base_featurizer is None:
            self.preload()
        base_featurizer = self._base_featurizer
        frame_counts, metadata = base_featurizer.featurize_batch(
            frames, h5_path=h5_path
        )

        with h5py.File(h5_path, "r") as h5:
            if "E" not in h5:
                raise RuntimeError(f"Missing atomic embedding dataset 'E' in {h5_path}")
            Z_atoms = np.asarray(h5["E"][:], dtype=np.float32)
            frame_counts_arr = np.asarray(h5["frame_counts"][:], dtype=np.int64)

        X_frame = build_frame_kme(
            Z_atoms,
            frame_counts_arr.tolist(),
            rff_dim=self.rff_dim,
            sigma_scale=self.sigma_scale,
            subsample_atoms=self.subsample_atoms,
            block_size=self.block_size,
            frame_chunk_size=self.frame_chunk_size,
            seed=self.seed,
            compute_device=self.compute_device,
        )

        with h5py.File(h5_path, "a") as h5:
            if "X_frame" in h5:
                del h5["X_frame"]
            h5.create_dataset("X_frame", data=np.asarray(X_frame, dtype=np.float32))
            h5.attrs["kme_rff_dim"] = int(self.rff_dim)
            h5.attrs["kme_sigma_scale"] = float(self.sigma_scale)
            h5.attrs["kme_subsample_atoms"] = int(self.subsample_atoms)
            h5.attrs["kme_block_size"] = int(self.block_size)
            h5.attrs["kme_frame_chunk_size"] = int(self.frame_chunk_size)
            h5.attrs["kme_seed"] = int(self.seed)
            h5.attrs["kme_base_featurizer"] = self.base_name
            h5.attrs["kme_compute_device"] = self.compute_device

        out_meta: Dict[str, Any] = {
            "source": "kme",
            "base_featurizer": base_featurizer.name,
            "embedding_dim": self.embedding_dim,
            "rff_dim": self.rff_dim,
            "sigma_scale": self.sigma_scale,
            "subsample_atoms": self.subsample_atoms,
            "block_size": self.block_size,
            "frame_chunk_size": self.frame_chunk_size,
            "seed": self.seed,
            "compute_device": self.compute_device,
            "frame_vector_dataset": "X_frame",
        }
        if isinstance(metadata, dict):
            out_meta["base_metadata"] = metadata
        return frame_counts, out_meta

    def teardown(self) -> None:
        """Release the cached base featurizer and free GPU/CPU memory."""
        if self._base_featurizer is not None:
            try:
                self._base_featurizer.teardown()
            except Exception:
                pass
            try:
                del self._base_featurizer
            except Exception:
                pass
            self._base_featurizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_config_dict(self) -> Dict[str, Any]:
        return {
            **super().get_config_dict(),
            "base_name": self.base_name,
            "base_config": self.base_config,
            "rff_dim": self.rff_dim,
            "sigma_scale": self.sigma_scale,
            "subsample_atoms": self.subsample_atoms,
            "block_size": self.block_size,
            "frame_chunk_size": self.frame_chunk_size,
            "seed": self.seed,
            "compute_device": self.compute_device,
        }


__all__ = ["KMEFeaturizer"]
