"""
Abstract base class and registry for featurizers.

This module provides the plugin system for atomic feature extractors.
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Tuple, Dict, Any


class Featurizer(ABC):
    """
    Abstract base class for all atomic feature extractors.
    
    A Featurizer converts atomic structures (frames) into numerical embeddings
    suitable for downstream selection algorithms.
    
    Subclasses must implement:
    - name: Unique identifier (e.g., "sevennet", "wacsf")
    - embedding_dim: Output feature vector dimension
    - featurize(): Write embeddings to HDF5 and return frame counts and metadata
    - supports_batch(): Whether batch processing is supported
    - supports_forces(): Whether reference forces are available
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """
        Featurizer name/identifier.
        
        Returns:
            Unique name (used in config, registry keys)
            
        Example:
            return "sevennet"
        """
        pass
    
    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """
        Dimension of output per-atom embeddings.
        
        Returns:
            Integer dimension (e.g., 64 for SevenNet)
        """
        pass
    
    @abstractmethod
    def featurize(
        self,
        frames: Any,
        h5_path: str,
    ) -> Tuple[List[int], Optional[Dict[str, Any]]]:
        """
        Stream atomic features from structures directly to an HDF5 file.

        Args:
            frames: Input frames (ASE Atoms list, file path, or custom format)
            h5_path: Destination HDF5 file path. The implementation must write:
                - "E": float32 (N_atoms, embedding_dim) — per-atom embeddings
                - "F": float32 (N_atoms, 3) — per-atom reference forces (optional in final build cache)
                - "frame_counts": int64 (N_frames,) — atoms per frame

        Returns:
            Tuple of:
            - frame_counts (List[int]): Atom counts for each frame
            - metadata (Dict): Source, device, cutoff, modality, etc.

        Raises:
            RuntimeError: If featurization fails
        """
        pass
    
    @abstractmethod
    def supports_batch(self) -> bool:
        """
        Check if batch processing is supported.

        Returns:
            True if multiple frames can be processed at once
        """
        pass

    @abstractmethod
    def supports_forces(self) -> bool:
        """
        Check if force computation is supported.

        Returns:
            True if per-atom reference forces are available
        """
        pass

    def preload(self) -> None:
        """Pre-load any expensive state (e.g., ML model weights) into memory
        so that subsequent :meth:`featurize_batch` calls can reuse it.

        Default implementation is a no-op so existing featurizers do not need
        to override this.  Featurizers backed by a heavy model should override
        :meth:`preload`, :meth:`featurize_batch`, and :meth:`teardown` together
        so callers can amortize model load cost across many chunks.

        Pairing contract:
            ``preload()`` is called once before a sequence of
            ``featurize_batch()`` calls; ``teardown()`` is called once at the
            end of the sequence.  ``featurize_batch()`` between preload and
            teardown must NOT reload the model.
        """
        return None

    def featurize_batch(
        self,
        frames: Any,
        h5_path: str,
    ) -> Tuple[List[int], Optional[Dict[str, Any]]]:
        """Featurize a batch of frames reusing any state loaded by
        :meth:`preload`.

        Default implementation simply delegates to :meth:`featurize` so
        existing featurizers do not need to override this.  Featurizers with a
        preload hook should override this to skip the model-load step on each
        call.

        Args:
            frames: Input frames (same type accepted by :meth:`featurize`).
            h5_path: Destination HDF5 file path.

        Returns:
            Same return shape as :meth:`featurize`.
        """
        return self.featurize(frames, h5_path)

    def teardown(self) -> None:
        """Release any state loaded by :meth:`preload`.

        Default implementation is a no-op.  Pairing contract: ``teardown()``
        must be called exactly once after a sequence of
        ``featurize_batch()`` calls to free GPU/CPU resources deterministically.
        """
        return None

    def get_config_dict(self) -> Dict[str, Any]:
        """
        Get configuration as dictionary for serialization.
        
        Returns:
            Dictionary with name, embedding_dim, and other metadata
        """
        return {
            "name": self.name,
            "embedding_dim": self.embedding_dim,
        }


__all__ = ["Featurizer"]
