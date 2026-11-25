"""
Configuration management: YAML loading, presets, and validation.
"""

import os
from typing import Dict, Any

from .core import info, abs_path


def parse_sample_moment(value: Any) -> tuple[int, bool]:
    """Parse ``sample.moment`` and its optional random baseline modifier."""
    if isinstance(value, str):
        tokens = value.strip().lower().split()
        if tokens == ["1", "random"]:
            return 1, True
        if len(tokens) == 1:
            try:
                return int(tokens[0]), False
            except ValueError as exc:
                raise ValueError(
                    "sample.moment must be 0 or 1 (use '1 random' for the random baseline), "
                    f"got {value!r}"
                ) from exc
        raise ValueError(
            "sample.moment must be 0 or 1 (use '1 random' for the random baseline), "
            f"got {value!r}"
        )
    try:
        return int(value), False
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "sample.moment must be 0 or 1 (use '1 random' for the random baseline), "
            f"got {value!r}"
        ) from exc


def _write_preset(kind: str, out_path: str) -> None:
    """
    Write preset YAML configuration.
    
    Args:
        kind: Preset name (sevennet-build, wacsf-build, kme-build, chess-sample,
            kme-sample)
        out_path: Output file path
    """
    key = str(kind).strip().lower()
    if key not in {
        "sevennet-build", "wacsf-build", "kme-build", "chess-sample", "kme-sample",
    }:
        raise ValueError(
            f"Unknown preset kind: {kind!r}. "
            "Valid: 'sevennet-build', 'wacsf-build', 'kme-build', 'chess-sample', "
            "'kme-sample'"
        )

    templates = {
        "sevennet-build": """# CHESS preset: build embeddings with SevenNet (mode=build).
# See CONFIGURATION_MANUAL.md for parameter semantics.

mode: build

paths:
    input: data/train.extxyz       # extxyz input trajectory
    cache: cache/all_embeddings.h5 # output HDF5 cache (E/frame_counts; F optional)
    report_dir: report             # logs/plots/json output directory

featurizer:
    name: sevennet                 # sevennet | wacsf | kme
    config:
        model: "7net-0"
        device: auto               # auto | cpu | cuda | cuda:0 | mps
        modality: null
        enable_cueq: false         # cuEquivariance backend
        enable_flash: false        # flashTP backend
        enable_oeq: false          # OpenEquivariance backend (experimental in SevenNet)
        cutoff: 6.0                # angstrom
        batch_size: 32
        multi_gpu: false           # DataParallel for embedding inference

misc:
    cache_dft_labels: false        # optional reference energy/force/stress cache
    result_json: result.json       # saved under paths.report_dir; null disables
""",
        "wacsf-build": """# CHESS preset: build embeddings with wACSF (mode=build).
# See CONFIGURATION_MANUAL.md for parameter semantics.

mode: build

paths:
    input: data/train.extxyz         # extxyz input trajectory
    cache: cache/wacsf_embeddings.h5 # output HDF5 cache (E/frame_counts; F optional)
    report_dir: report               # logs/plots/json output directory

featurizer:
    name: wacsf                      # sevennet | wacsf | kme
    config:
        rcut: 6.0                    # neighbor cutoff in angstrom
        g2_params:                   # radial [eta, Rs]
            - [0.01, 0.0]
            - [0.10, 0.0]
            - [0.50, 0.0]
            - [1.00, 0.0]
            - [2.50, 0.0]
            - [5.00, 0.0]
        g4_params:                   # angular [eta, zeta, lambda]
            - [0.001, 1.0, 1.0]
            - [0.001, 1.0, -1.0]
            - [0.001, 2.0, 1.0]
            - [0.001, 2.0, -1.0]
            - [0.010, 1.0, 1.0]
            - [0.010, 1.0, -1.0]
        device: auto                 # auto | cpu | cuda | cuda:0 | mps
        multi_gpu: false             # frame-sharded multi-GPU on CUDA
        batch_size: 64

misc:
    cache_dft_labels: false        # optional reference energy/force/stress cache
    result_json: result.json         # saved under paths.report_dir; null disables
""",
        "kme-build": """# CHESS preset: build KME-RFF frame vectors (mode=build).
# See CONFIGURATION_MANUAL.md for parameter semantics.

mode: build

paths:
    input: ./YOUR_DATASET.extxyz    # extxyz input trajectory
    cache: cache/YOUR_DATASET.h5    # output HDF5 cache (also stores X_frame)
    report_dir: report              # logs/plots/json output directory

featurizer:
    name: kme                       # kme wrapper around a base atomic featurizer
    config:
        base_name: sevennet         # sevennet | wacsf
        base_config:
            model: "7net-0"
            device: "auto"
            modality: null
            enable_cueq: false
            enable_flash: true
            enable_oeq: false
            cutoff: 6.0
            batch_size: 1024
            multi_gpu: false
        rff_dim: 128                # random Fourier feature dimension
        sigma_scale: 1.0            # kernel bandwidth scaling
        subsample_atoms: 100000     # atoms for fitting KME statistics
        block_size: 200000          # KME transform block size
        frame_chunk_size: 50000     # frames per cache write chunk
        compute_device: auto        # auto | cpu | cuda[:N] | mps; RFF/pooling only
        seed: 42

misc:
    cache_dft_labels: false        # optional reference energy/force/stress cache
    result_json: result.json       # saved under paths.report_dir; null disables
""",
        "chess-sample": """# CHESS preset: sample frames from cache (mode=sample).
# paths.cache must match the cache produced by your build config.
# See CONFIGURATION_MANUAL.md for parameter semantics.

mode: sample

paths:
    cache: cache/embeddings.h5     # HDF5 cache produced by build mode
    report_dir: report             # reports/plots/json output directory
    # input: data/train.extxyz     # optional: required only for selected/remaining .extxyz export
    # output: selected.extxyz      # optional: base output path for selected structures

# Optional sample-compute controls. No featurizer inference is run here.
featurizer:
    config:
        # true: frame-sharded BoE assignment/histograms and FPS on all visible CUDA GPUs
        multi_gpu: false

sample:
    metric: fisherrao              # fisherrao | hellinger | kme
    selector: fps                  # fps only
    k_boe: 64                      # [fisherrao | hellinger] BoE codebook centroids
    block_size: 200000             # distance-compute block size
    radius_stop: 0.05              # [fps] explicit radius_stop; required, no auto-estimation
    # k_select: all                # target frame count; numeric value overrides radius_stop
    boe_batch_size: 50000          # [fisherrao | hellinger] MiniBatchKMeans fit batch
    assign_batch: 200000           # [fisherrao | hellinger] atom assignment batch size
    boe_compute_device: auto       # auto/cuda permits frame-sharded multi-GPU BoE computation
    soft_chess: false              # true enables Gaussian top-m soft assignment
    soft_keep_mass: 0.99           # retain this cumulative probability mass per atom
    soft_target_leakage: 0.05      # target mean non-nearest mass used to fit sigma
    soft_top_m: 16                 # nearest codewords participating in each softmax
    soft_subsample_atoms: 100000   # deterministic atom subsample used to fit sigma
    soft_bisect_tol: 0.001         # leakage tolerance for sigma bisection
    seed: 42
    n_folds: 1                     # sampling folds; >1 reports mean±std
    moment: 0                      # 0=Hard CHESS; 1=moment refinement; "1 random" adds baseline
    epsilon_R: 0.0                 # complete-linkage threshold used only when moment=1

misc:
    plot_graphs: true
    result_json: result.json       # saved under paths.report_dir; null disables
""",
        "kme-sample": """# CHESS preset: sample frames by exact L2 FPS over cached X_frame (mode=sample).
# paths.cache must contain X_frame from a kme-build run.
# See CONFIGURATION_MANUAL.md for parameter semantics.

mode: sample

paths:
    input: ./YOUR_DATASET.extxyz    # optional; required only for selected/remaining .extxyz export
    cache: cache/YOUR_DATASET.h5    # HDF5 cache from kme-build (must contain X_frame)
    report_dir: report              # reports/plots/json output directory

sample:
    metric: kme                     # fisherrao | hellinger | kme
    selector: fps                   # fps only
    block_size: 200000              # distance-compute block size
    radius_stop: 0.001              # [fps] explicit radius_stop; required, no auto-estimation
    # k_select: all                 # target frame count; numeric value overrides radius_stop
    seed: 42
    n_folds: 1                      # sampling folds; >1 reports mean±std
misc:
    plot_graphs: true
    save_dat_files: true            # companion text files (selected_indices/kcenter_radius)
    result_json: result.json        # saved under paths.report_dir; null disables
""",
    }

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(templates[key].rstrip() + "\n")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML required: pip install pyyaml")
    
    config_path = abs_path(config_path)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    if cfg is None:
        raise ValueError(f"Empty or invalid YAML: {config_path}")

    validate_mode_config(cfg)

    info(f"Config loaded: {config_path}")
    return cfg


_BUILD_REMOVED_PATH_KEYS = ("out_indices", "out_extxyz", "out_extxyz_remaining")
_BUILD_REMOVED_MISC_KEYS = ("seed", "plot_graphs", "save_dat_files")
_SAMPLE_MISC_KEYS = {
    "seed",
    "plot_graphs",
    "plot_dpi",
    "save_dat_files",
    "io_chunk_size",
    "result_json",
}
_SAMPLE_TOP_LEVEL_KEYS = {"mode", "paths", "sample", "featurizer", "misc"}
_SAMPLE_PATH_KEYS = {"input", "output", "cache", "report_dir"}
_SAMPLE_FEATURIZER_KEYS = {"config"}
_SAMPLE_COMPUTE_KEYS = {"device", "multi_gpu"}
_SAMPLE_KEYS = {
    "metric",
    "selector",
    "k_select",
    "k_boe",
    "block_size",
    "radius_stop",
    "boe_batch_size",
    "assign_batch",
    "boe_compute_device",
    "soft_chess",
    "soft_keep_mass",
    "soft_target_leakage",
    "soft_top_m",
    "soft_subsample_atoms",
    "soft_bisect_tol",
    "seed",
    "n_folds",
    "moment",
    "epsilon_R",
}


def validate_build_config_keys(cfg: Dict[str, Any]) -> None:
    """Reject build-stage keys that were historically accepted but ignored."""
    paths = cfg.get("paths", {})
    misc = cfg.get("misc", {})

    if isinstance(paths, dict):
        removed_paths = [f"paths.{key}" for key in _BUILD_REMOVED_PATH_KEYS if key in paths]
    else:
        removed_paths = []
    if isinstance(misc, dict):
        removed_misc = [f"misc.{key}" for key in _BUILD_REMOVED_MISC_KEYS if key in misc]
        if not isinstance(misc.get("cache_dft_labels", False), bool):
            raise ValueError("misc.cache_dft_labels must be true or false")
    else:
        removed_misc = []

    removed = removed_paths + removed_misc
    if removed:
        raise ValueError(
            "mode=build no longer accepts unused legacy keys: "
            f"{', '.join(removed)}. Remove them from the build configuration. "
            "Build uses misc.result_json only; use sample-stage settings for selection, plots, "
            "and DAT exports."
        )


def validate_sample_config_keys(cfg: Dict[str, Any]) -> None:
    """Reject unsupported sample-stage sections, paths, and miscellaneous settings."""
    unknown_top = sorted(set(cfg) - _SAMPLE_TOP_LEVEL_KEYS)
    if unknown_top:
        raise ValueError(
            "Unsupported mode=sample top-level configuration key(s): "
            + ", ".join(unknown_top)
        )
    paths = cfg.get("paths", {})
    if not isinstance(paths, dict):
        raise ValueError("'paths' section must be a mapping/dictionary")
    unknown_paths = sorted(set(paths) - _SAMPLE_PATH_KEYS)
    if unknown_paths:
        raise ValueError(
            "Unsupported mode=sample path key(s): "
            + ", ".join(f"paths.{key}" for key in unknown_paths)
        )
    sample_cfg = cfg.get("sample", {})
    if sample_cfg is not None and not isinstance(sample_cfg, dict):
        raise ValueError("'sample' section must be a mapping/dictionary")
    unknown_sample = sorted(set(sample_cfg or {}) - _SAMPLE_KEYS)
    if unknown_sample:
        raise ValueError(
            "Unsupported mode=sample key(s): "
            + ", ".join(f"sample.{key}" for key in unknown_sample)
        )
    featurizer_cfg = cfg.get("featurizer", {})
    if not isinstance(featurizer_cfg, dict):
        raise ValueError("'featurizer' section must be a mapping/dictionary")
    unknown_featurizer = sorted(set(featurizer_cfg) - _SAMPLE_FEATURIZER_KEYS)
    if unknown_featurizer:
        raise ValueError(
            "Unsupported mode=sample featurizer key(s): "
            + ", ".join(f"featurizer.{key}" for key in unknown_featurizer)
        )
    compute_cfg = featurizer_cfg.get("config", {})
    if not isinstance(compute_cfg, dict):
        raise ValueError("'featurizer.config' section must be a mapping/dictionary")
    unknown_compute = sorted(set(compute_cfg) - _SAMPLE_COMPUTE_KEYS)
    if unknown_compute:
        raise ValueError(
            "Unsupported mode=sample compute key(s): "
            + ", ".join(f"featurizer.config.{key}" for key in unknown_compute)
        )
    misc = cfg.get("misc", {})
    if not isinstance(misc, dict):
        raise ValueError("'misc' section must be a mapping/dictionary")
    unknown = sorted(set(misc) - _SAMPLE_MISC_KEYS)
    if unknown:
        qualified = ", ".join(f"misc.{key}" for key in unknown)
        raise ValueError(f"Unsupported mode=sample configuration key(s): {qualified}")


def validate_mode_config(cfg: Dict[str, Any]) -> None:
    """Validate required fields by run mode and provide actionable messages."""
    mode = str(cfg.get("mode", "build")).strip().lower()
    paths = cfg.get("paths", {})

    if not isinstance(paths, dict):
        raise ValueError("'paths' section must be a mapping/dictionary")

    if mode == "build":
        validate_build_config_keys(cfg)
        input_path = paths.get("input")
        if not input_path:
            raise ValueError(
                "mode=build requires paths.input (structure file path). "
                "Supported formats: extxyz, json, jsonl, and any ASE-readable format. "
                "Example: paths.input: data/train.extxyz"
            )

        feat_cfg = cfg.get("featurizer", {})
        if not feat_cfg:
            raise ValueError(
                "mode=build requires featurizer section with featurizer.name. "
                "Use one of: sevennet, wacsf, kme"
            )

        feat_name = str(feat_cfg.get("name", "")).strip().lower()
        if not feat_name:
            raise ValueError(
                "mode=build requires featurizer.name. "
                "Use one of: sevennet, wacsf, kme"
            )

    elif mode == "sample":
        validate_sample_config_keys(cfg)
        sample_cfg = cfg.get("sample")
        if sample_cfg is None:
            raise ValueError(
                "mode=sample requires 'sample' section; the legacy 'chess' section is no longer supported. "
                "Generate a template with: python -m chesskit --preset chess-sample > config_sample.yaml"
            )
        elif not isinstance(sample_cfg, dict):
            raise ValueError("'sample' section must be a mapping/dictionary")

        if not paths.get("cache"):
            raise ValueError(
                "mode=sample requires paths.cache (HDF5 cache from build stage). "
                "Example: paths.cache: cache/all_embeddings.h5"
            )

        metric_raw = str(sample_cfg.get("metric", "fisherrao")).strip().lower()
        if metric_raw not in {"fisherrao", "hellinger", "kme"}:
            raise ValueError(
                f"sample.metric={metric_raw!r} is not supported. "
                "Valid canonical values: 'fisherrao', 'hellinger', 'kme' (all FPS only)."
            )
        metric = metric_raw

        moment, _random_refinement = parse_sample_moment(sample_cfg.get("moment", 0))
        epsilon_R = float(sample_cfg.get("epsilon_R", 0.0))
        if moment not in {0, 1}:
            raise ValueError(
                "sample.moment must be 0 or 1 (use '1 random' for the random baseline), "
                f"got {sample_cfg.get('moment')!r}"
            )
        if epsilon_R < 0.0:
            raise ValueError(f"sample.epsilon_R must be non-negative, got {epsilon_R!r}")
        if moment == 1 and (metric != "fisherrao" or bool(sample_cfg.get("soft_chess", False))):
            raise ValueError(
                "sample.moment=1 is supported only for Hard CHESS: "
                "sample.metric='fisherrao' with sample.soft_chess=false."
            )

        selector_raw = str(sample_cfg.get("selector", "fps")).strip().lower()
        if selector_raw == "fps":
            selector = "fps"
        else:
            raise ValueError(
                f"sample.selector={selector_raw!r} is not supported. "
                "Valid values: 'fps'."
            )

        # Strict selector x metric compatibility matrix.
        _allowed = {
            ("fisherrao", "fps"),
            ("hellinger", "fps"),
            ("kme", "fps"),
        }
        if (metric, selector) not in _allowed:
            raise ValueError(
                f"sample.selector={selector_raw!r} is not supported for sample.metric={metric_raw!r}. " +
                "Allowed combinations: fisherrao+fps, hellinger+fps, kme+fps."
            )

        if "featurizer" in cfg:
            info(
                "Note: mode=sample does not run the featurizer; only "
                "featurizer.config device and multi_gpu compute controls are used"
            )
    else:
        raise ValueError(
            f"Invalid mode={mode!r}. Valid modes are 'build' and 'sample'."
        )


def validate_gpu_config(cfg: Dict[str, Any]) -> None:
    """
    Validate GPU-related configuration settings.
    
    Checks whether requested automatic multi-GPU execution is available.
    Logs warnings if requested GPUs are not available.
    
    Args:
        cfg: Configuration dictionary (typically from load_config)
        
    Example:
        >>> cfg = load_config("config.yaml")
        >>> validate_gpu_config(cfg)
    """
    from .core import get_available_gpus
    
    # Canonical GPU config location.
    gpu_cfg = None
    feat_cfg = cfg.get("featurizer", {}).get("config", {})
    if feat_cfg.get("multi_gpu"):
        gpu_cfg = feat_cfg

    if gpu_cfg is None:
        # No GPU config specified, nothing to validate
        return
    
    multi_gpu = gpu_cfg.get("multi_gpu", False)
    if not multi_gpu:
        # Single GPU mode, no validation needed
        return
    
    # Multi-GPU mode requested
    available = get_available_gpus()
    
    if not available:
        info(
            "[config] Warning: multi_gpu=true but no GPUs available. "
            "Will fall back to CPU."
        )
        return
    
    info(f"[config] Multi-GPU mode: automatically using all {len(available)} visible GPUs {available}")


def write_preset(kind: str) -> None:
    """
    Write preset YAML to stdout.
    
    Args:
            kind: "sevennet-build", "wacsf-build", "kme-build", "chess-sample",
                "kme-sample"
    """
    try:
        import tempfile
        import sys
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        _write_preset(kind, temp_path)
        
        with open(temp_path, 'r') as f:
            sys.stdout.write(f.read())
        
        os.unlink(temp_path)
    except Exception as e:
        raise RuntimeError(f"Failed to write preset: {e}")


__all__ = [
    "load_config",
    "validate_mode_config",
    "validate_build_config_keys",
    "validate_sample_config_keys",
    "validate_gpu_config",
    "write_preset",
]
