# Pipeline Guide

This guide describes the current pipeline behavior implemented in the codebase.

Scope:
- build mode
- sample mode
- SevenNet and wACSF featurizer usage
- cache flow between stages
- supported configuration keys and current limitations

## Pipeline Overview

The package uses a two-stage workflow.

### Stage 1: Build

Purpose:
- Read structures from `paths.input`
- Run one featurizer: `sevennet` or `wacsf`
- Write per-atom embeddings to HDF5 cache at `paths.cache`

Output HDF5 datasets:
- `E`: per-atom embeddings
- `F`: per-atom forces or zeros
- `frame_counts`: atoms per frame
- HDF5 attribute `meta`: serialized metadata about featurizer/device

Current implementation entry point:
- [src/chess/pipelines/build.py](src/chess/pipelines/build.py)

### Stage 2: Sample

Purpose:
- Read HDF5 cache from `paths.cache`
- Build BoE histograms from embeddings
- Run CHESS selection
- Save plots into `paths.report_dir`

Important:
- sample mode does not rerun featurization
- sample mode is cache-only
- `paths.cache` must match the exact file written during build

Current implementation entry point:
- [src/chess/pipelines/sample.py](src/chess/pipelines/sample.py)

## Execution Model

CLI examples:

```bash
python -m chess --preset sevennet-build > config_build_sevennet.yaml
python -m chess --preset wacsf-build > config_build_wacsf.yaml
python -m chess --preset chess-sample > config_sample.yaml

python -m chess --config config_build_wacsf.yaml --mode build
python -m chess --config config_sample.yaml --mode sample
```

Python API examples:

```python
from chess.config import load_config
from chess.pipelines import build, sample

build_cfg = load_config("config_build_wacsf.yaml")
sample_cfg = load_config("config_sample.yaml")

build_result = build(build_cfg)
sample_result = sample(sample_cfg)
```

## Build Mode Details

Build mode reads:
- `mode`
- `paths.input`
- `paths.cache`
- `featurizer.name`
- `featurizer.config.*`

### Featurizer Choice

#### SevenNet

Use when:
- you want GNN-based learned atomic embeddings
- you have SevenNet dependencies installed

Config shape:

```yaml
mode: build
paths:
  input: data/train.extxyz
  cache: cache/all_embeddings.h5
featurizer:
  name: sevennet
  config:
    model: "7net-0"
    device: auto
    cutoff: 6.0
    modality: null
    enable_cueq: false
    enable_flash: false
    enable_oeq: false
    multi_gpu: false
    gpu_ids: null
    batch_size: 32
```

Note:
- `enable_cueq` and `enable_flash` are supported by sevenn 0.12.1 calculator.
- `enable_oeq` is version-dependent and may be ignored on sevenn 0.12.1.

Implementation:
- [src/chess/featurizers/sevennet.py](src/chess/featurizers/sevennet.py)

#### wACSF

Use when:
- you want model-agnostic descriptors
- you want species-independent fixed descriptor dimension
- you want PyTorch-based descriptor generation without SevenNet weights

Config shape:

```yaml
mode: build
paths:
  input: data/train.extxyz
  cache: cache/wacsf_embeddings.h5
featurizer:
  name: wacsf
  config:
    rcut: 6.0
    g2_params:
      - [0.01, 0.0]
      - [0.10, 0.0]
    g4_params:
      - [0.001, 1.0, 1.0]
    device: auto
    batch_size: 64
```

Implementation:
- [src/chess/featurizers/wacsf.py](src/chess/featurizers/wacsf.py)
- [src/chess/featurizers/_wacsf_torch_impl.py](src/chess/featurizers/_wacsf_torch_impl.py)

## Sample Mode Details

Sample mode reads:
- `mode`
- `paths.cache`
- `paths.report_dir`
- `chess.*`
- optionally GPU settings from `featurizer.config`

### Current CHESS Path

The current sample implementation supports:
- BoE codebook fitting
- histogram construction
- Fisher-Rao auto-radius estimation
- Fisher-Rao k-center selection

If `chess.metric` is provided:
- `fisherrao`, `fisher-rao`, `fr` are accepted
- any other value raises a clear validation error

### Sample Config Shape

```yaml
mode: sample
paths:
  cache: cache/embeddings.h5
  report_dir: report
chess:
  metric: fisherrao
  k_select: 128
  k_boe: 64
  norm: raw
  boe_batch_size: 50000
  assign_batch: 200000
  fr_eps: 1.0e-12
  sample_frames: 4096
  batch_ref: 1024
  block_size: 200000
  radius_stop: -1.0
  improve_patience: 10
  seed: 42
```

### Isotropy Defect Analysis

When `misc.isotropy.enabled: true`, the sample pipeline runs an additional post-selection analysis:

1. For each selected frame, find its Fisher–Rao `n_neighbors` nearest neighbors inside the CHESS or Random subsample
2. Build Fisher–Rao RNC/log-map vectors `ξ_ij = log_{x_i}(x_j)` so that both angular and radial magnitude are retained
3. Compute the geometry-only local RNC covariance
4. Derive isotropy defect, effective rank, `D_0.90`, `D_0.95`, and cumulative explained variance, then compare CHESS vs random mean ± std over `n_folds`

Output files (in `report_dir`):
- `isotropy_geometry_cumulative_variance.dat`: geometry-only cumulative explained variance data
- `isotropy_geometry_cumulative_variance_random_01.png`, `..._02.png`, ...: CHESS vs each random baseline fold
- `result.json` (or configured name): key run inputs/outputs snapshot

Relevant config:

```yaml
misc:
  result_json: result.json
  isotropy:
    enabled: true
    n_neighbors: 16
    n_folds: 5
    search_mode: exact  # FAISS exact | approx
    faiss_nlist: 512    # used when search_mode: approx
    faiss_nprobe: 32    # used when search_mode: approx
    max_samples: 2000   # or "full" to use the full selected/random subset
    seed: 42
```

Backend behavior:
- `search_mode: exact` uses FAISS exact (`IndexFlatIP`) FR neighbor search.
- `search_mode: approx` uses FAISS IVF approximate search with `faiss_nlist/faiss_nprobe`.
- Random baseline folds can also be spread across multiple GPUs when `multi_gpu: true` is enabled.

Implementation:
- [src/chess/metrics/isotropy.py](src/chess/metrics/isotropy.py)
- [src/chess/plotting/plots.py](src/chess/plotting/plots.py)

### Special Behaviors

#### `k_select: all`

The current implementation supports:

```yaml
chess:
  k_select: all
```

This expands to all available frames in the current cache.

#### `radius_stop`

Behavior:
- `radius_stop <= 0`: compute auto radius from nearest-neighbor Fisher-Rao distance
- `radius_stop > 0`: use the provided radius directly

#### `improve_patience`

Passed through to the Fisher-Rao k-center selection routine.

## GPU Behavior

### Build Stage

Build stage GPU behavior depends on featurizer.

SevenNet:
- `device`
- `multi_gpu`
- `gpu_ids`

wACSF:
- `device`

### Sample Stage

Sample stage does not run featurization, but may still use GPU acceleration in Fisher-Rao computations.

Sample stage reads GPU settings from:
- `featurizer.config.multi_gpu`
- `featurizer.config.gpu_ids`

These GPU settings also accelerate isotropy defect computations. Exact Fisher–Rao k-NN now prefers `cuML` automatically when available; otherwise torch-based batched search and GPU post-processing are used. With multiple GPUs, random isotropy folds are distributed across devices when possible.

## Cache Contract

Build must produce an HDF5 cache with:
- `E`
- `F`
- `frame_counts`

Sample expects exactly that cache shape.

Examples:
- SevenNet build default cache: `cache/all_embeddings.h5`
- wACSF build default cache: `cache/wacsf_embeddings.h5`

Your sample config must point to whichever one you actually built.

## Common Mismatches

### 1. Build/sample cache path mismatch

Wrong:
- build writes `cache/wacsf_embeddings.h5`
- sample reads `cache/all_embeddings.h5`

### 2. Expecting sample to rerun featurization

Current behavior:
- it never reruns SevenNet or wACSF
- it only reads `paths.cache`

### 3. Using outdated config names

Prefer these canonical names:
- `k_boe` instead of `codebook`
- `norm` instead of `boe_norm`

### 4. Assuming all documented algorithms are currently wired to CLI

Current runtime path is narrower than older architecture documents:
- build: SevenNet or wACSF
- sample: CHESS Fisher-Rao

## Where To Look Next

- [CONFIGURATION_MANUAL.md](CONFIGURATION_MANUAL.md): full config key reference
- [README.md](README.md): quick start
- [WORKFLOW_EXAMPLE.md](WORKFLOW_EXAMPLE.md): end-to-end examples
- [src/chess/pipelines/build.py](src/chess/pipelines/build.py): build implementation
- [src/chess/pipelines/sample.py](src/chess/pipelines/sample.py): sample implementation
