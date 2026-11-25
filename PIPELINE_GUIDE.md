# Pipeline Guide

This guide describes the current pipeline behavior implemented in the codebase.

Scope:
- build mode
- sample mode
- SevenNet, wACSF, and KME featurizer usage
- cache flow between stages
- supported configuration keys and current limitations

## Pipeline Overview

The package uses a two-stage workflow.

### Stage 1: Build

Purpose:
- Read structures from `paths.input`
- Run one featurizer: `sevennet`, `wacsf`, or build-stage `kme`
- Write per-atom embeddings to HDF5 cache at `paths.cache`

Output HDF5 datasets:
- `E`: per-atom embeddings
- `frame_counts`: atoms per frame
- `X_frame`: frame-level KME vectors when `featurizer.name: kme`
- HDF5 attribute `meta`: serialized metadata about featurizer/device

With `misc.cache_dft_labels: true`, build also retains `F`, `energy_per_atom`,
`dft_energy`, `dft_forces`, and `dft_stress`. The default is `false`.

Current implementation entry point:
- [src/chess/pipelines/build.py](src/chess/pipelines/build.py)

### Stage 2: Sample

Purpose:
- Read HDF5 cache from `paths.cache`
- Build BoE histograms from embeddings for Fisher-Rao or Hellinger sampling
- Or read cached `X_frame` for KME FPS sampling
- Run selection and optionally refine non-singleton Hard-CHESS fibers with first residual moments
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
python -m chesskit --preset sevennet-build > config_build_sevennet.yaml
python -m chesskit --preset wacsf-build > config_build_wacsf.yaml
python -m chesskit --preset kme-build > config_build_kme.yaml
python -m chesskit --preset chess-sample > config_sample.yaml
python -m chesskit --preset kme-sample > config_sample_kme.yaml

python -m chesskit --config config_build_wacsf.yaml --mode build
python -m chesskit --config config_sample.yaml --mode sample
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
    batch_size: 32
```

Note:
- CHESSKIT targets `sevenn>=0.13.0` for SevenNet integration.
- `enable_cueq`, `enable_flash`, and `enable_oeq` are mutually exclusive accelerator requests.
- OpenEquivariance (`enable_oeq`) is supported by SevenNet 0.13, but SevenNet documents it as experimental.
- For higher-accuracy pretrained inference, use `model: "7net-omni"` with `modality: mpa`; the default examples keep `7net-0` for backward-compatible cache behavior.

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

#### KME

Use when:
- you want frame-level kernel mean embeddings built once during cache generation
- you want sample-stage exact L2 FPS without recomputing atomic features

Config shape:

```yaml
mode: build
paths:
  input: data/train.extxyz
  cache: cache/kme_embeddings.h5
featurizer:
  name: kme
  config:
    base_name: sevennet
    base_config:
      model: "7net-0"
      device: auto
    rff_dim: 128
    sigma_scale: 1.0
    subsample_atoms: 100000
    block_size: 200000
    frame_chunk_size: 50000
    seed: 42
```

Implementation:
- [src/chess/featurizers/kme.py](src/chess/featurizers/kme.py)

## Sample Mode Details

Sample mode reads:
- `mode`
- `paths.cache`
- `paths.report_dir`
- `sample.*`
- optionally GPU settings from `featurizer.config`

### Current CHESS Path

The current sample implementation supports:
- BoE codebook fitting and histogram construction for Fisher-Rao
- Fisher-Rao or Hellinger FPS selection
- exact L2 FPS over cached `X_frame` for KME
- optional `moment: 1` first-residual-moment refinement for Hard CHESS

Canonical `sample.metric` values are `fisherrao`, `hellinger`, and `kme`; aliases are rejected.

### Sample Config Shape

```yaml
mode: sample
paths:
  cache: cache/embeddings.h5
  report_dir: report
sample:
  metric: fisherrao
  selector: fps
  k_select: 128
  k_boe: 64
  boe_batch_size: 50000
  assign_batch: 200000
  block_size: 200000
  radius_stop: 0.05
  moment: 0
  epsilon_R: 0.0
  seed: 42
```

`moment: 0` is the default Hard-CHESS result. `moment: 1` requires
`metric: fisherrao` and `soft_chess: false`; it refines every non-singleton
Hard-CHESS Voronoi fiber by complete-linkage over first residual moments.
`epsilon_R` is the cluster-diameter threshold. Second moments are unsupported.

### Special Behaviors

#### `k_select: all`

The current implementation supports:

```yaml
sample:
  k_select: all
```

With `k_select: all`, `radius_stop` is the FPS stopping criterion.

This expands to all available frames in the current cache.

#### `radius_stop`

Priority: an **explicit numeric `k_select` always wins**; `radius_stop` is only honoured when `k_select` is omitted (`all`).

Behavior by selector:
- `fps`: with `k_select='all'` + finite `radius_stop`, terminates when the greedy radius drops below `radius_stop`. Numeric `k_select` overrides.
- Default: `0.0` (no early stop; selection runs to `K_select`)

## GPU Behavior

### Build Stage

Build stage GPU behavior depends on featurizer.

SevenNet:
- `device`
- `multi_gpu`

wACSF:
- `device`

### Sample Stage

Sample stage does not run featurization, but may still use GPU acceleration for BoE assignment and FPS distance calculations.

Sample stage reads GPU settings from:
- `featurizer.config.multi_gpu`

These GPU settings accelerate Fisher–Rao, Hellinger, and KME FPS where supported. `sample.boe_compute_device` independently controls hard/soft BoE assignment.

## Cache Contract

Build must produce an HDF5 cache with:
- `E`
- `frame_counts`

KME build additionally writes:
- `X_frame`

Fisher–Rao and Hellinger sampling read `E` and `frame_counts`. KME sampling reads only `X_frame`. Reference energy, force, and stress datasets are optional and are not read by sample mode.

Examples:
- SevenNet build default cache: `cache/all_embeddings.h5`
- wACSF build default cache: `cache/wacsf_embeddings.h5`
- KME build default cache: `cache/kme_embeddings.h5`

Your sample config must point to whichever one you actually built.

## Common Mismatches

### 1. Build/sample cache path mismatch

Wrong:
- build writes `cache/wacsf_embeddings.h5`
- sample reads `cache/all_embeddings.h5`

### 2. Expecting sample to rerun featurization

Current behavior:
- it never reruns SevenNet, wACSF, or KME build logic
- it only reads `paths.cache`

### 3. Using outdated config names

Prefer these canonical names:
- `k_boe` instead of `codebook`

### 4. Assuming all documented algorithms are currently wired to CLI

Current runtime path is narrower than older architecture documents:
- build: SevenNet, wACSF, or KME wrapper
- sample: Fisher–Rao, Hellinger, or KME FPS

## Where To Look Next

- [CONFIGURATION_MANUAL.md](CONFIGURATION_MANUAL.md): full config key reference
- [README.md](README.md): quick start
- [WORKFLOW_EXAMPLE.md](WORKFLOW_EXAMPLE.md): end-to-end examples
- [src/chess/pipelines/build.py](src/chess/pipelines/build.py): build implementation
- [src/chess/pipelines/sample.py](src/chess/pipelines/sample.py): sample implementation
