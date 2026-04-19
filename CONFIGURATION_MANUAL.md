# Configuration Manual

This document is the single reference for configuration keys used by the current codebase.

Scope:
- Which keys are required in build mode and sample mode
- Which keys are consumed by the current implementation
- Which keys belong to SevenNet vs wACSF
- Which preset maps to which workflow

Important:
- Presets are starting templates, not the full configuration reference.
- Sample mode is cache-only. It does not run a featurizer.
- In the current implementation, the CHESS sample pipeline uses the Fisher-Rao path.

## Presets

Available presets:
- `sevennet-build`: build HDF5 embeddings from extxyz using SevenNet
- `wacsf-build`: build HDF5 embeddings from extxyz using wACSF
- `chess-sample`: sample frames from an existing HDF5 cache

Generate them with:

```bash
python -m chess --preset sevennet-build > config_build_sevennet.yaml
python -m chess --preset wacsf-build > config_build_wacsf.yaml
python -m chess --preset chess-sample > config_sample.yaml
```

## Top-Level Keys

Top-level keys recognized by the current code:
- `mode`
- `paths`
- `featurizer`
- `chess`
- `misc`

## Mode

### `mode: build`

Purpose:
- Read `paths.input`
- Run selected featurizer
- Write HDF5 cache to `paths.cache`

Required keys:
- `paths.input`
- `featurizer.name`

Recommended keys:
- `paths.cache`
- `paths.report_dir`
- `featurizer.config.*`

### `mode: sample`

Purpose:
- Read HDF5 cache from `paths.cache`
- Run CHESS sampling
- Write reports to `paths.report_dir`

Required keys:
- `paths.cache`
- `chess`

Important:
- `featurizer` is ignored in sample mode.
- `paths.cache` must match the cache written during build mode.

## `paths` Section

Keys used by current code:

### `paths.input`
- Type: string
- Used in: build mode only
- Meaning: ASE-readable input structure file, typically extxyz
- Example:

```yaml
paths:
  input: data/train.extxyz
```

### `paths.cache`
- Type: string
- Used in: build mode and sample mode
- Meaning:
  - build: output HDF5 cache path
  - sample: input HDF5 cache path
- Note: build normalizes extension to `.h5`
- Example:

```yaml
paths:
  cache: cache/all_embeddings.h5
```

### `paths.report_dir`
- Type: string
- Used in: sample mode, optionally in docs/workflows for build outputs
- Meaning: report/plot output directory
- Default in sample mode if omitted: `./report`

### `paths.out_indices`, `paths.out_extxyz`, `paths.out_extxyz_remaining`
- Present in some presets/docs
- Current status: not consumed by the current build/sample pipeline code paths shown here
- Recommendation: treat as reserved for future/adjacent workflows unless wired elsewhere

## `featurizer` Section

Used in build mode.

Schema:

```yaml
featurizer:
  name: sevennet | wacsf
  config:
    ...
```

### `featurizer.name`
- Type: string
- Required in build mode
- Allowed values in current code:
  - `sevennet`
  - `wacsf`

## SevenNet Build Config

Used when:

```yaml
featurizer:
  name: sevennet
```

Supported keys under `featurizer.config`:

### `model`
- Type: string
- Default: `7net-0`
- Meaning: SevenNet model identifier

### `device`
- Type: string
- Default: `auto`
- Allowed values: `auto`, `cpu`, `cuda`, `cuda:0`, `mps`

### `cutoff`
- Type: float
- Default: `6.0`
- Meaning: graph cutoff radius in angstrom

### `modality`
- Type: string or null
- Default: `null`
- Meaning: optional SevenNet modality

### `enable_cueq`
- Type: bool
- Default: `false`
- Meaning: request cuEquivariance backend for SevenNet inference when supported by installed `sevenn`

### `enable_flash`
- Type: bool
- Default: `false`
- Meaning: request flashTP backend for SevenNet inference when supported by installed `sevenn`

### `enable_oeq`
- Type: bool
- Default: `false`
- Meaning: request OpenEquivariance backend for SevenNet inference when supported by installed `sevenn`
- Note: on `sevenn==0.12.1`, this option may be ignored because `SevenNetCalculator` may not expose `enable_oeq` yet

### `multi_gpu`
- Type: bool
- Default: `false`
- Meaning: enable multi-GPU DataParallel path

### `gpu_ids`
- Type: list[int] or null
- Default: `null`
- Meaning: GPUs to use when `multi_gpu: true`

### `batch_size`
- Type: int
- Default: `32`
- Meaning: batch/progress granularity used by featurizer implementation

## wACSF Build Config

Used when:

```yaml
featurizer:
  name: wacsf
```

Supported keys under `featurizer.config`:

### `rcut`
- Type: float
- Default: `6.0`
- Meaning: neighbor cutoff radius in angstrom

### `g2_params`
- Type: list[list[float, float]]
- Meaning: radial terms as `[eta, Rs]`
- Default: six built-in terms if omitted

### `g4_params`
- Type: list[list[float, float, float]]
- Meaning: angular terms as `[eta, zeta, lambda]`
- Default: six built-in terms if omitted

### `device`
- Type: string
- Default: `auto`
- Allowed values: `auto`, `cpu`, `cuda`, `cuda:0`, `mps`

### `batch_size`
- Type: int
- Default: `64`
- Meaning: progress logging interval for frame batches

## `chess` Section

Used in sample mode.

Current implementation status:
- Sample pipeline reads `chess` config and runs the Fisher-Rao CHESS path.

Keys currently consumed by sample pipeline:

### `metric`
- Type: string
- Default: `fisherrao`
- Allowed values: `fisherrao`, `fisher-rao`, `fr`
- Meaning: sample metric selector for current Fisher-Rao path

### `k_select`
- Type: int
- Default: `64`
- Meaning: number of frames to select

### `k_boe`
- Type: int
- Default: `32`
- Meaning: number of BoE codebook centroids

### `boe_batch_size`
- Type: int
- Default: `50000`
- Meaning: MiniBatchKMeans fitting batch size

### `assign_batch`
- Type: int
- Default: `200000`
- Meaning: atom-to-codebook assignment batch size

### `norm`
- Type: string
- Default: `raw`
- Allowed values used in docs/code: `raw`, `l1`
- Meaning: histogram normalization mode

### `fr_eps`
- Type: float
- Default: `1.0e-12`
- Meaning: Fisher-Rao numerical stability epsilon

### `sample_frames`
- Type: int
- Default: `4096`
- Meaning: number of frames subsampled for auto-radius estimation

### `batch_ref`
- Type: int
- Default: `1024`
- Meaning: reference pool size for nearest-neighbor radius estimation

### `block_size`
- Type: int
- Default: `200000`
- Meaning: block size for distance computation during selection

### `radius_stop`
- Type: float
- Default: `-1.0`
- Meaning: if `<= 0`, auto-estimate radius; if `> 0`, use given value directly

### `improve_patience`
- Type: int
- Default: `10`
- Meaning: early-stop patience for coverage radius improvement

### `seed`
- Type: int
- Default: `0` in code if omitted
- Meaning: random seed used by codebook/radius/selection steps

## GPU Settings in Sample Mode

Sample mode may also read GPU settings for distributed distance calculations.

Read path priority:
- `featurizer.config.multi_gpu` and `featurizer.config.gpu_ids`

Practical note:
- Sample mode does not run featurization, but it may still use GPU settings for metric computations.

## `misc` Section

Common keys used by current code:
- `seed`: fallback random seed used by sample-stage selection and isotropy baseline
- `plot_graphs`: enable/disable plotting outputs in sample stage
- `result_json`: JSON file name saved under `paths.report_dir` for both build/sample results (`null` disables)

## `misc.isotropy` Section

Controls the local Fisher-Rao isotropy analysis that compares CHESS selection against random baselines on FR k-NN neighborhoods in Riemann normal coordinates (RNC). Current pipeline output is geometry-only (defect, effective rank, `D_0.90`, `D_0.95`, cumulative explained variance).

### `misc.isotropy.enabled`
- Type: bool
- Default: `false`
- Meaning: enable isotropy defect computation after CHESS selection

### `misc.isotropy.n_neighbors`
- Type: int
- Default: `16`
- Meaning: number of Fisher-Rao nearest neighbors used for local isotropy tensors

### `misc.isotropy.n_folds`
- Type: int
- Default: `5`
- Meaning: number of random-sampling folds for baseline comparison

### `misc.isotropy.search_mode`
- Type: string
- Default: `exact`
- Allowed: `exact`, `approx`
- Meaning: FAISS neighborhood search mode

### `misc.isotropy.faiss_nlist`
- Type: int
- Default: `512`
- Meaning: IVF list count when `search_mode: approx`

### `misc.isotropy.faiss_nprobe`
- Type: int
- Default: `32`
- Meaning: IVF probe count when `search_mode: approx`

### `misc.isotropy.chunk_size`
- Type: int
- Default: `4096`
- Meaning: torch post-processing chunk size

### `misc.isotropy.compile_torch`
- Type: bool
- Default: `true`
- Meaning: enable torch compile path where supported

### `misc.isotropy.max_samples`
- Type: int or `"full"`
- Default: `2000`
- Meaning: maximum number of frames used in FR-local isotropy computation; when the selected set exceeds this value, a random subsample of size `max_samples` is drawn before k-NN analysis to keep runtime and memory bounded. Set `max_samples: "full"` to disable this isotropy-only subsampling and use the full selected/random frame set.

### Isotropy GPU backend note
- No separate config key is required for `cuML`.
- If CUDA + `cuML` are available, exact isotropy k-NN automatically uses `cuML`.
- Otherwise the code falls back to torch and then NumPy.
- With `multi_gpu: true`, random-baseline isotropy folds are also distributed across the visible GPUs when possible.

### `misc.isotropy.seed`
- Type: int
- Default: falls back to `chess.seed`
- Meaning: random seed for random baseline folds

## Recommended Minimal Configs

### Minimal SevenNet Build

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
```

### Minimal wACSF Build

```yaml
mode: build
paths:
  input: data/train.extxyz
  cache: cache/wacsf_embeddings.h5
featurizer:
  name: wacsf
  config:
    rcut: 6.0
    device: auto
```

### Minimal CHESS Sample

```yaml
mode: sample
paths:
  cache: cache/all_embeddings.h5
  report_dir: report
chess:
  k_select: 128
  k_boe: 64
  norm: raw
  fr_eps: 1.0e-12
  sample_frames: 4096
  batch_ref: 1024
  block_size: 200000
  boe_batch_size: 50000
  assign_batch: 200000
  seed: 42

misc:
  seed: 42
  plot_graphs: true
  result_json: result.json
  isotropy:
    enabled: true
    n_neighbors: 16
    n_folds: 5
    search_mode: exact
    faiss_nlist: 512
    faiss_nprobe: 32
    max_samples: 2000
    seed: 42
```

### `misc.isotropy`

See the `misc.isotropy` section above for the current key set and backend behavior.

## Common Mistakes

### 1. Build cache and sample cache path do not match
Wrong:
- build writes `cache/wacsf_embeddings.h5`
- sample reads `cache/all_embeddings.h5`

### 2. Putting featurizer config in sample mode and expecting it to run
Current behavior:
- sample mode ignores featurizer execution
- it only reads `paths.cache`

### 3. Using old sample keys not consumed by current code
Examples:
- `codebook`
- `boe_norm`
- `chi2_eps`
- `bin_thr`

Use the keys listed in this manual instead.

## Related Documents

- [README.md](README.md): quick start
- [WORKFLOW_EXAMPLE.md](WORKFLOW_EXAMPLE.md): end-to-end examples
- [PIPELINE_GUIDE.md](PIPELINE_GUIDE.md): pipeline-level explanation
- [src/chess/config.py](src/chess/config.py): preset generation and validation
- [src/chess/pipelines/build.py](src/chess/pipelines/build.py): build-mode behavior
- [src/chess/pipelines/sample.py](src/chess/pipelines/sample.py): sample-mode behavior
