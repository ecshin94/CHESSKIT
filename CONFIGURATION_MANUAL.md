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
- Sample mode supports Fisher–Rao CHESS, Hellinger CHESS, and cache-only KME FPS.

## Presets

Available presets:
- `sevennet-build`: build HDF5 embeddings from extxyz using SevenNet
- `wacsf-build`: build HDF5 embeddings from extxyz using wACSF
- `kme-build`: build KME-RFF frame vectors on top of a base atomic featurizer
- `chess-sample`: sample frames from an existing HDF5 cache
- `kme-sample`: sample frames by exact L2 FPS over cached `X_frame`

Generate them with:

```bash
python -m chesskit --preset sevennet-build > config_build_sevennet.yaml
python -m chesskit --preset wacsf-build > config_build_wacsf.yaml
python -m chesskit --preset kme-build > config_build_kme.yaml
python -m chesskit --preset chess-sample > config_sample.yaml
python -m chesskit --preset kme-sample > config_sample_kme.yaml
```

## Top-Level Keys

Top-level keys recognized by the current code:
- `mode`
- `paths`
- `featurizer`
- `sample`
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
- `sample`

Important:
- Sample mode does not run a featurizer; it reads optional compute controls from `featurizer.config`.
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
- Used in: build mode when `misc.result_json` is enabled and sample mode
- Meaning: JSON report output directory in build mode; report/plot output directory otherwise
- Default in sample mode if omitted: `./report`

### Removed build keys
- `paths.out_indices`, `paths.out_extxyz`, and `paths.out_extxyz_remaining` are no longer accepted in `mode: build`.
- `misc.seed`, `misc.plot_graphs`, and `misc.save_dat_files` are sample-stage settings and are likewise rejected in `mode: build`.
- For build-stage JSON output, use only `misc.result_json`; KME's random-feature seed remains `featurizer.config.seed`.

## `featurizer` Section

Used in build mode.

Schema:

```yaml
featurizer:
  name: sevennet | wacsf | kme
  config:
    ...
```

### `featurizer.name`
- Type: string
- Required in build mode
- Allowed values in current code:
  - `sevennet`
  - `wacsf`
  - `kme`

## KME Build Config

Used when:

```yaml
featurizer:
  name: kme
```

Supported keys under `featurizer.config`:

### `base_name`
- Type: string
- Allowed values: `sevennet`, `wacsf`
- Meaning: atomic featurizer used before KME aggregation

### `base_config`
- Type: mapping
- Meaning: forwarded to the selected base featurizer

### `rff_dim`
- Type: int
- Default: `128`
- Meaning: random Fourier feature dimension for frame vectors

### `sigma_scale`
- Type: float
- Default: `1.0`
- Meaning: kernel bandwidth scaling factor for KME-RFF

### `subsample_atoms`
- Type: int
- Default: `100000`
- Meaning: atom subsample size used to fit KME statistics

### `block_size`
- Type: int
- Default: `200000`
- Meaning: block size used during KME transform

### `frame_chunk_size`
- Type: int
- Default: `50000`
- Meaning: number of frames processed per cache write chunk

### `compute_device`
- Type: string
- Default: `auto`
- Allowed values: `auto`, `cpu`, `cuda`, `cuda:N`, `mps`
- Meaning: device for KME random-Fourier-feature projection and per-frame pooling. `auto` selects CUDA, then MPS, then NumPy/CPU. The cache remains the same HDF5 `X_frame` dataset regardless of this setting.

### `seed`
- Type: int
- Default: `42`
- Meaning: random seed for KME-RFF initialization

## Hard-CHESS Fiber Refinement

### `sample.moment`
- Type: int or string
- Default: `0`
- Allowed values:
  - `0`: return the Hard-CHESS FPS skeleton without fiber refinement
  - `1`: refine every non-singleton Hard-CHESS Voronoi fiber using the first residual moment
  - `1 random`: run the same moment refinement and additionally draw a size-matched random baseline independently from each full fiber
- Constraint: `moment: 1` and `moment: 1 random` require `sample.metric: fisherrao` and `sample.soft_chess: false`. KME, Hellinger, Soft CHESS, and `moment: 2` are not supported.
- Meaning: each atom is hard-assigned to its nearest BoE codeword and each frame is represented by `sum_i (z_i-c_a) / n_f` in every codeword block. Singleton fibers remain unchanged. In non-singleton fibers, the Hard-CHESS center is retained and other complete-linkage clusters contribute one medoid.
- Random baseline: both outputs retain all M0 Hard-CHESS centers. Within every fiber, count only the additional M1 representatives (excluding its fixed M0 center), then uniformly sample that many structures without replacement from all other members of the fiber. Candidates are not filtered against the M1 set, so overlap is allowed. Sampling uses `sample.seed`. With `paths.input`, the baseline is exported to `selected_random.extxyz` or `<paths.output base>_random.<ext>`.

### `sample.epsilon_R`
- Type: float
- Default: `0.0`
- Used when: `sample.moment: 1`
- Meaning: complete-linkage distance threshold in flattened first-residual-moment space. Smaller values retain more medoids.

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
- Note: mutually exclusive with `enable_flash` and `enable_oeq`

### `enable_flash`
- Type: bool
- Default: `false`
- Meaning: request flashTP backend for SevenNet inference when supported by installed `sevenn`
- Note: mutually exclusive with `enable_cueq` and `enable_oeq`

### `enable_oeq`
- Type: bool
- Default: `false`
- Meaning: request OpenEquivariance backend for SevenNet inference when supported by installed `sevenn`
- Note: requires `sevenn>=0.13.0`; SevenNet documents OpenEquivariance support as experimental
- Note: mutually exclusive with `enable_cueq` and `enable_flash`

### `multi_gpu`
- Type: bool
- Default: `false`
- Meaning: enable multi-GPU DataParallel path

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

## `sample` Section

Used in sample mode.

Current implementation status:
- Sample pipeline reads `sample` config and supports Fisher-Rao CHESS, Hellinger CHESS, cache-only KME selection, and optional first-moment Hard-CHESS fiber refinement.
- Legacy top-level `chess` is rejected.

Keys currently consumed by sample pipeline:

### `metric`
- Type: string
- Default: `fisherrao`
- Allowed values: `fisherrao`, `hellinger`, `kme`
- Meaning: sample metric selector
- Note: `kme` requires build cache dataset `X_frame`
- Legacy aliases (`fisher-rao`, `fr`, `euclidean`, `euc`, `l2`, `fps`) are rejected.

### `moment`
- Type: int or string
- Default: `0`
- Allowed values: `0`, `1`, `1 random`
- Meaning: select Hard CHESS only (`0`), apply first-moment refinement to all non-singleton hard fibers (`1`), or additionally export a fiber-wise size-matched random baseline (`1 random`).

### `epsilon_R`
- Type: float
- Default: `0.0`
- Meaning: complete-linkage threshold for `moment: 1` refinement.

### `selector`
- Type: string
- Default: `fps`
- Allowed value: `fps`
- Meaning: subset construction method. The current sample pipeline is FPS-only.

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

### `boe_compute_device`
- Type: string
- Default: `auto`
- Allowed values: `auto`, `cpu`, `cuda`, `cuda:N`, `mps`
- Meaning: device for hard- or Soft-CHESS atom-to-codeword assignment and histogram accumulation. `auto` selects CUDA, then MPS, then NumPy/CPU. It does not change the HDF5 output.
- Multi-GPU: when `featurizer.config.multi_gpu: true` and two or more CUDA GPUs are visible, contiguous frames are atom-balanced across GPUs. Each GPU performs assignment and builds its frame-local histogram; the final result is concatenated in frame order without an all-reduce.
- Fallback: a multi-GPU out-of-memory error retries on one device; a subsequent accelerator out-of-memory error retries the complete histogram calculation on NumPy/CPU.

### `soft_chess`
- Type: bool
- Default: `false`
- Meaning: enable Gaussian soft assignment over the nearest codewords. When false, each atom contributes exactly one count to its nearest codeword.

### `soft_target_leakage`
- Type: float
- Default: `0.05`
- Range: `0 <= value < 1 - 1 / effective_top_m`
- Meaning: target value used to fit the Gaussian bandwidth `sigma`. Leakage is measured before `soft_keep_mass` truncation as `mean(1 - q_nearest)`, where `q_nearest` is the probability of the nearest codeword.

### `soft_top_m`
- Type: int
- Default: `16`
- Range: positive integer
- Meaning: number of nearest codewords included in each atom's softmax. The effective value is clipped to `k_boe`. Setting it to `1` gives hard assignment and requires zero target leakage.

### `soft_keep_mass`
- Type: float
- Default: `0.99`
- Range: `0 < value <= 1`
- Meaning: after the top-m softmax, retain the smallest nearest-codeword prefix whose cumulative probability reaches this value, zero the rest, and renormalize.

### `soft_subsample_atoms`
- Type: int
- Default: `100000`
- Range: positive integer
- Meaning: maximum deterministic, evenly spaced atom subsample used for bandwidth fitting. The final histogram still uses every atom.

### `soft_bisect_tol`
- Type: float
- Default: `0.001`
- Range: positive
- Meaning: absolute leakage tolerance used by bandwidth bisection.

### `block_size`
- Type: int
- Default: `200000`
- Meaning: block size for distance computation during selection

### `radius_stop`
- Type: float
- Default: `0.0`
- Meaning: metric-specific FPS radius threshold for early termination
- Behavior:
  - **Explicit numeric `k_select`** always wins: `radius_stop` is ignored. Selection stops when `k_select` frames are picked.
  - **`k_select` omitted (= `all`)**: `radius_stop` is honoured and can terminate FPS early.

### `seed`
- Type: int
- Default: `0` in code if omitted
- Meaning: random seed used by codebook/radius/selection steps

## GPU Settings in Sample Mode

Sample mode may also read GPU settings for distributed distance calculations.

Read path priority:
- `featurizer.config.multi_gpu`; when enabled, all visible CUDA GPUs are selected automatically

Practical note:
- Sample mode does not run featurization, but it uses this setting for Hard/Soft BoE assignment, frame-sharded histogram accumulation, and FPS distance calculations.
- Multi-GPU BoE computation requires `boe_compute_device: auto` or `cuda`. Explicit `cpu`, `mps`, or `cuda:N` keeps assignment on the requested single backend.

## `misc` Section

Common keys used by current code:
- `seed`: fallback random seed used by sample-stage selection
- `plot_graphs`: enable/disable plotting outputs in sample stage
- `cache_dft_labels` (build only, default `false`): retain reference `F`, `energy_per_atom`, `dft_energy`, `dft_forces`, and `dft_stress` in the HDF5 cache. The embedding `E`, `frame_counts`, and KME `X_frame` are retained regardless.
- `result_json`: JSON file name saved under `paths.report_dir` for build/sample results (`null` disables)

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
sample:
  k_select: 128
  k_boe: 64
  block_size: 200000
  boe_batch_size: 50000
  assign_batch: 200000
  seed: 42

misc:
  plot_graphs: true
  result_json: result.json
```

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
