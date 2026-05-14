# Example End-to-End Workflow Configuration

## Sample YAML Configuration Files

### config_build_sevennet.yaml - Build Configuration (SevenNet)

```yaml
# Paths Configuration
paths:
  # Input atomic structure file (ASE-compatible format)
  input: data/trajectory.extxyz
  
  # Cache location for embeddings (will be created if doesn't exist)
  cache: cache/all_embeddings.h5
  
  # Report output directory (plots, logs, results)
  report_dir: ./report

mode: build

# Build-stage featurizer selection (sevennet or wacsf)
featurizer:
  name: sevennet
  config:
    model: "7net-0"
    device: "auto"
    modality: null
    enable_cueq: false
    enable_flash: false
    enable_oeq: false
    cutoff: 6.0
    batch_size: 32
    multi_gpu: false
    gpu_ids: null

misc:
  seed: 42
  plot_graphs: true
```

### config_build_wacsf.yaml - Build Configuration (wACSF)

```yaml
paths:
  input: data/trajectory.extxyz
  cache: cache/wacsf_embeddings.h5
  report_dir: ./report

mode: build

featurizer:
  name: wacsf
  config:
    rcut: 6.0
    g2_params:
      - [0.01, 0.0]
      - [0.10, 0.0]
      - [0.50, 0.0]
      - [1.00, 0.0]
      - [2.50, 0.0]
      - [5.00, 0.0]
    g4_params:
      - [0.001, 1.0, 1.0]
      - [0.001, 1.0, -1.0]
      - [0.001, 2.0, 1.0]
      - [0.001, 2.0, -1.0]
      - [0.010, 1.0, 1.0]
      - [0.010, 1.0, -1.0]
    device: auto
    batch_size: 64

misc:
  seed: 42
  plot_graphs: true
```

### config_sample_chess.yaml - Sample Configuration (cache-only)

```yaml
paths:
  # Must match the cache written by your build config.
  # Example: cache/all_embeddings.h5 for SevenNet build default,
  # or cache/wacsf_embeddings.h5 for wACSF build default.
  cache: cache/embeddings.h5
  report_dir: ./report

mode: sample

chess:
  # Number of frames to select
  k_select: 128
  
  # Bag-of-Embeddings codebook size
  k_boe: 64
  
  # Batch size for codebook fitting (MiniBatchKMeans)
  boe_batch_size: 50000
  
  # Batch size for cluster assignment
  assign_batch: 200000
  
  # k-Center algorithm parameters
  block_size: 200000      # Block size for distance computation
  
  # Radius estimation parameters
  sample_frames: 4096     # Number of frames to sample for auto-radius
  batch_ref: 1024         # Reference set size for NN search
  
  seed: 42

misc:
  seed: 42
  plot_graphs: true
  result_json: result.json

  # Isotropy defect analysis (CHESS vs random baseline)
  # Exact FR k-NN uses torch (CUDA when available) or NumPy.
  isotropy:
    enabled: true
    n_neighbors: 16
    n_folds: 5
    search_mode: exact
    faiss_nlist: 512
    faiss_nprobe: 32
    max_samples: 2000   # or "full" to use the full selected/random subset
    seed: 42
```

### 0. Generate templates quickly

```bash
python -m chesskit --preset sevennet-build > config_build_sevennet.yaml
python -m chesskit --preset wacsf-build > config_build_wacsf.yaml
python -m chesskit --preset chess-sample > config_sample_chess.yaml
```

### 1. Install the package

```bash
cd CHESSKIT
pip install -e .
# For optional dependencies:
pip install -e ".[torch,sevennet]"
```

### 2. Prepare input data

```bash
# Copy or symlink trajectory file
ln -s /path/to/data/trajectory.extxyz data/trajectory.extxyz
```

### 3. Create configuration file

Save YAML as `config_build_sevennet.yaml` or `config_build_wacsf.yaml`,
then a separate `config_sample_chess.yaml`.

Important:
- `config_sample_chess.yaml` must point to the exact same HDF5 cache path produced during build.
- Sample mode is cache-only; it does not rerun SevenNet or wACSF.
- Current implementation uses the Fisher-Rao CHESS path in sample mode.

### 4a. Run via Python API

```python
#!/usr/bin/env python
"""Full CHESS selection workflow"""

from chess.pipelines import build, sample
from chess.config import load_config
from chess.core import info
import time

# Load configs
build_cfg = load_config("config_build_wacsf.yaml")
sample_cfg = load_config("config_sample_chess.yaml")

# Step 1: Build embeddings (one-time, takes time)
print("\n=== STEP 1: Building embeddings ===")
start = time.time()
build_result = build(build_cfg)
duration = time.time() - start
info(f"[main] Build completed in {duration:.1f}s")
info(f"[main] Cache: {build_result['cache_path']}")
info(f"[main] Featurizer: {build_result['meta']['source']}")

# Step 2: Run selection (much faster, uses cached embeddings)
print("\n=== STEP 2: Running selection ===")
start = time.time()
sample_result = sample(sample_cfg)
duration = time.time() - start
info(f"[main] Selection completed in {duration:.1f}s")

# Results
selected_indices = sample_result["selected_frames"]
info(f"[main] Selected {len(selected_indices)} frames")
info(f"[main] Plots saved to: {sample_result['report_dir']}")

# Print selection indices
print("\nSelected frame indices:")
print(selected_indices)

# Example: Access selected frames for further analysis
print(f"\nFirst 5 selected: {selected_indices[:5]}")
print(f"Last 5 selected: {selected_indices[-5:]}")
```

### 4b. Run via CLI

```bash
# Build embeddings
python -m chesskit --config config_build_wacsf.yaml --mode build

# Run selection
python -m chesskit --config config_sample_chess.yaml --mode sample

# Show help
python -m chesskit --help
```

### 4c. Run both via Python subprocess

```python
import subprocess

# Build
result = subprocess.run(
  ["python", "-m", "chess", "--config", "config_build_wacsf.yaml", "--mode", "build"],
    check=True
)

# Sample
result = subprocess.run(
  ["python", "-m", "chess", "--config", "config_sample_chess.yaml", "--mode", "sample"],
    check=True
)
```

## Expected Outputs

### Directory Structure After Run

```
.
├── config_build_wacsf.yaml
├── config_sample_chess.yaml
├── data/
│   └── trajectory.extxyz
├── cache/
│   └── wacsf_embeddings.h5     ← Built by build()
├── report/                      ← Created by sample()
│   ├── radius_history.png       ← Radius convergence plot
│   ├── radius_history.txt       ← Radius values
│   ├── isotropy_geometry_cumulative_variance.dat         ← Geometry-only cumulative-variance data
│   ├── isotropy_geometry_cumulative_variance_random_01.png ← CHESS vs random fold 1
│   ├── isotropy_geometry_cumulative_variance_random_02.png ← CHESS vs random fold 2
│   ├── result.json                     ← Summary of key inputs/outputs in JSON
│   ├── F_entropy_*.png          ← Force entropy plots
│   └── F_entropy_*.txt          ← Entropy values
└── .chess.log                   ← Optional logging
```

### Console Output Example

When running via Python API with the code from section 4a (Run via Python API), the console output looks like:

```
=== STEP 1: Building embeddings ===
Build stage started
Input file: data/trajectory.extxyz
Featurizer: wacsf
Preparing wACSF descriptors for 5432 frame(s) with dim=12 and rcut=6.0 A.
wACSF progress: 5432/5432 frame(s) processed.
Embedding dimension resolved: 12
Energy per atom cached for 5432/5432 frame(s).
Cache written: cache/wacsf_embeddings.h5
Next step: run sample mode with this cache
Build result JSON saved: report/result.json
Total elapsed time (build): 2m 47.23s

=== STEP 2: Running selection ===
Sample stage started
Loading cache: cache/wacsf_embeddings.h5
Sample mode uses the existing cache and does not run a featurizer.
Cache source: wacsf

PCA (Kaiser criterion): input_dim=12 → output_dim=8 (retained variance ≈ 0.90)
BoE codebook fitting (k=64, N_atoms=108640)
BoE: partial_fit progress 108640/108640 (100.0%)
BoE: assign progress 108640/108640 (100.0%)

Fisher-Rao selection (k-center, k_select=128)
  iteration 1/128: selected=1, radius=0.02341
  iteration 2/128: selected=2, radius=0.02157
  iteration 3/128: selected=3, radius=0.01923
  ...
  iteration 128/128: selected=128, radius=0.00023

Generating output plots and reports:
  → radius_history.png
  → F_entropy_selected.png (force entropy analysis)
  
Isotropy defect analysis (5-fold CHESS vs random baseline)
  fold 1/5: CHESS mean_var_defect = 0.0234
  fold 2/5: CHESS mean_var_defect = 0.0198
  ...
  fold 5/5: CHESS mean_var_defect = 0.0156
  random_baseline mean_var_defect = 0.0421 (±0.0032)

Sample result JSON saved: report/result.json
Total elapsed time (sample): 1m 05.23s

Selected frame indices:
[4231, 1523, 3421, 212, 4019, ..., 2103]

First 5 selected: [4231, 1523, 3421, 212, 4019]
Last 5 selected: [2901, 1876, 3845, 2103, 4567]
```

## Performance Tips

1. **GPU Acceleration**: Set `device: "cuda"` for SevenNet
2. **Larger Codebook**: Increase `k_boe` for finer granularity (slower)
3. **Fewer Samples**: Reduce `k_select` for faster selection
4. **Batch Sizes**: Increase `boe_batch_size` and `assign_batch` if OOM issues
5. **Block Size**: Increase `block_size` to reduce k-center iterations

## Troubleshooting

**ModuleNotFoundError: No module named 'sevenn'**
```bash
pip install sevenn
```

**CUDA out of memory during featurization**
- Reduce batch sizes in sevennet config
- Use smaller trajectory files for testing

**Slow BoE assignment**
- Increase `assign_batch` size (e.g., 500000)
- Enable GPU acceleration if available

**Plots not appearing**
- Check `report_dir` exists and is writable
- Verify matplotlib is installed: `pip install matplotlib`

---

**See** [PIPELINE_GUIDE.md](PIPELINE_GUIDE.md) **for detailed API documentation**
