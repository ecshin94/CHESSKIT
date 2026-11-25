<p align="center">
  <img src="assets/logo.png" width="425" alt="CHESSKIT logo"/>
</p>

<h1 align="center">CHESSKIT</h1>

CHESSKIT selects representative structures from atomistic trajectories using information-geometric sampling.

## Installation

```bash
pip install "chesskit[wacsf]"
```

For SevenNet embeddings, install `chesskit[torch,sevennet]` instead. To work from this repository, use `pip install -e ".[wacsf,dev]"`.

## Dependencies

- Core: NumPy, PyYAML, scikit-learn, Matplotlib, ASE, and h5py.
- Optional: PyTorch for wACSF and GPU acceleration; `sevenn` for SevenNet; Triton for supported Linux CUDA FPS kernels.

## Quick Start

```bash
chesskit --preset wacsf-build > build.yaml
chesskit --preset chess-sample > sample.yaml
```

Set `paths.input` in `build.yaml` to your trajectory and set `paths.cache` to the same HDF5 path in both files. Then run:

```bash
chesskit --config build.yaml
chesskit --config sample.yaml
```

The build step creates the embedding cache; the sample step selects frames from it. See [configuration details](CONFIGURATION_MANUAL.md) and [pipeline examples](PIPELINE_GUIDE.md) for other featurizers and sampling settings.

## Citation

If you use CHESSKIT in your research, please cite:

```bibtex
@article{shin2026chess,
  title={Information-Geometric Conditioning of Atomistic Datasets for Efficient Learning},
  author={Shin, Eui-Cheol and Jeon, Sang Ho and Nayir, Nadire},
  year={2026},
  doi={10.26434/chemrxiv.15003351/v2},
  url={https://doi.org/10.26434/chemrxiv.15003351/v2},
  publisher={ChemRxiv}
}
```

## License

MIT License. See [LICENSE](LICENSE).

## Contact

Open an issue at [GitHub Issues](https://github.com/ecshin94/CHESS-toolkit/issues) or email [shin@pdi-berlin.de](mailto:shin@pdi-berlin.de).
