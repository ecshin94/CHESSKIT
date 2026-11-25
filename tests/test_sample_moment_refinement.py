"""Integration tests for sampling-stage moment refinement."""

import h5py
import numpy as np
import pytest


class _Codebook:
    cluster_centers_ = np.asarray([[0.0]], dtype=np.float32)


def test_sample_moment_one_refines_non_singleton_hard_fibers(tmp_path, monkeypatch):
    import importlib

    sample_module = importlib.import_module("chess.pipelines.sample")
    from chess.pipelines import sample

    cache = tmp_path / "cache.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.asarray([[0.0], [0.1], [2.0], [5.0]], dtype=np.float32))
        h5.create_dataset("frame_counts", data=np.ones(4, dtype=np.int64))
        h5.attrs["meta"] = "{}"

    histograms = np.asarray(
        [[1.0, 0.0], [0.99, 0.01], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32
    )
    monkeypatch.setattr(sample_module, "kaiser_pca", lambda values: (values, None, None, None))
    monkeypatch.setattr(sample_module, "fit_boe_codebook", lambda *args, **kwargs: _Codebook())
    monkeypatch.setattr(sample_module, "build_frame_boe_hist", lambda *args, **kwargs: histograms)
    monkeypatch.setattr(
        sample_module,
        "chess_kcenter_fisherrao",
        lambda *args, **kwargs: ([0, 3], [1.0, 0.5]),
    )

    result = sample({
        "mode": "sample",
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "sample": {
            "metric": "fisherrao",
            "soft_chess": False,
            "k_boe": 1,
            "k_select": 2,
            "moment": 1,
            "epsilon_R": 0.2,
        },
        "misc": {"plot_graphs": False, "save_dat_files": False, "result_json": None},
    })

    assert result["hard_selected_frames"] == [0, 3]
    assert result["selected_frames"] == [0, 2, 3]
    assert result["n_hard_selected"] == 2
    assert result["n_selected"] == 3
    assert result["fiber_refinement"]["n_non_singleton_fibers"] == 1


def test_sample_moment_one_keeps_hard_centers_with_identical_histograms(tmp_path, monkeypatch):
    import importlib

    sample_module = importlib.import_module("chess.pipelines.sample")

    cache = tmp_path / "cache.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.asarray([[0.0], [0.0], [0.1]], dtype=np.float32))
        h5.create_dataset("frame_counts", data=np.ones(3, dtype=np.int64))
        h5.attrs["meta"] = "{}"

    # Frames 0 and 1 are both selected hard centers with exactly tied BoE
    # representations, reproducing the wACSF failure mode.
    histograms = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.99, 0.01]], dtype=np.float32)
    monkeypatch.setattr(sample_module, "kaiser_pca", lambda values: (values, None, None, None))
    monkeypatch.setattr(sample_module, "fit_boe_codebook", lambda *args, **kwargs: _Codebook())
    monkeypatch.setattr(sample_module, "build_frame_boe_hist", lambda *args, **kwargs: histograms)
    monkeypatch.setattr(
        sample_module,
        "chess_kcenter_fisherrao",
        lambda *args, **kwargs: ([0, 1], [1.0, 0.0]),
    )

    result = sample_module.sample({
        "mode": "sample",
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "sample": {
            "metric": "fisherrao",
            "soft_chess": False,
            "k_boe": 1,
            "k_select": 2,
            "moment": 1,
            "epsilon_R": 1.5,
        },
        "misc": {"plot_graphs": False, "save_dat_files": False, "result_json": None},
    })

    assert result["hard_selected_frames"] == [0, 1]
    assert set(result["selected_frames"]).issuperset({0, 1})
    assert result["n_selected"] >= result["n_hard_selected"]


def test_sample_moment_defaults_to_zero(tmp_path):
    from chess.config import validate_mode_config

    cfg = {"mode": "sample", "paths": {"cache": str(tmp_path / "cache.h5")}, "sample": {"metric": "fisherrao"}}
    validate_mode_config(cfg)
    assert cfg["sample"].get("moment", 0) == 0


def test_sample_moment_one_random_keeps_m0_and_size_matches_m1_additions(tmp_path, monkeypatch):
    ase = pytest.importorskip("ase")
    import importlib
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import iread, write

    sample_module = importlib.import_module("chess.pipelines.sample")
    cache = tmp_path / "cache.h5"
    input_path = tmp_path / "input.extxyz"
    report_dir = tmp_path / "report"
    frames = [ase.Atoms("H", positions=[[float(i), 0.0, 0.0]]) for i in range(4)]
    for i, atoms in enumerate(frames):
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=float(i),
            forces=np.asarray([[float(i), 0.0, 0.0]]),
        )
    write(input_path, frames, format="extxyz")
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.asarray([[0.0], [0.1], [2.0], [5.0]], dtype=np.float32))
        h5.create_dataset("frame_counts", data=np.ones(4, dtype=np.int64))
        h5.attrs["meta"] = "{}"

    histograms = np.asarray(
        [[1.0, 0.0], [0.99, 0.01], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32
    )
    monkeypatch.setattr(sample_module, "kaiser_pca", lambda values: (values, None, None, None))
    monkeypatch.setattr(sample_module, "fit_boe_codebook", lambda *args, **kwargs: _Codebook())
    monkeypatch.setattr(sample_module, "build_frame_boe_hist", lambda *args, **kwargs: histograms)
    monkeypatch.setattr(
        sample_module,
        "chess_kcenter_fisherrao",
        lambda *args, **kwargs: ([0, 3], [1.0, 0.5]),
    )

    result = sample_module.sample({
        "mode": "sample",
        "paths": {"cache": str(cache), "input": str(input_path), "report_dir": str(report_dir)},
        "sample": {
            "metric": "fisherrao",
            "soft_chess": False,
            "k_boe": 1,
            "k_select": 2,
            "moment": "1 random",
            "epsilon_R": 0.2,
            "seed": 7,
        },
        "misc": {"plot_graphs": False, "save_dat_files": False, "result_json": None},
    })

    assert result["moment"] == 1
    assert result["random_refinement"] is True
    assert len(result["random_selected_frames"]) == len(result["selected_frames"])
    assert set(result["hard_selected_frames"]).issubset(result["random_selected_frames"])
    assert result["random_fiber_refinement"]["additional_counts_per_fiber"] == {"0": 1, "1": 0}
    assert result["random_fiber_refinement"]["final_counts_per_fiber"] == {"0": 2, "1": 1}
    assert result["random_fiber_refinement"]["selected_frames_per_fiber"]["0"][0] == 0
    assert result["random_fiber_refinement"]["selected_frames_per_fiber"]["1"] == [3]
    random_path = report_dir / "selected_random.extxyz"
    assert result["random_selected_path"] == str(random_path)
    random_frames = list(iread(random_path, index=":"))
    assert len(random_frames) == len(result["selected_frames"])
    assert all(atoms.calc is not None for atoms in random_frames)
    assert all("energy" in atoms.calc.results for atoms in random_frames)
    assert all("forces" in atoms.calc.results for atoms in random_frames)


@pytest.mark.parametrize("value", ["random", "1 random extra", "2 random"])
def test_sample_rejects_invalid_moment_random_syntax(tmp_path, value):
    from chess.config import validate_mode_config

    cfg = {
        "mode": "sample",
        "paths": {"cache": str(tmp_path / "cache.h5")},
        "sample": {"metric": "fisherrao", "moment": value},
    }
    with pytest.raises(ValueError, match="1 random"):
        validate_mode_config(cfg)


def test_sample_forwards_automatic_multi_gpu_to_kme_fps(tmp_path, monkeypatch):
    import importlib

    sample_module = importlib.import_module("chess.pipelines.sample")
    cache = tmp_path / "kme.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("X_frame", data=np.eye(3, dtype=np.float32))
        h5.attrs["meta"] = "{}"

    captured = {}

    def _fake_fps(*args, **kwargs):
        captured.update(kwargs)
        return [0, 1], [1.0, 0.5]

    monkeypatch.setattr(sample_module, "euclidean_fps", _fake_fps)
    result = sample_module.sample({
        "mode": "sample",
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "featurizer": {"config": {"multi_gpu": True}},
        "sample": {"metric": "kme", "k_select": 2},
        "misc": {"plot_graphs": False, "save_dat_files": False, "result_json": None},
    })

    assert result["selected_frames"] == [0, 1]
    assert captured["multi_gpu"] is True


def test_sample_forwards_automatic_multi_gpu_to_boe_assignment(tmp_path, monkeypatch):
    import importlib

    sample_module = importlib.import_module("chess.pipelines.sample")
    cache = tmp_path / "chess.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.arange(3, dtype=np.float32)[:, None])
        h5.create_dataset("frame_counts", data=np.ones(3, dtype=np.int64))
        h5.attrs["meta"] = "{}"

    captured = {}
    histograms = np.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float32)

    def _fake_hist(*args, **kwargs):
        captured.update(kwargs)
        return histograms

    monkeypatch.setattr(sample_module, "kaiser_pca", lambda values: (values, None, None, None))
    monkeypatch.setattr(sample_module, "fit_boe_codebook", lambda *args, **kwargs: _Codebook())
    monkeypatch.setattr(sample_module, "build_frame_boe_hist", _fake_hist)
    monkeypatch.setattr(
        sample_module,
        "chess_kcenter_fisherrao",
        lambda *args, **kwargs: ([0, 2], [1.0, 0.5]),
    )

    sample_module.sample({
        "mode": "sample",
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "featurizer": {"config": {"multi_gpu": True}},
        "sample": {"metric": "fisherrao", "k_boe": 1, "k_select": 2},
        "misc": {"plot_graphs": False, "save_dat_files": False, "result_json": None},
    })

    assert captured["multi_gpu"] is True
