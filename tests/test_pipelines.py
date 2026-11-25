import json
import os
import numpy as np
import pytest

def test_build_missing_input():
    from chess.pipelines import build
    cfg = {"paths": {}}
    try:
        build(cfg)
        assert False, "expected ValueError"
    except ValueError:
        pass


@pytest.mark.parametrize("cache_dft_labels", [False, True])
def test_build_caches_reference_labels_only_when_enabled(
    tmp_path, monkeypatch, capsys, cache_dft_labels
):
    import h5py
    import importlib
    build_mod = importlib.import_module("chess.pipelines.build")
    from chess.pipelines import build

    input_path = tmp_path / "toy.json"
    cache_path = tmp_path / "toy_cache.h5"
    payload = [
        {
            "numbers": [1, 1],
            "positions": [[0, 0, 0], [0, 0, 0.74]],
            "forces": [[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]],
            "energy": -2.0,
        },
        {
            "numbers": [1, 1, 1, 1],
            "positions": [[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]],
            "forces": [[0.1, 0.0, 0.0]] * 4,
            "energy": -6.0,
        },
    ]
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    class DummyFeaturizer:
        name = "dummy"
        embedding_dim = 4

        def featurize(self, frames, h5_path):
            frame_counts = [len(at) for at in frames]
            n_atoms = sum(frame_counts)
            with h5py.File(h5_path, "w") as h5:
                h5.create_dataset("E", data=np.zeros((n_atoms, 4), dtype=np.float32))
                h5.create_dataset("F", data=np.zeros((n_atoms, 3), dtype=np.float32))
                h5.create_dataset("frame_counts", data=np.asarray(frame_counts, dtype=np.int64))
            return frame_counts, {"embedding_dim": 4}

    monkeypatch.setattr(
        build_mod.FeaturizerRegistry,
        "create",
        lambda *args, **kwargs: DummyFeaturizer(),
    )

    res = build({
        "paths": {"input": str(input_path), "cache": str(cache_path)},
        "featurizer": {"name": "dummy", "config": {}},
        "misc": {"cache_dft_labels": True} if cache_dft_labels else {},
    })
    assert os.path.exists(res["cache_path"])
    assert res["cache_dft_labels"] is cache_dft_labels
    with h5py.File(cache_path, "r") as h5:
        assert "E" in h5 and "frame_counts" in h5
        label_keys = {"F", "energy_per_atom", "dft_energy", "dft_forces", "dft_stress"}
        assert all((key in h5) == cache_dft_labels for key in label_keys)
        if cache_dft_labels:
            np.testing.assert_allclose(h5["energy_per_atom"][:], [-1.0, -1.5])
            np.testing.assert_allclose(h5["dft_energy"][:], [-2.0, -6.0])
            assert h5["dft_forces"].shape == (6, 3)
            assert np.isnan(h5["dft_stress"][:]).all()
    final_line = capsys.readouterr().out.rstrip().splitlines()[-1]
    assert final_line.startswith("Total elapsed time (build): 00h 00m ")


def test_sample_missing_cache(tmp_path):
    from chess.pipelines import sample
    cfg = {"paths": {}}
    try:
        sample(cfg)
        assert False
    except ValueError:
        pass


def test_sample_chess_h5(tmp_path):
    """sample() reads an HDF5 cache and runs CHESS selection."""
    import h5py
    cache = tmp_path / "cache.h5"
    n_frames = 10
    atoms_per_frame = 5
    n_atoms = n_frames * atoms_per_frame
    E = np.random.randn(n_atoms, 4).astype(np.float32)
    fc = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=E)
        h5.create_dataset("frame_counts", data=fc)
        h5.attrs["meta"] = "{}"
    cfg = {
        "paths": {"cache": str(cache)},
        "sample": {"k_select": 3, "k_boe": 3},
    }
    from chess.pipelines import sample
    res = sample(cfg)
    assert "selected_frames" in res
    assert len(res["selected_frames"]) == 3


def test_sample_missing_sample_config(tmp_path):
    """sample() raises ValueError when 'sample' section is absent."""
    import h5py
    cache = tmp_path / "cache.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.zeros((5, 4), dtype=np.float32))
        h5.create_dataset("F", data=np.zeros((5, 3), dtype=np.float32))
        h5.create_dataset("frame_counts", data=np.array([5], dtype=np.int64))
        h5.attrs["meta"] = "{}"
    cfg = {"paths": {"cache": str(cache)}}  # no 'sample' key
    from chess.pipelines import sample
    try:
        sample(cfg)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_sample_k_select_all(tmp_path):
    """sample() should support k_select='all'."""
    import h5py
    cache = tmp_path / "cache_all.h5"
    n_frames = 6
    atoms_per_frame = 3
    n_atoms = n_frames * atoms_per_frame
    E = np.random.randn(n_atoms, 4).astype(np.float32)
    F = np.random.randn(n_atoms, 3).astype(np.float32)
    fc = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=E)
        h5.create_dataset("F", data=F)
        h5.create_dataset("frame_counts", data=fc)
        h5.attrs["meta"] = "{}"
    cfg = {
        "paths": {"cache": str(cache)},
        "sample": {"k_select": "all", "k_boe": 3},
    }
    from chess.pipelines import sample
    res = sample(cfg)
    assert len(res["selected_frames"]) == n_frames


def test_sample_numeric_k_select_overrides_radius_stop(tmp_path):
    """When k_select is numeric, radius_stop should not cause early stop."""
    import h5py
    cache = tmp_path / "cache_k_priority.h5"
    n_frames = 8
    atoms_per_frame = 3
    n_atoms = n_frames * atoms_per_frame
    E = np.random.randn(n_atoms, 4).astype(np.float32)
    F = np.random.randn(n_atoms, 3).astype(np.float32)
    fc = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=E)
        h5.create_dataset("F", data=F)
        h5.create_dataset("frame_counts", data=fc)
        h5.attrs["meta"] = "{}"
    cfg = {
        "paths": {"cache": str(cache)},
        "sample": {
            "k_select": 4,
            "k_boe": 3,
            "radius_stop": 1e9,
        },
    }
    from chess.pipelines import sample
    res = sample(cfg)
    assert len(res["selected_frames"]) == 4


def test_sample_kme_k_select_all_respects_radius_stop(tmp_path):
    """KME sample should stop early for k_select='all' when radius_stop is set."""
    import h5py
    cache = tmp_path / "cache_kme_radius.h5"
    n_frames = 6
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    x_line = np.arange(n_frames, dtype=np.float32).reshape(n_frames, 1)
    X_frame = np.concatenate([x_line, np.zeros((n_frames, 1), dtype=np.float32)], axis=1)
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"
    cfg = {
        "paths": {"cache": str(cache)},
        "sample": {"metric": "kme", "k_select": "all", "radius_stop": 1.1, "seed": 0},
    }
    from chess.pipelines import sample
    res = sample(cfg)
    assert len(res["selected_frames"]) < n_frames


def test_sample_kme_radius_outputs_stay_in_sync(tmp_path):
    """radius_stop should keep selected frames and radius history aligned on disk."""
    pytest = __import__("pytest")
    pytest.importorskip("ase")
    import h5py
    from ase import Atoms
    from ase.io import write as ase_write

    cache = tmp_path / "cache_kme_sync.h5"
    input_xyz = tmp_path / "toy.extxyz"
    report_dir = tmp_path / "report"

    n_frames = 6
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.concatenate(
        [np.arange(n_frames, dtype=np.float32).reshape(n_frames, 1), np.zeros((n_frames, 1), dtype=np.float32)],
        axis=1,
    )

    frames = [Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74 + 0.01 * i]]) for i in range(n_frames)]
    ase_write(str(input_xyz), frames, format="extxyz")

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "input": str(input_xyz), "report_dir": str(report_dir)},
        "sample": {"metric": "kme", "k_select": "all", "radius_stop": 1.1, "seed": 0},
        "misc": {"plot_graphs": True, "result_json": None, "io_chunk_size": 1},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    selected_out = report_dir / "selected.extxyz"
    radius_dat = report_dir / "kcenter_radius.dat"
    selected_txt = report_dir / "selected_indices.dat"

    assert selected_out.exists()
    assert radius_dat.exists()
    assert selected_txt.exists()
    assert res["indices_path"] == str(selected_txt)

    selected_lines = [line for line in selected_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    radius_lines = [line for line in radius_dat.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(selected_lines) == len(res["selected_frames"])
    assert len(radius_lines) == len(res["radius_history"])
    assert len(selected_lines) == len(radius_lines)


def test_sample_kme_k_select_all_without_radius_stop_selects_all(tmp_path):
    """KME sample should select all frames when k_select='all' and no radius_stop is set."""
    import h5py
    cache = tmp_path / "cache_kme_all.h5"
    n_frames = 5
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.random.randn(n_frames, 3).astype(np.float32)
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"
    cfg = {
        "paths": {"cache": str(cache)},
        "sample": {"metric": "kme", "k_select": "all", "seed": 0},
    }
    from chess.pipelines import sample
    res = sample(cfg)
    assert len(res["selected_frames"]) == n_frames


def test_sample_unsupported_metric_raises(tmp_path):
    """sample() should fail clearly for unsupported metric tokens."""
    import h5py
    cache = tmp_path / "cache_metric.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(20, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(20, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=np.array([5, 5, 5, 5], dtype=np.int64))
        h5.attrs["meta"] = "{}"
    cfg = {
        "paths": {"cache": str(cache)},
        "sample": {"k_select": 2, "k_boe": 3, "metric": "unknown_metric"},
    }
    from chess.pipelines import sample
    try:
        sample(cfg)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_build_kme_h5(tmp_path, monkeypatch):
    """build() with kme featurizer writes X_frame into the cache."""
    import h5py
    import importlib
    build_mod = importlib.import_module("chess.pipelines.build")
    from chess.pipelines import build

    input_path = tmp_path / "toy.json"
    cache_path = tmp_path / "kme_cache.h5"
    payload = [
        {"numbers": [1, 1], "positions": [[0, 0, 0], [0, 0, 0.74]], "energy": -2.0},
        {"numbers": [1, 1, 1], "positions": [[0, 0, 0], [0, 0, 1], [0, 1, 0]], "energy": -3.0},
    ]
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    class DummyAtomicFeaturizer:
        name = "dummy_atomic"
        embedding_dim = 6

        def featurize(self, frames, h5_path):
            frame_counts = [len(at) for at in frames]
            n_atoms = sum(frame_counts)
            with h5py.File(h5_path, "w") as h5:
                h5.create_dataset("E", data=np.arange(n_atoms * 6, dtype=np.float32).reshape(n_atoms, 6))
                h5.create_dataset("F", data=np.zeros((n_atoms, 3), dtype=np.float32))
                h5.create_dataset("frame_counts", data=np.asarray(frame_counts, dtype=np.int64))
            return frame_counts, {"embedding_dim": 6}

    monkeypatch.setattr(
        build_mod.FeaturizerRegistry,
        "create",
        lambda name, **kwargs: DummyAtomicFeaturizer() if name == "dummy_atomic" else build_mod.FeaturizerRegistry.get(name)(**kwargs),
    )

    res = build({
        "paths": {"input": str(input_path), "cache": str(cache_path)},
        "featurizer": {
            "name": "kme",
            "config": {
                "base_name": "dummy_atomic",
                "base_config": {},
                "rff_dim": 8,
                "sigma_scale": 1.0,
                "subsample_atoms": 16,
                "block_size": 4,
                "frame_chunk_size": 2,
                "seed": 0,
            },
        },
    })
    assert os.path.exists(res["cache_path"])
    with h5py.File(cache_path, "r") as h5:
        assert "X_frame" in h5
        assert h5["X_frame"].shape[1] == 8


def test_sample_kme_h5(tmp_path):
    """sample() runs cache-only KME FPS using stored frame vectors."""
    import h5py
    cache = tmp_path / "cache_kme.h5"
    n_frames = 6
    atoms_per_frame = 4
    n_atoms = n_frames * atoms_per_frame

    E = np.random.randn(n_atoms, 6).astype(np.float32)
    F = np.random.randn(n_atoms, 3).astype(np.float32)
    fc = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.random.randn(n_frames, 8).astype(np.float32)

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=E)
        h5.create_dataset("F", data=F)
        h5.create_dataset("frame_counts", data=fc)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "sample": {
            "metric": "kme",
            "k_select": 3,
            "seed": 0,
            "block_size": 200000,
        },
        "misc": {"plot_graphs": False, "result_json": None},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    assert "selected_frames" in res
    assert len(res["selected_frames"]) == 3


def test_sample_kme_requires_only_x_frame(tmp_path):
    """KME FPS must not load atomic embeddings, forces, or frame-count arrays."""
    import h5py
    from chess.pipelines import sample

    cache = tmp_path / "kme_only.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("X_frame", data=np.arange(18, dtype=np.float32).reshape(6, 3))
        h5.attrs["meta"] = "{}"

    result = sample({
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "sample": {"metric": "kme", "k_select": 3, "seed": 0},
        "misc": {"plot_graphs": False, "result_json": None, "save_dat_files": False},
    })

    assert result["metric"] == "kme"
    assert len(result["selected_frames"]) == 3


def test_sample_does_not_write_assignment_dat(tmp_path):
    """sample() no longer writes nearest-center assignment.dat artifacts."""
    import h5py

    cache = tmp_path / "cache_assign_kme.h5"
    report_dir = tmp_path / "report"
    n_frames = 6
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.stack(
        [np.linspace(0.0, 5.0, n_frames), np.zeros(n_frames, dtype=np.float32)],
        axis=1,
    ).astype(np.float32)

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "report_dir": str(report_dir)},
        "sample": {
            "metric": "kme",
            "k_select": 3,
            "seed": 0,
        },
        "misc": {"plot_graphs": False, "result_json": None},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    dat_path = report_dir / "assignment.dat"
    assert not dat_path.exists()
    assert "assignment_path" not in res


def test_nearest_center_assignment_shortcuts_full_center_set():
    """Full-frame center sets should not build an O(N x N) distance matrix."""
    from chess.pipelines.sample import _nearest_center_assignment

    X = np.arange(10, dtype=np.float64).reshape(5, 2)
    centers = [4, 2, 0, 3, 1]

    labels, distances = _nearest_center_assignment(
        X,
        center_frame_ids=centers,
        metric="kme",
        block_size=2,
        max_work_elements=1,
        fr_eps=1.0e-12,
    )

    assert labels.tolist() == [2, 4, 1, 3, 0]
    assert distances.tolist() == [0.0] * 5


def test_sample_result_json_omits_dat_backed_payloads(tmp_path):
    """result.json should not duplicate data already written as DAT artifacts."""
    import h5py

    cache = tmp_path / "cache_json_compact.h5"
    report_dir = tmp_path / "report"
    n_frames = 6
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.stack(
        [np.linspace(0.0, 5.0, n_frames), np.zeros(n_frames, dtype=np.float32)],
        axis=1,
    ).astype(np.float32)

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "report_dir": str(report_dir)},
        "sample": {
            "metric": "kme",
            "k_select": 3,
            "seed": 0,
        },
        "misc": {"plot_graphs": True, "result_json": "result.json", "save_dat_files": True},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    payload = json.loads((report_dir / "result.json").read_text(encoding="utf-8"))

    assert "selected_frames" not in payload
    assert "selected" not in payload
    assert "radius_history" not in payload
    assert payload["indices_path"] == res["indices_path"]
    assert "assignment_path" not in payload
    assert "radius_history" not in payload["selection_diagnostics"]


def test_sample_result_json_keeps_payload_when_dat_disabled(tmp_path):
    """result.json should retain selection payloads when DAT export is disabled."""
    import h5py

    cache = tmp_path / "cache_json_full.h5"
    report_dir = tmp_path / "report"
    n_frames = 5
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.random.randn(n_frames, 3).astype(np.float32)

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "report_dir": str(report_dir)},
        "sample": {
            "metric": "kme",
            "k_select": 3,
            "seed": 0,
        },
        "misc": {"plot_graphs": True, "result_json": "result.json", "save_dat_files": False},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    payload = json.loads((report_dir / "result.json").read_text(encoding="utf-8"))

    assert payload["selected_frames"] == res["selected_frames"]
    assert payload["selected"] == res["selected"]
    assert payload["radius_history"] == res["radius_history"]
    assert payload["selection_diagnostics"]["radius_history"] == res["selection_diagnostics"]["radius_history"]


def test_sample_writes_selected_and_remaining_extxyz(tmp_path):
    """sample() should write both selected.extxyz and remaining.extxyz when paths.input is set."""
    pytest = __import__("pytest")
    pytest.importorskip("ase")
    import h5py
    from ase import Atoms
    from ase.io import write as ase_write, iread as ase_iread

    input_xyz = tmp_path / "toy.extxyz"
    cache = tmp_path / "cache.h5"
    report_dir = tmp_path / "report"

    frames = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.76]]),
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.78]]),
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.80]]),
    ]
    ase_write(str(input_xyz), frames, format="extxyz")

    n_atoms = len(frames) * 2
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=np.array([2, 2, 2, 2], dtype=np.int64))
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {
            "cache": str(cache),
            "input": str(input_xyz),
            "report_dir": str(report_dir),
        },
        "sample": {"k_select": 2, "k_boe": 2, "seed": 0},
        "misc": {"plot_graphs": False, "io_chunk_size": 1},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    selected_out = report_dir / "selected.extxyz"
    remaining_out = report_dir / "remaining.extxyz"

    assert selected_out.exists()
    assert remaining_out.exists()

    n_selected_file = sum(1 for _ in ase_iread(str(selected_out), index=":"))
    n_remaining_file = sum(1 for _ in ase_iread(str(remaining_out), index=":"))
    assert n_selected_file == len(res["selected_frames"])
    assert n_remaining_file == len(frames) - len(res["selected_frames"])


def test_sample_kme_fps_runs_with_k_select(tmp_path):
    """sample() supports plain FPS selector on KME frame matrices."""
    import h5py

    cache = tmp_path / "cache_kme_fps_only.h5"
    n_frames = 9
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.stack(
        [np.linspace(-2.0, 2.0, n_frames), np.linspace(2.0, -2.0, n_frames)],
        axis=1,
    ).astype(np.float32)

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "sample": {
            "metric": "kme",
            "selector": "fps",
            "k_select": 4,
            "radius_stop": 0.0,
            "seed": 0,
        },
        "misc": {"plot_graphs": False, "result_json": None},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    assert res["selector"] == "fps"
    assert len(res["selected_frames"]) == 4
    diag = res["selection_diagnostics"]
    # euclidean_fps reports K_skel-1 radius entries (one per iteration, no initial).
    assert 1 <= len(diag["radius_history"]) <= 4


def test_sample_kme_fps_radius_stop_truncates(tmp_path):
    """When radius_stop terminates FPS early (k_select='all'), FPS returns
    only the FPS skeleton."""
    import h5py

    cache = tmp_path / "cache_kme_radius_stop.h5"
    n_frames = 10
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    # All 10 frames sit in a tight 1-D cluster: max pairwise distance is
    # ~0.045. With radius_stop=0.1 the first FPS iteration covers the cluster
    # and stops with K_skel=1.
    X_frame = np.zeros((n_frames, 2), dtype=np.float32)
    for i in range(n_frames):
        X_frame[i] = [i * 0.005, 0.0]

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "sample": {
            "metric": "kme",
            "selector": "fps",
            # k_select omitted → defaults to "all" (= n_frames).  radius_stop
            # sizes the skeleton; selection stops there.
            "radius_stop": 0.1,
            "seed": 0,
        },
        "misc": {"plot_graphs": False, "result_json": None},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    diag = res["selection_diagnostics"]
    # radius_history is non-empty (FPS did iterate).
    assert len(diag["radius_history"]) >= 1
    # Skeleton is strictly smaller than n_frames here (radius_stop fired).
    assert len(res["selected_frames"]) < n_frames


def test_sample_kme_fps_numeric_k_select_overrides_radius_stop(tmp_path):
    """Explicit numeric k_select takes priority over radius_stop in FPS mode."""
    import h5py

    cache = tmp_path / "cache_kme_kwins.h5"
    n_frames = 9
    atoms_per_frame = 2
    n_atoms = n_frames * atoms_per_frame
    frame_counts = np.array([atoms_per_frame] * n_frames, dtype=np.int64)
    X_frame = np.stack(
        [np.linspace(-2.0, 2.0, n_frames), np.linspace(2.0, -2.0, n_frames)],
        axis=1,
    ).astype(np.float32)

    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.random.randn(n_atoms, 4).astype(np.float32))
        h5.create_dataset("F", data=np.random.randn(n_atoms, 3).astype(np.float32))
        h5.create_dataset("frame_counts", data=frame_counts)
        h5.create_dataset("X_frame", data=X_frame)
        h5.attrs["meta"] = "{}"

    cfg = {
        "paths": {"cache": str(cache), "report_dir": str(tmp_path / "report")},
        "sample": {
            "metric": "kme",
            "selector": "fps",
            "k_select": 4,
            "radius_stop": 1e9,  # huge; would trigger immediately if honored
            "seed": 0,
        },
        "misc": {"plot_graphs": False, "result_json": None},
    }

    from chess.pipelines import sample

    res = sample(cfg)
    # Numeric K_select wins; radius_stop is ignored.
    assert len(res["selected_frames"]) == 4
    diag = res["selection_diagnostics"]
