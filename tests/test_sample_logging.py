"""Regression tests for the common sample-stage log schema."""

import importlib

import h5py
import numpy as np
import pytest


class _Codebook:
    cluster_centers_ = np.asarray([[0.0]], dtype=np.float32)


def _common_config(cache, report_dir, sample):
    return {
        "mode": "sample",
        "paths": {"cache": str(cache), "report_dir": str(report_dir)},
        "sample": sample,
        "misc": {"plot_graphs": False, "save_dat_files": False, "result_json": None},
    }


@pytest.mark.parametrize(
    ("metric", "soft_chess", "expected_label"),
    [
        ("fisherrao", False, "Hard CHESS"),
        ("fisherrao", True, "Soft CHESS"),
        ("hellinger", False, "Hellinger CHESS"),
    ],
)
def test_boe_sample_logs_explicit_mode_label(
    tmp_path, monkeypatch, capsys, metric, soft_chess, expected_label
):
    sample_module = importlib.import_module("chess.pipelines.sample")
    cache = tmp_path / f"{metric}-{soft_chess}.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("E", data=np.arange(3, dtype=np.float32)[:, None])
        h5.create_dataset("frame_counts", data=np.ones(3, dtype=np.int64))
        h5.attrs["meta"] = "{}"

    histograms = np.asarray(
        [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float32
    )
    monkeypatch.setattr(sample_module, "kaiser_pca", lambda values: (values, None, None, None))
    monkeypatch.setattr(sample_module, "fit_boe_codebook", lambda *args, **kwargs: _Codebook())
    monkeypatch.setattr(sample_module, "build_frame_boe_hist", lambda *args, **kwargs: histograms)
    monkeypatch.setattr(
        sample_module, "chess_kcenter_fisherrao", lambda *args, **kwargs: ([0, 2], [1.0])
    )
    monkeypatch.setattr(
        sample_module, "chess_kcenter_hellinger", lambda *args, **kwargs: ([0, 2], [1.0])
    )

    sample_module.sample(
        _common_config(
            cache,
            tmp_path / "report",
            {
                "metric": metric,
                "soft_chess": soft_chess,
                "k_boe": 1,
                "k_select": 2,
            },
        )
    )

    output = capsys.readouterr().out
    assert f"=== {expected_label} Selection Fold 1/1 (seed=0) ===" in output
    assert "  - selected frames  : 2" in output


def test_kme_logs_single_fold_mode_summary_and_selected_count(tmp_path, monkeypatch, capsys):
    sample_module = importlib.import_module("chess.pipelines.sample")
    cache = tmp_path / "kme.h5"
    with h5py.File(cache, "w") as h5:
        h5.create_dataset("X_frame", data=np.eye(3, dtype=np.float32))
        h5.attrs["meta"] = "{}"

    monkeypatch.setattr(
        sample_module, "euclidean_fps", lambda *args, **kwargs: ([0, 1], [1.0])
    )
    sample_module.sample(
        _common_config(
            cache,
            tmp_path / "report",
            {"metric": "kme", "k_select": 2, "n_folds": 2},
        )
    )

    output = capsys.readouterr().out
    assert "=== KME FPS Selection Fold 1/2 (seed=0) ===" in output
    assert "=== KME FPS Selection Fold 2/2 (seed=1) ===" in output
    assert "KME FPS multi-fold summary:" in output
    assert "CHESS multi-fold summary:" not in output
    assert "  - selected frames  : 2" in output
    assert output.rstrip().splitlines()[-1].startswith(
        "Total elapsed time (sample): 00h 00m "
    )


@pytest.mark.parametrize(
    ("selector_name", "matrix", "title"),
    [
        ("chess_kcenter_fisherrao", np.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]), "Fisher-Rao"),
        ("chess_kcenter_hellinger", np.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]), "Hellinger"),
        ("euclidean_fps", np.eye(3), "Euclidean"),
    ],
)
def test_selectors_share_header_fields_and_completion(capsys, selector_name, matrix, title):
    selection_module = importlib.import_module("chess.selection.chess_selection")
    selector = getattr(selection_module, selector_name)
    selector(matrix.astype(np.float32), 2, block_size=2, seed=0, multi_gpu=False)

    output = capsys.readouterr().out
    assert f"{title} k-center selection:" in output
    assert "  - N frames: 3" in output
    assert "  - Target K: 2" in output
    assert "  - Seed index:" in output
    assert "  - Block size: 2" in output
    assert "  - Radius stop:" in output
    assert "  - Device:" in output
    assert "  - Selection done: 2 frame(s) selected." in output
